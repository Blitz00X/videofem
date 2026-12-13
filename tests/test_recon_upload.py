"""Tests for recon/upload_store.py - the resumable frame upload store (A5)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recon.upload_store import (  # noqa: E402
    EmptyJob,
    FrameTooLarge,
    InvalidFrameData,
    InvalidFrameName,
    InvalidJobId,
    InvalidMeta,
    JobNotFound,
    JobStore,
    MAX_FRAME_BYTES,
    MAX_FRAMES,
    TooManyFrames,
    main,
)


def jpeg(payload: bytes = b"\x00" * 32) -> bytes:
    """A minimal byte string that passes the SOI/EOI check."""
    return b"\xff\xd8" + payload + b"\xff\xd9"


def frame_names(count: int) -> list[str]:
    return [f"{index:06d}.jpg" for index in range(1, count + 1)]


@pytest.fixture()
def store(tmp_path: Path) -> JobStore:
    return JobStore(tmp_path / "jobs")


# --------------------------------------------------------------------------- #
# job creation
# --------------------------------------------------------------------------- #


class TestCreateJob:
    def test_creates_work_directory_layout(self, store: JobStore) -> None:
        job = store.create_job({"video": {"name": "trafo.mp4"}})
        job_id = job["job_id"]
        assert len(job_id) == 16 and all(c in "0123456789abcdef" for c in job_id)
        job_dir = store.job_dir(job_id)
        assert (job_dir / "frames").is_dir()
        assert (job_dir / "_job" / "state.json").is_file()
        assert job["max_frames"] == MAX_FRAMES
        assert job["max_frame_bytes"] == MAX_FRAME_BYTES
        state = json.loads((job_dir / "_job" / "state.json").read_text("utf-8"))
        assert state["job_id"] == job_id
        assert state["finalized_at"] is None
        assert state["meta"] == {"video": {"name": "trafo.mp4"}}

    def test_two_jobs_get_distinct_ids(self, store: JobStore) -> None:
        first = store.create_job()["job_id"]
        second = store.create_job()["job_id"]
        assert first != second
        assert store.job_dir(first) != store.job_dir(second)

    def test_rejects_non_object_meta(self, store: JobStore) -> None:
        with pytest.raises(InvalidMeta):
            store.create_job(["not", "an", "object"])  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# frames
# --------------------------------------------------------------------------- #


class TestPutFrame:
    def test_stores_bytes_and_reports_growth(self, store: JobStore) -> None:
        job_id = store.create_job()["job_id"]
        body = jpeg()
        result = store.put_frame(job_id, "000001.jpg", body)
        assert result["written"] is True
        assert result["duplicate"] is False
        assert result["bytes"] == len(body)
        assert result["frame_count"] == 1
        assert result["bytes_total"] == len(body)
        assert (store.job_dir(job_id) / "frames" / "000001.jpg").read_bytes() == body

    def test_same_bytes_twice_is_a_noop(self, store: JobStore) -> None:
        job_id = store.create_job()["job_id"]
        body = jpeg()
        store.put_frame(job_id, "000001.jpg", body)
        before = (store.job_dir(job_id) / "frames" / "000001.jpg").stat().st_mtime_ns
        again = store.put_frame(job_id, "000001.jpg", body)
        assert again["duplicate"] is True
        assert again["written"] is False
        assert again["frame_count"] == 1
        after = (store.job_dir(job_id) / "frames" / "000001.jpg").stat().st_mtime_ns
        assert after == before, "an identical re-upload must not rewrite the file"

    def test_different_bytes_replace_the_frame(self, store: JobStore) -> None:
        job_id = store.create_job()["job_id"]
        store.put_frame(job_id, "000001.jpg", jpeg(b"\x01" * 16))
        result = store.put_frame(job_id, "000001.jpg", jpeg(b"\x02" * 16))
        assert result["written"] is True
        assert result["replaced"] is True
        assert result["frame_count"] == 1
        assert (store.job_dir(job_id) / "frames" / "000001.jpg").read_bytes() == jpeg(b"\x02" * 16)

    @pytest.mark.parametrize(
        "name",
        [
            "1.jpg",
            "000001.jpeg",
            "000001.JPG",
            "000001.jpg.png",
            "abcdef.jpg",
            "000001.jpg/",
            "../000001.jpg",
            "frames/000001.jpg",
            "",
            " 000001.jpg",
            None,
            6,
        ],
    )
    def test_rejects_unsafe_frame_names(self, store: JobStore, name: object) -> None:
        job_id = store.create_job()["job_id"]
        with pytest.raises(InvalidFrameName):
            store.put_frame(job_id, name, jpeg())  # type: ignore[arg-type]
        assert os.listdir(store.job_dir(job_id) / "frames") == []

    def test_rejects_truncated_and_foreign_bodies(self, store: JobStore) -> None:
        job_id = store.create_job()["job_id"]
        with pytest.raises(InvalidFrameData):
            store.put_frame(job_id, "000001.jpg", b"")
        with pytest.raises(InvalidFrameData):
            store.put_frame(job_id, "000001.jpg", b"not-a-jpeg")
        with pytest.raises(InvalidFrameData):
            store.put_frame(job_id, "000001.jpg", b"\xff\xd8" + b"\x00" * 10)
        with pytest.raises(InvalidFrameData):
            store.put_frame(job_id, "000001.jpg", "text")  # type: ignore[arg-type]

    def test_enforces_the_size_limit(self, tmp_path: Path) -> None:
        store = JobStore(tmp_path / "jobs", max_frame_bytes=64)
        job_id = store.create_job()["job_id"]
        store.put_frame(job_id, "000001.jpg", jpeg(b"\x00" * 32))
        with pytest.raises(FrameTooLarge) as info:
            store.put_frame(job_id, "000002.jpg", jpeg(b"\x00" * 100))
        assert info.value.details["limit"] == 64

    def test_enforces_the_frame_count_limit(self, tmp_path: Path) -> None:
        store = JobStore(tmp_path / "jobs", max_frames=2)
        job_id = store.create_job()["job_id"]
        for name in frame_names(2):
            store.put_frame(job_id, name, jpeg())
        with pytest.raises(TooManyFrames):
            store.put_frame(job_id, "000003.jpg", jpeg())
        # replacing an existing name is still allowed at the limit
        assert store.put_frame(job_id, "000001.jpg", jpeg(b"\x03" * 8))["replaced"] is True

    def test_concurrent_uploads_lose_nothing(self, store: JobStore) -> None:
        job_id = store.create_job()["job_id"]
        names = frame_names(12)
        errors: list[BaseException] = []

        def worker(name: str) -> None:
            try:
                store.put_frame(job_id, name, jpeg(name.encode()))
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(name,)) for name in names]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
        status = store.job_status(job_id)
        assert status["names"] == names
        assert status["gaps"] == []
        assert status["complete"] is True


# --------------------------------------------------------------------------- #
# job id / path safety
# --------------------------------------------------------------------------- #


class TestJobIdSafety:
    @pytest.mark.parametrize(
        "job_id",
        ["", "..", "../etc", "short", "ABCDEF0123456789", "0123456789abcdef0", "../../0123456789abcdef"],
    )
    def test_rejects_malformed_job_ids(self, store: JobStore, job_id: str) -> None:
        with pytest.raises(InvalidJobId):
            store.job_status(job_id)

    def test_unknown_job_is_not_found(self, store: JobStore) -> None:
        store.create_job()
        with pytest.raises(JobNotFound):
            store.job_status("0123456789abcdef")

    def test_symlinked_job_directory_outside_root_is_refused(self, tmp_path: Path) -> None:
        store = JobStore(tmp_path / "jobs")
        store.create_job()
        outside = tmp_path / "outside"
        outside.mkdir()
        link = store.root / "aaaaaaaaaaaaaaaa"
        try:
            os.symlink(outside, link)
        except (OSError, NotImplementedError):  # pragma: no cover - exotic filesystems
            pytest.skip("symlinks unavailable")
        with pytest.raises(InvalidJobId):
            store.job_status("aaaaaaaaaaaaaaaa")


# --------------------------------------------------------------------------- #
# status
# --------------------------------------------------------------------------- #


class TestJobStatus:
    def test_reports_frames_gaps_and_next_index(self, store: JobStore) -> None:
        job_id = store.create_job()["job_id"]
        store.put_frame(job_id, "000001.jpg", jpeg(b"\x01"))
        store.put_frame(job_id, "000003.jpg", jpeg(b"\x03" * 4))
        status = store.job_status(job_id)
        assert status["frame_count"] == 2
        assert status["names"] == ["000001.jpg", "000003.jpg"]
        assert status["gaps"] == ["000002.jpg"]
        assert status["next_index"] == 4
        assert status["complete"] is False
        assert status["finalized"] is False
        assert [frame["name"] for frame in status["frames"]] == ["000001.jpg", "000003.jpg"]
        assert all(frame["received_at"].endswith("Z") for frame in status["frames"])

    def test_empty_job_is_not_complete(self, store: JobStore) -> None:
        job_id = store.create_job()["job_id"]
        status = store.job_status(job_id)
        assert status["frame_count"] == 0
        assert status["complete"] is False
        assert status["next_index"] == 1


# --------------------------------------------------------------------------- #
# metadata + finalize
# --------------------------------------------------------------------------- #


class TestMeta:
    def test_rejects_bad_types(self, store: JobStore) -> None:
        job_id = store.create_job()["job_id"]
        bad_payloads = [
            {"webxr": "yes"},
            {"gps": [41.0]},
            {"gps": "41.0,29.0"},
            {"fps": "30"},
            {"frames": {"name": "000001.jpg"}},
            {"frames": [{"name": "1.jpg"}]},
            {"frames": [1, 2, 3]},
        ]
        for payload in bad_payloads:
            with pytest.raises((InvalidMeta, InvalidFrameName)):
                store.set_meta(job_id, payload)

    def test_rejects_oversized_meta(self, tmp_path: Path) -> None:
        store = JobStore(tmp_path / "jobs", max_meta_bytes=200)
        job_id = store.create_job()["job_id"]
        with pytest.raises(InvalidMeta):
            store.set_meta(job_id, {"device": "x" * 500})

    def test_keeps_only_known_frame_keys(self, store: JobStore) -> None:
        job_id = store.create_job()["job_id"]
        store.set_meta(
            job_id,
            {
                "frames": [
                    {
                        "name": "000001.jpg",
                        "t": 0.25,
                        "sharpness": 41.5,
                        "reason": "best_in_window",
                        "width": 1024,
                        "height": 576,
                        "blob": "<not serialisable here>",
                    }
                ]
            },
        )
        state = json.loads((store.job_dir(job_id) / "_job" / "state.json").read_text("utf-8"))
        (entry,) = state["meta"]["frames"]
        assert entry == {
            "name": "000001.jpg",
            "t": 0.25,
            "sharpness": 41.5,
            "reason": "best_in_window",
            "width": 1024,
            "height": 576,
        }


class TestFinalize:
    def test_refuses_an_empty_job(self, store: JobStore) -> None:
        job_id = store.create_job()["job_id"]
        with pytest.raises(EmptyJob):
            store.finalize(job_id)

    def test_writes_the_work_contract(self, store: JobStore) -> None:
        job_id = store.create_job(
            {
                "fps": 30,
                "duration": 22.13,
                "webxr": True,
                "gps": [38.3912, 27.0789],
                "sample_fps": 2,
                "video": {"name": "trafo.mp4", "width": 1024, "height": 576},
                "frames": [
                    {"name": "000001.jpg", "t": 0.25, "sharpness": 41.5, "reason": "best_in_window",
                     "width": 1024, "height": 576},
                    {"name": "000002.jpg", "t": 1.25, "sharpness": 63.0, "reason": "rotation",
                     "width": 1024, "height": 576},
                    {"name": "000099.jpg", "t": 9.99, "sharpness": 1.0},
                ],
            }
        )["job_id"]
        store.put_frame(job_id, "000001.jpg", jpeg(b"\x01"))
        store.put_frame(job_id, "000002.jpg", jpeg(b"\x02"))

        result = store.finalize(job_id)
        job_dir = store.job_dir(job_id)
        assert result["frame_count"] == 2
        assert result["complete"] is True
        assert Path(result["frames_json"]).is_file() and Path(result["meta_json"]).is_file()

        frames = json.loads((job_dir / "frames.json").read_text("utf-8"))
        assert [entry["name"] for entry in frames] == ["000001.jpg", "000002.jpg"]
        for entry in frames:
            assert set(entry) == {"name", "t", "src", "sharpness", "kept", "reason", "width", "height"}
        assert frames[0]["sharpness"] == 41.5
        assert frames[0]["src"] == "browser"
        assert frames[0]["kept"] is True
        assert frames[1]["reason"] == "rotation"

        meta = json.loads((job_dir / "meta.json").read_text("utf-8"))
        assert meta["source"] == "frames"
        assert meta["fps"] == 30
        assert meta["duration"] == 22.13
        assert meta["webxr"] is True
        assert meta["gps"] == [38.3912, 27.0789]
        assert meta["sample_fps"] == 2
        assert meta["video"]["width"] == 1024
        assert meta["frame_count"] == 2
        assert meta["finalized_at"].endswith("Z")
        assert "frames" not in meta, "the manifest belongs in frames.json, not meta.json"

        status = store.job_status(job_id)
        assert status["finalized"] is True

    def test_fps_falls_back_to_the_sampling_rate(self, store: JobStore) -> None:
        job_id = store.create_job({"sample_fps": 2, "native_fps": 30})["job_id"]
        store.put_frame(job_id, "000001.jpg", jpeg())
        store.finalize(job_id)
        meta = json.loads((store.job_dir(job_id) / "meta.json").read_text("utf-8"))
        assert meta["fps"] == 2, "without an explicit fps the sampling rate is used"
        assert meta["native_fps"] == 30

    def test_without_client_manifest_uses_honest_nulls(self, store: JobStore) -> None:
        job_id = store.create_job()["job_id"]
        store.put_frame(job_id, "000001.jpg", jpeg())
        store.finalize(job_id)
        (entry,) = json.loads((store.job_dir(job_id) / "frames.json").read_text("utf-8"))
        assert entry == {
            "name": "000001.jpg",
            "t": None,
            "src": "browser",
            "sharpness": None,
            "kept": True,
            "reason": "uploaded",
            "width": None,
            "height": None,
        }
        meta = json.loads((store.job_dir(job_id) / "meta.json").read_text("utf-8"))
        assert meta["fps"] is None and meta["duration"] is None
        assert meta["webxr"] is False and meta["gps"] is None

    def test_resumes_report_gaps_but_still_writes(self, store: JobStore) -> None:
        job_id = store.create_job()["job_id"]
        store.put_frame(job_id, "000001.jpg", jpeg())
        store.put_frame(job_id, "000003.jpg", jpeg(b"\x03"))
        result = store.finalize(job_id)
        assert result["gaps"] == ["000002.jpg"]
        assert result["complete"] is False
        assert result["frame_count"] == 2

    def test_finalize_twice_is_stable(self, store: JobStore) -> None:
        job_id = store.create_job()["job_id"]
        store.put_frame(job_id, "000001.jpg", jpeg())
        first = store.finalize(job_id)
        second = store.finalize(job_id)
        assert first["frame_count"] == second["frame_count"] == 1
        assert second["finalized_at"].endswith("Z")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


class TestCli:
    def test_create_put_status_finalize_round_trip(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        root = tmp_path / "jobs"
        assert main(["--root", str(root), "create"]) == 0
        job_id = json.loads(capsys.readouterr().out)["job_id"]

        frame_file = tmp_path / "000001.jpg"
        frame_file.write_bytes(jpeg())
        assert main(["--root", str(root), "put", "--job", job_id, "--name", "000001.jpg",
                     "--file", str(frame_file)]) == 0
        assert json.loads(capsys.readouterr().out)["frame_count"] == 1

        assert main(["--root", str(root), "status", "--job", job_id]) == 0
        assert json.loads(capsys.readouterr().out)["complete"] is True

        assert main(["--root", str(root), "finalize", "--job", job_id]) == 0
        assert json.loads(capsys.readouterr().out)["frame_count"] == 1

    def test_store_error_is_reported_as_json_with_exit_code_2(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = main(["--root", str(tmp_path / "jobs"), "status", "--job", "0123456789abcdef"])
        assert code == 2
        payload = json.loads(capsys.readouterr().out)
        assert payload["error"] == "job_not_found"
