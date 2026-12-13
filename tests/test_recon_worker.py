"""recon.export + recon.worker: PLY/etiket/sonuç birleştirme, kuyruk ve ilerleme (sentetik).

Gerçek veri gerektirmeyen testler; alt süreçler enjekte edilen ``runner`` ile taklit
edilir (COLMAP/torch çalışmaz). Gerçek uçtan uca deneme ``recon/ajan-raporlari/C2.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from recon import export as E
from recon import worker as W


# --------------------------------------------------------------------------- #
# yardımcılar
# --------------------------------------------------------------------------- #


class _FakeModel:
    """``recon.metric.SparseModel`` yerine: kamera yukarısı +Z, zemin z=0 düzlemi."""

    def __init__(self, points: np.ndarray, colors: np.ndarray | None = None) -> None:
        self.points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        self.colors = None if colors is None else np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
        self.centers = self.points[:3].copy()
        self.camera_ups = np.tile(np.array([0.0, 0.0, 1.0]), (3, 1))


def _box_cloud(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Zemin + iki duvar: 4 × 2,5 m taban, 3 m yükseklik (model birimi = metre)."""
    rng = np.random.default_rng(seed)
    counts = (n // 4, n // 4, n - 2 * (n // 4))
    floor = np.column_stack(
        [rng.uniform(0, 4, counts[0]), rng.uniform(0, 2.5, counts[0]), np.zeros(counts[0])]
    )
    wall_a = np.column_stack(
        [rng.uniform(0, 4, counts[1]), np.zeros(counts[1]), rng.uniform(0, 3, counts[1])]
    )
    wall_b = np.column_stack(
        [np.zeros(counts[2]), rng.uniform(0, 2.5, counts[2]), rng.uniform(0, 3, counts[2])]
    )
    points = np.vstack([floor, wall_a, wall_b])
    colors = rng.integers(0, 256, (points.shape[0], 3), dtype=np.uint8)
    return points, colors


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _estimate_payload(scale: float | None = 2.0) -> dict:
    return {
        "ok": True,
        "registered": 12,
        "total": 12,
        "reproj_px": 0.6,
        "scale": {"m_per_unit": scale, "sigma_pct": 17.2, "consistent": True, "Q": 0.4,
                  "sources": []},
        "dims": {
            "uzun": {"m": 3.56, "x95_pct": 35.0, "lower_bound": True, "method": "extent",
                     "sigma_g_pct": 3.1},
            "kisa": {"m": 2.30, "x95_pct": 34.2, "lower_bound": False, "method": "separation",
                     "sigma_g_pct": 1.2},
            "yukseklik": {"m": 2.48, "x95_pct": 36.0, "lower_bound": False,
                          "method": "zemin→P98", "sigma_g_pct": 4.0},
        },
        "error_x95_pct": 35.0,
        "calibrated": False,
        "warnings": [],
        "files": {"building_ply": "building.ply"},
    }


def _make_work(tmp_path: Path, *, scale: float | None = 2.0, estimate: bool = True) -> Path:
    work = tmp_path / "is"
    work.mkdir()
    if estimate:
        _write_json(work / "estimate.json", _estimate_payload(scale))
    _write_json(work / "sfm_report.json", {"registered": 12, "total": 12,
                                           "mean_reproj_px": 0.6111})
    return work


# --------------------------------------------------------------------------- #
# export: PLY
# --------------------------------------------------------------------------- #


def test_ply_binary_roundtrip_with_colors(tmp_path: Path):
    points = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.25], [0.0, -2.0, 3.0]])
    colors = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], dtype=np.uint8)
    path = tmp_path / "a.ply"

    written = E.write_ply_binary(path, points, colors, comment="deneme")

    assert written == 3
    assert path.read_bytes().startswith(b"ply\nformat binary_little_endian 1.0\n")
    got_points, got_colors = E.read_ply(path)
    assert np.allclose(got_points, points)
    assert got_colors is not None and (got_colors == colors).all()


def test_ply_binary_without_colors(tmp_path: Path):
    path = tmp_path / "b.ply"
    E.write_ply_binary(path, np.ones((4, 3)))
    points, colors = E.read_ply(path)
    assert points.shape == (4, 3)
    assert colors is None
    assert b"element vertex 4" in path.read_bytes()


def test_ply_ascii_read(tmp_path: Path):
    path = tmp_path / "c.ply"
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 2\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        "1.0 2.0 3.0 4 5 6\n-1.5 0.0 2.5 7 8 9\n",
        encoding="ascii",
    )
    points, colors = E.read_ply(path)
    assert np.allclose(points, [[1.0, 2.0, 3.0], [-1.5, 0.0, 2.5]])
    assert colors is not None and colors[1].tolist() == [7, 8, 9]


def test_ply_read_rejects_missing_header(tmp_path: Path):
    path = tmp_path / "broken.ply"
    path.write_bytes(b"not a ply")
    with pytest.raises(E.ExportError):
        E.read_ply(path)


def test_write_ply_binary_filters_non_finite(tmp_path: Path):
    points = np.array([[0.0, 0.0, 0.0], [np.nan, 1.0, 2.0], [1.0, 1.0, 1.0]])
    path = tmp_path / "d.ply"
    assert E.write_ply_binary(path, points) == 2
    assert E.read_ply(path)[0].shape == (2, 3)


# --------------------------------------------------------------------------- #
# export: seçme / etiketler / sonuç
# --------------------------------------------------------------------------- #


def test_select_subset_is_deterministic_and_capped():
    rng = np.random.default_rng(3)
    points = rng.normal(size=(1000, 3))
    colors = rng.integers(0, 256, (1000, 3), dtype=np.uint8)

    first, first_colors, first_index = E.select_subset(points, colors, 100)
    second, second_colors, second_index = E.select_subset(points, colors, 100)

    assert first.shape == (100, 3)
    assert first_colors is not None and first_colors.shape == (100, 3)
    assert np.array_equal(first, second)
    assert np.array_equal(first_index, second_index)
    assert np.array_equal(first_colors, second_colors)
    assert (np.diff(first_index) > 0).all()


def test_select_subset_keeps_everything_below_limit():
    points = np.arange(9, dtype=float).reshape(3, 3)
    subset, colors, index = E.select_subset(points, None, 60_000)
    assert subset.shape == (3, 3) and colors is None and index.tolist() == [0, 1, 2]


def test_dimension_labels_use_turkish_decimal_comma():
    lower = E.dimension_label("uzun", {"m": 3.5623266, "x95_pct": 35.0, "lower_bound": True})
    plain = E.dimension_label("kisa", {"m": 2.3, "x95_pct": 34.2})
    missing = E.dimension_label("yukseklik", {"m": None})
    no_error = E.dimension_label("yukseklik", {"m": 2.48})

    assert lower == "Uzun kenar 3,56 m ± %35 (en az)"
    assert plain == "Kısa kenar 2,30 m ± %34"
    assert missing == "Yükseklik: ölçülmedi"
    assert no_error == "Yükseklik 2,48 m (hata tahmini yok)"


def test_error_label():
    assert E.error_label({"error_x95_pct": 35.0}) == "Tahmini hata ±%35 (95%)"
    assert E.error_label({"error_x95_pct": None}) == "Tahmini hata: ölçülmedi"
    assert E.error_label(None) == "Tahmini hata: ölçülmedi"


def test_dimension_lines_skip_missing_measurements():
    dims = {"uzun": {"m": 4.0}, "kisa": {"m": None}}
    lines = E.dimension_lines(dims, (0.0, 3.0, 0.0, 2.0))

    assert len(lines) == 1
    line = lines[0]
    assert line["name"] == "uzun" and line["axis"] == "x"
    assert line["p0"] == [0.0, pytest.approx(-0.3)]
    assert line["p1"][0] == pytest.approx(4.0)


def test_build_result_merges_estimate_and_sfm():
    estimate = _estimate_payload()
    result = E.build_result(
        estimate,
        {"registered": 65, "total": 70, "mean_reproj_px": 0.55046},
        {"building_ply": "building.ply"},
        export_info={"units": "m"},
        warnings=["kendi uyarım", "kendi uyarım"],
    )

    assert result["registered"] == 65 and result["total"] == 70
    assert result["reproj_px"] == 0.55
    assert result["calibrated"] is False
    assert result["dims"]["uzun"]["m"] == 3.56
    assert result["files"] == {"building_ply": "building.ply"}
    assert result["export"] == {"units": "m"}
    assert result["warnings"] == ["kendi uyarım"]
    assert result["scale"]["m_per_unit"] == 2.0


def test_build_result_without_estimate_keeps_schema():
    result = E.build_result(None, {}, {"building_ply": "building.ply"})
    assert result["ok"] is True
    assert result["registered"] is None and result["reproj_px"] is None
    assert result["scale"] is None and result["dims"] == {}
    assert result["error_x95_pct"] is None and result["calibrated"] is False


# --------------------------------------------------------------------------- #
# export: akış (sentetik model)
# --------------------------------------------------------------------------- #


def test_export_work_writes_outputs(tmp_path: Path, monkeypatch):
    work = _make_work(tmp_path, scale=2.0)
    points, colors = _box_cloud(400)
    monkeypatch.setattr(E, "_load_model", lambda _work: _FakeModel(points, colors))

    result = E.export_work(work, max_points=60_000)

    out = work / "out"
    assert (out / "building.ply").is_file()
    assert (out / "preview_top.png").is_file()
    assert (out / "preview_3d.png").is_file()
    assert (out / "result.json").is_file()

    ply_points, ply_colors = E.read_ply(out / "building.ply")
    assert ply_colors is not None
    assert ply_points.shape[0] == result["export"]["points_exported"] == points.shape[0]
    assert result["export"]["units"] == "m"
    assert result["export"]["scale_m_per_unit"] == 2.0
    assert result["export"]["source"] == "sparse/0 bina noktaları"
    # ölçek uygulandı: 4 m'lik taban 8 m'ye çıkar
    assert result["export"]["extent"]["x"] == pytest.approx(8.0, abs=0.6)
    # zemin z=0'a indi (küçük aykırı atma payı)
    assert abs(float(ply_points[:, 2].min())) < 0.35

    stored = json.loads((out / "result.json").read_text("utf-8"))
    assert stored["registered"] == 12 and stored["total"] == 12
    assert stored["files"]["preview_top"] == "preview_top.png"
    assert stored["dims"]["kisa"]["m"] == 2.3


def test_export_work_without_scale_reports_model_units(tmp_path: Path, monkeypatch):
    work = _make_work(tmp_path, scale=None)
    points, colors = _box_cloud(200)
    monkeypatch.setattr(E, "_load_model", lambda _work: _FakeModel(points, colors))

    result = E.export_work(work, previews=False)

    assert result["export"]["units"] == "model"
    assert result["export"]["scale_m_per_unit"] is None
    assert any("Ölçek yok" in item for item in result["warnings"])
    assert result["export"]["extent"]["x"] == pytest.approx(4.0, abs=0.4)


def test_export_work_without_estimate_still_exports(tmp_path: Path, monkeypatch):
    work = _make_work(tmp_path, estimate=False)
    points, colors = _box_cloud(120)
    monkeypatch.setattr(E, "_load_model", lambda _work: _FakeModel(points, colors))

    result = E.export_work(work, previews=False)

    assert result["ok"] is True
    assert result["dims"] == {} and result["error_x95_pct"] is None
    assert any("estimate.json yok" in item for item in result["warnings"])
    assert (work / "out" / "building.ply").is_file()


def test_export_work_subset_limits_points(tmp_path: Path, monkeypatch):
    work = _make_work(tmp_path)
    points, colors = _box_cloud(2000)
    monkeypatch.setattr(E, "_load_model", lambda _work: _FakeModel(points, colors))

    result = E.export_work(work, max_points=500, previews=False)

    assert result["export"]["points_exported"] == 500
    assert result["export"]["points_total"] == points.shape[0]
    assert any("seyreltildi" in item for item in result["warnings"])


def test_export_work_falls_back_to_metric_ply(tmp_path: Path):
    work = _make_work(tmp_path, scale=2.0)
    metric_dir = work / "metric"
    metric_dir.mkdir()
    E.write_ply_binary(metric_dir / "building_facades.ply", np.array([[0.0, 0.0, 0.0],
                                                                      [1.0, 0.0, 2.0]]))
    _write_json(work / "facades.json", {"scale": {"m_per_unit": 1.0}})

    result = E.export_work(work, previews=False)

    assert result["export"]["source"].startswith("metric/building_facades.ply")
    assert result["export"]["colored"] is False
    assert result["export"]["extent"]["x"] == pytest.approx(2.0)


def test_export_work_raises_without_any_cloud(tmp_path: Path):
    work = _make_work(tmp_path)
    with pytest.raises(E.ExportError):
        E.export_work(work, previews=False)


def test_export_cli_unknown_work_returns_nonzero(tmp_path: Path, capsys):
    code = E.main(["--work", str(tmp_path / "yok"), "--no-previews"])
    assert code == 3
    assert "HATA" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# worker: meta.known ve komutlar
# --------------------------------------------------------------------------- #


def test_known_measures_accepts_contract_forms():
    assert W.known_measures({"known": {"name": "kisa", "m": 2.3}}) == [("kisa", 2.3)]
    assert W.known_measures({"known": [{"name": "kisa", "m": 2.3},
                                       {"name": "uzun", "m": 4.49}]}) == [("kisa", 2.3),
                                                                          ("uzun", 4.49)]
    assert W.known_measures({"known": {"uzun": 4.49}}) == [("uzun", 4.49)]
    assert W.known_measures({}) == []
    assert W.known_measures({"known": {"name": "derinlik", "m": 1.0}}) == []
    assert W.known_measures({"known": {"name": "kisa", "m": 0}}) == []


def test_facade_arguments_first_is_reference():
    arguments = W.facade_arguments({"known": [{"name": "kisa", "m": 2.30},
                                              {"name": "uzun", "m": 4.49}]})
    assert arguments == ["--facade-ref", "kisa=2.3", "--facade-check", "uzun=4.49"]


def test_stage_arguments():
    assert W.stage_arguments("masks", {}) == ["--from", "masks", "--to", "masks",
                                              "--device", "cpu"]
    assert W.stage_arguments("facades", {"known": {"name": "kisa", "m": 2.3}}) == [
        "--from", "facades", "--to", "facades", "--facade-ref", "kisa=2.3"]
    assert W.stage_arguments("estimate", {"known": {"name": "kisa", "m": 2.3}}) == []


# --------------------------------------------------------------------------- #
# worker: kuyruk ve ilerleme
# --------------------------------------------------------------------------- #


def _make_job(root: Path, job_id: str, *, finalized: bool = True, frames: int = 2) -> Path:
    job = root / job_id
    (job / "frames").mkdir(parents=True)
    (job / "_job").mkdir()
    for index in range(1, frames + 1):
        (job / "frames" / f"{index:06d}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    _write_json(job / "frames.json", [{"name": f"{i:06d}.jpg"} for i in range(1, frames + 1)])
    meta = {"fps": 2.0, "source": "frames", "frame_count": frames}
    if finalized:
        meta["finalized_at"] = "2026-12-13T10:00:00+03:00"
    _write_json(job / "meta.json", meta)
    _write_json(job / "_job" / "state.json",
                {"job_id": job_id, "finalized_at": meta.get("finalized_at")})
    return job


def test_pending_ignores_unfinalized_and_finished_jobs(tmp_path: Path):
    root = tmp_path / "jobs"
    pending = _make_job(root, "a" * 16)
    _make_job(root, "b" * 16, finalized=False)
    done = _make_job(root, "c" * 16)
    _write_json(done / "progress.json", {"state": "done"})
    failed = _make_job(root, "d" * 16)
    _write_json(failed / "progress.json", {"state": "failed"})
    (root / "_scratch").mkdir()
    _make_job(root / "_scratch", "e" * 16)

    worker = W.JobWorker(root, runner=lambda cmd, log: 0)
    assert worker.pending() == [pending]


def test_process_runs_stages_in_order_and_marks_done(tmp_path: Path):
    root = tmp_path / "jobs"
    job = _make_job(root, "f" * 16)
    commands: list[list[str]] = []
    seen_total: list[int] = []

    def runner(command, log_path):
        commands.append(list(command))
        commands_seen = json.loads((job / "progress.json").read_text("utf-8"))
        seen_total.append(commands_seen["stage_total"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("$ deneme\nok\n", encoding="utf-8")
        if "--work" in command and command[2] == "recon.export":
            _write_json(job / "out" / "result.json", {"ok": True, "error_x95_pct": 35.0,
                                                     "scale": {"m_per_unit": 0.96}})
        return 0

    worker = W.JobWorker(root, runner=runner)
    processed = worker.run_once()

    assert len(processed) == 1 and processed[0]["ok"] is True
    modules = [command[2] for command in commands]
    assert modules == ["recon.run"] * 4 + ["recon.estimate", "recon.export"]
    assert [command[5:7] for command in commands[:4]] == [
        ["--from", "masks"], ["--from", "sfm"], ["--from", "dense"], ["--from", "facades"]]
    assert seen_total == [6] * 6
    progress = json.loads((job / "progress.json").read_text("utf-8"))
    assert progress["state"] == "done"
    assert progress["stage"] == "export" and progress["stage_index"] == 6
    assert progress["error"] is None
    assert progress["message"] == W.DONE_MESSAGE
    assert progress["attempts"] == 1
    assert processed[0]["result"]["scale"] == {"m_per_unit": 0.96}
    assert worker.pending() == []


def test_process_marks_failed_with_log_tail(tmp_path: Path):
    root = tmp_path / "jobs"
    job = _make_job(root, "1" * 16)

    def runner(command, log_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if command[2] == "recon.run" and "sfm" in command:
            log_path.write_text("$ sfm\n[sfm] HATA: kayıtlı kare yok\n", encoding="utf-8")
            return 3
        log_path.write_text("ok\n", encoding="utf-8")
        return 0

    worker = W.JobWorker(root, runner=runner)
    processed = worker.run_once()

    assert processed[0]["ok"] is False and processed[0]["stage"] == "sfm"
    progress = json.loads((job / "progress.json").read_text("utf-8"))
    assert progress["state"] == "failed"
    assert progress["stage"] == "sfm" and progress["stage_index"] == 2
    assert progress["error"] == "sfm: [sfm] HATA: kayıtlı kare yok"
    assert progress["message"] == "Kamera pozları çıkarılıyor: başarısız"


def test_process_skips_stages_and_updates_total(tmp_path: Path):
    root = tmp_path / "jobs"
    _make_job(root, "2" * 16)
    worker = W.JobWorker(root, runner=lambda command, log: 0, skip=["estimate", "export"])
    processed = worker.run_once()

    progress = json.loads((root / ("2" * 16) / "progress.json").read_text("utf-8"))
    assert processed[0]["ok"] is True
    assert progress["stage_total"] == 4 and progress["stage_index"] == 4
    assert progress["stage"] == "facades"


def test_skip_rejects_unknown_stage(tmp_path: Path):
    with pytest.raises(ValueError):
        W.JobWorker(tmp_path, skip=["uydurma"])


def test_recover_running_requeues_then_fails(tmp_path: Path):
    root = tmp_path / "jobs"
    first = _make_job(root, "3" * 16)
    second = _make_job(root, "4" * 16)
    _write_json(first / "progress.json",
                {"state": "running", "stage": "sfm", "stage_index": 2, "attempts": 1,
                 "started": "2026-12-13T10:00:00+03:00"})
    _write_json(second / "progress.json",
                {"state": "running", "stage": "dense", "stage_index": 3, "attempts": 2})

    worker = W.JobWorker(root, runner=lambda command, log: 0, max_attempts=2)
    worker.recover_running()

    requeued = json.loads((first / "progress.json").read_text("utf-8"))
    aborted = json.loads((second / "progress.json").read_text("utf-8"))
    assert requeued["state"] == "queued" and requeued["error"] is None
    assert "yeniden" in requeued["message"].lower()
    assert aborted["state"] == "failed" and aborted["error"]
    assert worker.pending() == [first]


def test_attempt_limit_stops_retrying(tmp_path: Path):
    root = tmp_path / "jobs"
    job = _make_job(root, "5" * 16)
    _write_json(job / "progress.json", {"state": "queued", "attempts": 2})

    worker = W.JobWorker(root, runner=lambda command, log: 0, max_attempts=2)
    processed = worker.run_once()

    assert processed[0]["ok"] is False
    progress = json.loads((job / "progress.json").read_text("utf-8"))
    assert progress["state"] == "failed" and "deneme" in progress["error"]


def test_environment_sets_thread_limits(tmp_path: Path):
    worker = W.JobWorker(tmp_path, threads=2)
    environment = worker.environment()
    for key in W.THREAD_ENV_KEYS:
        assert environment[key] == "2"


def test_loop_processes_job_and_stops(tmp_path: Path):
    root = tmp_path / "jobs"
    job = _make_job(root, "6" * 16)

    thread = W.start_worker_thread(root, runner=lambda command, log: 0, poll_s=0.05)
    assert thread is W.start_worker_thread(root)  # ikinci çağrı aynı iş parçacığı
    try:
        deadline = 200
        for _ in range(deadline):
            progress = W.read_json(job / "progress.json") or {}
            if progress.get("state") == "done":
                break
            thread.join(0.05)
    finally:
        W.stop_worker_thread(root)
    progress = W.read_json(job / "progress.json") or {}
    assert progress.get("state") == "done"
    assert W.get_worker(root) is None
    assert not thread.is_alive()


def test_cli_once_with_empty_root(tmp_path: Path, capsys):
    root = tmp_path / "jobs"
    root.mkdir()
    code = W.main(["--root", str(root), "--once"])
    assert code == 0
    assert "işlenecek iş yok" in capsys.readouterr().out


class _FailingWorker:
    """CLI testi için: bütün aşamaları düşen işçi."""

    stages = ("masks",)

    def __init__(self, root, **_kwargs) -> None:
        self.root = Path(root)

    def run_once(self):
        return [{"ok": False, "job": "7" * 16, "stage": "masks", "returncode": 5,
                 "error": "masks: patladı"}]


def test_cli_once_returns_failure_when_stage_fails(tmp_path: Path, monkeypatch, capsys):
    root = tmp_path / "jobs"
    _make_job(root, "7" * 16)
    monkeypatch.setattr(W, "JobWorker", _FailingWorker)
    code = W.main(["--root", str(root), "--once"])
    out = capsys.readouterr().out
    assert code == 1
    assert "HATA" in out and "masks: patladı" in out
