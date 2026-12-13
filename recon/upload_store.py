"""Resumable frame-upload store for the in-browser frame extraction path.

This module is the server side of ``site/recon/chunk-upload.js`` (recon/PLAN.md
§5, package A5).  It knows nothing about HTTP: ``app.py`` is expected to expose
the endpoints below and delegate to the methods here.

    POST /api/recon/jobs                        -> create_job()
    PUT  /api/recon/jobs/<job>/frames/<name>    -> put_frame()
    GET  /api/recon/jobs/<job>                  -> job_status()
    POST /api/recon/jobs/<job>/meta             -> set_meta()
    POST /api/recon/jobs/<job>/finalize         -> finalize()

A job directory *is* a recon work directory (PLAN.md §4), so A1-A4 can run on it
directly once the upload is finalised::

    <root>/<job_id>/
      frames/000001.jpg          # only *kept* frames, uploaded one per request
      frames.json                # written by finalize()
      meta.json                  # written by finalize()
      _job/state.json            # upload state (timestamps, client meta)

Design choices
--------------
* The frame list is derived from the filesystem, never from in-memory state, so
  a server restart mid-upload loses nothing and a resume only re-sends what is
  genuinely missing.
* Frame names are restricted to ``^[0-9]{6}\\.jpg$`` and job ids to a 32-hex
  token; both are re-checked after ``resolve()`` so no request can escape the
  job directory (path traversal, absolute paths, symlink tricks).
* Re-uploading a name is idempotent.  Identical bytes are a no-op, different
  bytes replace the file and are reported as such (a browser that re-extracts a
  video has no other way to fix a frame).
* ``finalize()`` refuses to guess: with no frames it raises instead of writing an
  empty work directory, and it copies per-frame sharpness/kept/reason from the
  client manifest when the browser sends one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any, Callable, Iterable, Mapping

__all__ = [
    "JobStore",
    "StoreError",
    "JobNotFound",
    "InvalidJobId",
    "InvalidFrameName",
    "InvalidFrameData",
    "FrameTooLarge",
    "TooManyFrames",
    "InvalidMeta",
    "EmptyJob",
    "FRAME_NAME_RE",
    "JOB_ID_RE",
    "MAX_FRAME_BYTES",
    "MAX_FRAMES",
]

FRAME_NAME_RE = re.compile(r"^[0-9]{6}\.jpg$")
JOB_ID_RE = re.compile(r"^[0-9a-f]{16}$")

#: A full-resolution JPEG frame from a phone (4K, q=0.92) is well under 12 MB.
MAX_FRAME_BYTES = 12 * 1024 * 1024
#: 4 minutes at 2 frames/s minus rejects; a hard cap keeps one client from
#: filling the disk.
MAX_FRAMES = 500
#: The client manifest is JSON metadata, not image data.
MAX_META_BYTES = 4 * 1024 * 1024

JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"

FRAME_MANIFEST_KEYS = ("name", "t", "src", "sharpness", "kept", "reason", "width", "height")


class StoreError(Exception):
    """Base class for every user-input rejection (code is stable, safe to expose)."""

    code = "store_error"

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"error": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


class InvalidJobId(StoreError):
    code = "invalid_job_id"


class JobNotFound(StoreError):
    code = "job_not_found"


class InvalidFrameName(StoreError):
    code = "invalid_frame_name"


class InvalidFrameData(StoreError):
    code = "invalid_frame_data"


class FrameTooLarge(StoreError):
    code = "frame_too_large"


class TooManyFrames(StoreError):
    code = "too_many_frames"


class InvalidMeta(StoreError):
    code = "invalid_meta"


class EmptyJob(StoreError):
    code = "empty_job"


def _iso(ts: float) -> str:
    """UTC ISO-8601 with a trailing Z, second resolution."""
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _mtime_iso(path: Path) -> str:
    try:
        return _iso(path.stat().st_mtime)
    except OSError:  # pragma: no cover - file vanished between list and stat
        return _iso(time.time())


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass
class JobStore:
    """Filesystem-backed upload job store.

    Parameters
    ----------
    root:
        Directory that holds one sub-directory per job.  Created on demand.
    max_frame_bytes / max_frames / max_meta_bytes:
        Hard limits; each violation raises a :class:`StoreError` subclass.
    clock:
        Callable returning epoch seconds.  Injectable for deterministic tests.
    """

    root: Path | str
    max_frame_bytes: int = MAX_FRAME_BYTES
    max_frames: int = MAX_FRAMES
    max_meta_bytes: int = MAX_META_BYTES
    clock: Callable[[], float] = field(default=time.time, repr=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self._root_resolved = self.root.resolve()

    # ------------------------------------------------------------------ paths
    def _job_dir(self, job_id: Any) -> Path:
        if not isinstance(job_id, str) or not JOB_ID_RE.fullmatch(job_id):
            raise InvalidJobId("job id must be a 16-character lowercase hex token")
        path = (self.root / job_id).resolve()
        # Defence in depth: the regex already forbids separators, but a symlink
        # planted inside root must not redirect writes outside of it.
        if path != self._root_resolved / job_id:
            raise InvalidJobId("job path escapes the store root")
        if not path.is_dir():
            raise JobNotFound(f"unknown job: {job_id}")
        return path

    def _frames_dir(self, job_id: Any) -> Path:
        return self._job_dir(job_id) / "frames"

    def _state_path(self, job_id: Any) -> Path:
        return self._job_dir(job_id) / "_job" / "state.json"

    # ------------------------------------------------------------------ state
    def _read_state(self, job_id: str) -> dict[str, Any]:
        path = self._state_path(job_id)
        try:
            with path.open("r", encoding="utf-8") as handle:
                state = json.load(handle)
        except FileNotFoundError:
            state = {}
        except (OSError, json.JSONDecodeError):
            state = {}
        if not isinstance(state, dict):
            state = {}
        return state

    def _write_state(self, job_id: str, state: Mapping[str, Any]) -> None:
        _atomic_write_json(self._state_path(job_id), dict(state))

    def _touch_state(self, job_id: str, **changes: Any) -> dict[str, Any]:
        state = self._read_state(job_id)
        state.update(changes)
        state["updated_at"] = _iso(self.clock())
        self._write_state(job_id, state)
        return state

    def _frame_files(self, job_id: str) -> list[Path]:
        frames_dir = self._frames_dir(job_id)
        if not frames_dir.is_dir():
            return []
        files = [p for p in frames_dir.iterdir() if p.is_file() and FRAME_NAME_RE.fullmatch(p.name)]
        return sorted(files, key=lambda p: p.name)

    # ------------------------------------------------------------------- meta
    def _validate_meta(self, meta: Any) -> dict[str, Any]:
        if meta is None:
            return {}
        if not isinstance(meta, Mapping):
            raise InvalidMeta("meta must be a JSON object")
        try:
            encoded = json.dumps(dict(meta), ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise InvalidMeta(f"meta is not JSON serialisable: {exc}") from exc
        if len(encoded) > self.max_meta_bytes:
            raise InvalidMeta(
                "meta is too large", bytes=len(encoded), limit=self.max_meta_bytes
            )

        clean = dict(meta)
        for key in ("fps", "duration", "sample_fps", "window_sec", "jpeg_quality"):
            if key in clean and clean[key] is not None and not _is_number(clean[key]):
                raise InvalidMeta(f"{key} must be a number or null")
        if "webxr" in clean and not isinstance(clean["webxr"], bool):
            raise InvalidMeta("webxr must be a boolean")
        gps = clean.get("gps")
        if gps is not None:
            if (
                not isinstance(gps, (list, tuple))
                or len(gps) != 2
                or not all(_is_number(v) for v in gps)
            ):
                raise InvalidMeta("gps must be [lat, lon] numbers or null")
            clean["gps"] = [float(gps[0]), float(gps[1])]

        frames = clean.get("frames")
        if frames is not None:
            if not isinstance(frames, list):
                raise InvalidMeta("frames must be a list")
            if len(frames) > self.max_frames * 4:
                raise InvalidMeta("frames manifest is too long", entries=len(frames))
            cleaned_frames: list[dict[str, Any]] = []
            for entry in frames:
                if not isinstance(entry, Mapping):
                    raise InvalidMeta("each frames entry must be an object")
                name = entry.get("name")
                if not isinstance(name, str) or not FRAME_NAME_RE.fullmatch(name):
                    raise InvalidFrameName(
                        "frame manifest names must match ^[0-9]{6}\\.jpg$", name=name
                    )
                item = {k: entry.get(k) for k in FRAME_MANIFEST_KEYS if k in entry}
                cleaned_frames.append(item)
            clean["frames"] = cleaned_frames
        return clean

    # ------------------------------------------------------------------- jobs
    def create_job(self, meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Create an empty job; the returned ``job_id`` is the resume key."""
        clean_meta = self._validate_meta(meta)
        self.root.mkdir(parents=True, exist_ok=True)
        for _ in range(8):
            job_id = secrets.token_hex(8)
            job_dir = self.root / job_id
            try:
                job_dir.mkdir()
            except FileExistsError:
                continue
            (job_dir / "frames").mkdir()
            (job_dir / "_job").mkdir()
            created = _iso(self.clock())
            self._write_state(
                job_id,
                {
                    "job_id": job_id,
                    "created_at": created,
                    "updated_at": created,
                    "finalized_at": None,
                    "meta": clean_meta,
                    "frame_count": 0,
                    "bytes_total": 0,
                },
            )
            return {
                "job_id": job_id,
                "created_at": created,
                "max_frames": self.max_frames,
                "max_frame_bytes": self.max_frame_bytes,
            }
        raise StoreError("could not allocate a job directory")  # pragma: no cover

    def put_frame(self, job_id: str, name: str, data: bytes | bytearray | memoryview) -> dict[str, Any]:
        """Store one JPEG frame.  Safe to call again with the same name."""
        if not isinstance(name, str) or not FRAME_NAME_RE.fullmatch(name):
            raise InvalidFrameName(
                "frame name must match ^[0-9]{6}\\.jpg$", name=name
            )
        frames_dir = self._frames_dir(job_id)  # validates the job id and existence
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise InvalidFrameData("frame body must be bytes")
        payload = bytes(data)
        if not payload:
            raise InvalidFrameData("frame body is empty")
        if len(payload) > self.max_frame_bytes:
            raise FrameTooLarge(
                "frame exceeds the size limit", bytes=len(payload), limit=self.max_frame_bytes
            )
        if not payload.startswith(JPEG_SOI) or not payload.endswith(JPEG_EOI):
            raise InvalidFrameData("frame body is not a complete JPEG (SOI/EOI missing)")

        target = frames_dir / name
        existing = self._frame_files(job_id)
        replacing = False
        if target.exists():
            try:
                if target.read_bytes() == payload:
                    size = len(payload)
                    return {
                        "job_id": job_id,
                        "name": name,
                        "bytes": size,
                        "written": False,
                        "duplicate": True,
                        "frame_count": len(existing),
                        "bytes_total": sum(_safe_size(p) for p in existing),
                    }
            except OSError:  # pragma: no cover - unreadable file, overwrite below
                pass
            replacing = True
        elif len(existing) >= self.max_frames:
            raise TooManyFrames(
                "job already holds the maximum number of frames",
                frame_count=len(existing),
                limit=self.max_frames,
            )

        frames_dir.mkdir(exist_ok=True)
        _atomic_write_bytes(target, payload)
        files = self._frame_files(job_id)
        bytes_total = sum(_safe_size(p) for p in files)
        self._touch_state(job_id, frame_count=len(files), bytes_total=bytes_total)
        return {
            "job_id": job_id,
            "name": name,
            "bytes": len(payload),
            "written": True,
            "duplicate": False,
            "replaced": replacing,
            "frame_count": len(files),
            "bytes_total": bytes_total,
        }

    def set_meta(self, job_id: str, meta: Mapping[str, Any]) -> dict[str, Any]:
        """Replace the client-supplied metadata blob (video info, frame manifest)."""
        self._job_dir(job_id)
        clean_meta = self._validate_meta(meta)
        self._touch_state(job_id, meta=clean_meta)
        return {"job_id": job_id, "meta_keys": sorted(clean_meta), "updated_at": _iso(self.clock())}

    def job_status(self, job_id: str) -> dict[str, Any]:
        """What the server already has.  The browser resumes from exactly this."""
        self._job_dir(job_id)
        state = self._read_state(job_id)
        files = self._frame_files(job_id)
        names = [p.name for p in files]
        frames = [
            {"name": p.name, "bytes": _safe_size(p), "received_at": _mtime_iso(p)}
            for p in files
        ]
        gaps = _gaps(names)
        next_index = int(names[-1][:6]) + 1 if names else 1
        return {
            "job_id": job_id,
            "created_at": state.get("created_at"),
            "updated_at": state.get("updated_at"),
            "finalized_at": state.get("finalized_at"),
            "finalized": bool(state.get("finalized_at")),
            "frame_count": len(frames),
            "frames": frames,
            "names": names,
            "gaps": gaps,
            "next_index": next_index,
            "bytes_total": sum(item["bytes"] for item in frames),
            "max_frames": self.max_frames,
            "max_frame_bytes": self.max_frame_bytes,
            "complete": bool(frames) and not gaps,
        }

    def finalize(self, job_id: str) -> dict[str, Any]:
        """Turn the uploaded frames into a recon work directory (frames.json + meta.json)."""
        self._job_dir(job_id)
        status = self.job_status(job_id)
        if status["frame_count"] == 0:
            raise EmptyJob("cannot finalise a job without frames")

        state = self._read_state(job_id)
        client_meta = state.get("meta") or {}
        if not isinstance(client_meta, Mapping):
            client_meta = {}
        manifest = {
            entry["name"]: entry
            for entry in client_meta.get("frames", [])
            if isinstance(entry, Mapping) and isinstance(entry.get("name"), str)
        }

        frames_json: list[dict[str, Any]] = []
        for item in status["frames"]:
            entry = manifest.get(item["name"], {})
            frames_json.append(
                {
                    "name": item["name"],
                    "t": entry.get("t"),
                    "src": entry.get("src") or "browser",
                    "sharpness": entry.get("sharpness"),
                    "kept": True if entry.get("kept") is None else bool(entry.get("kept")),
                    "reason": entry.get("reason") or "uploaded",
                    "width": entry.get("width"),
                    "height": entry.get("height"),
                }
            )

        job_dir = self._job_dir(job_id)
        now = _iso(self.clock())
        meta_json: dict[str, Any] = {
            key: value
            for key, value in client_meta.items()
            if key not in {"frames", "source", "frame_count", "finalized_at"}
        }
        # ``fps`` keeps the meaning A1 (recon/frames.py) gives it: the candidate
        # sampling rate. A client that only sends ``sample_fps`` still ends up
        # with a usable value; the clip's own rate lives in ``native_fps``.
        if not _is_number(meta_json.get("fps")):
            fallback = client_meta.get("sample_fps")
            meta_json["fps"] = fallback if _is_number(fallback) else None
        meta_json.setdefault("native_fps", client_meta.get("native_fps"))
        meta_json.setdefault("duration", client_meta.get("duration"))
        meta_json["source"] = "frames"
        meta_json.setdefault("webxr", bool(client_meta.get("webxr", False)))
        meta_json.setdefault("gps", client_meta.get("gps"))
        meta_json["frame_count"] = len(frames_json)
        meta_json["finalized_at"] = now

        _atomic_write_json(job_dir / "frames.json", frames_json)
        _atomic_write_json(job_dir / "meta.json", meta_json)
        self._touch_state(job_id, finalized_at=now)

        return {
            "job_id": job_id,
            "frame_count": len(frames_json),
            "bytes_total": status["bytes_total"],
            "gaps": status["gaps"],
            "complete": status["complete"],
            "finalized_at": now,
            "work_dir": str(job_dir),
            "frames_json": str(job_dir / "frames.json"),
            "meta_json": str(job_dir / "meta.json"),
        }

    # ------------------------------------------------------------------ misc
    def job_dir(self, job_id: str) -> Path:
        """Absolute path of a job directory (public, validated)."""
        return self._job_dir(job_id)


def _gaps(names: Iterable[str]) -> list[str]:
    """Missing frame names between the first and the last uploaded one."""
    ordered = sorted(names)
    if len(ordered) < 2:
        return []
    indices = [int(name[:6]) for name in ordered]
    present = set(indices)
    return [
        f"{index:06d}.jpg"
        for index in range(indices[0], indices[-1] + 1)
        if index not in present
    ]


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write through a unique temporary file so concurrent writers never collide.

    ``app.py`` answers requests from threads, so two ``PUT`` requests may write
    different frames, and therefore the same state file, at the same moment. A
    shared ``<name>.part`` would make one of them fail on a missing temporary.
    """
    tmp = path.with_name(
        f"{path.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.part"
    )
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _safe_size(path: Path) -> int:
    """Size in bytes, or 0 when a concurrent replace removed the file."""
    try:
        return path.stat().st_size
    except OSError:  # pragma: no cover - concurrent replace during listing
        return 0


def _atomic_write_json(path: Path, payload: Any) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    _atomic_write_bytes(path, encoded)


def main(argv: list[str] | None = None) -> int:
    """Tiny CLI so the store can be exercised without the HTTP layer."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m recon.upload_store",
        description="Resumable frame upload store (no HTTP server).",
    )
    parser.add_argument("--root", type=Path, required=True, help="directory that holds the jobs")
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create", help="create an empty job")
    p_create.add_argument("--meta", type=Path, help="JSON file with the client metadata")

    p_put = sub.add_parser("put", help="store one JPEG frame")
    p_put.add_argument("--job", required=True)
    p_put.add_argument("--name", required=True)
    p_put.add_argument("--file", type=Path, required=True)

    p_status = sub.add_parser("status", help="print the job status")
    p_status.add_argument("--job", required=True)

    p_final = sub.add_parser("finalize", help="write frames.json and meta.json")
    p_final.add_argument("--job", required=True)

    args = parser.parse_args(argv)
    store = JobStore(args.root)
    try:
        if args.command == "create":
            meta = json.loads(args.meta.read_text("utf-8")) if args.meta else None
            result = store.create_job(meta)
        elif args.command == "put":
            result = store.put_frame(args.job, args.name, args.file.read_bytes())
        elif args.command == "status":
            result = store.job_status(args.job)
        else:
            result = store.finalize(args.job)
    except StoreError as exc:
        print(json.dumps(exc.to_dict(), ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
