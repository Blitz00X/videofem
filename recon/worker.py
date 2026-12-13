"""recon.worker: yükleme biten işleri sırayla işleyen tek iş parçacıklı kuyruk (PLAN2 §C2).

    python -m recon.worker --root <iş kökü> --once        # tek tur
    python -m recon.worker --root <iş kökü> --loop        # bekle-işle
    python -m recon.worker --root <iş kökü> --loop --skip estimate,export

Sunucu (``app.py``) iş parçacığını ``start_worker_thread(root)`` ile başlatır; API
döngüyü kendisi kurmaz.

Bir *iş*, ``recon.upload_store.JobStore``'un finalize ettiği klasördür (``frames.json``
+ ``meta.json`` + ``frames/``). Kuyruk her turda kökü tarar: finalize edilmiş ve
``progress.json`` durumu ``queued`` olan (ya da hiç ``progress.json`` olmayan) işleri
eskiden yeniye işler. Sunucu yeniden başlarsa yarıda kalmış (``running``) iş yeniden
kuyruğa alınır; ikinci kesintiden sonra ``failed`` işaretlenir (``max_attempts``).

Aşamalar (``progress.json`` alanları PLAN2 sözleşmesi):

    masks    recon.run --from masks   --to masks     (bina/nesne maskeleri)
    sfm      recon.run --from sfm     --to sfm       (kamera pozları)
    dense    recon.run --from dense   --to dense     (bulut / Poisson mesh)
    facades  recon.run --from facades --to facades   (+ meta.known → --facade-ref/--facade-check)
    estimate recon.estimate --work                   (C1: ölçek + hata)
    export   recon.export   --work                   (building.ply + önizlemeler + result.json)

Her aşama ayrı süreçte çalışır (pycolmap/torch durumu karışmasın) ve çıktısı
``<iş>/logs/<aşama>.out.log`` dosyasına yazılır; ``recon.run`` ayrıca kendi
``logs/<aşama>.log`` dosyasını tutar. Hata olursa son anlamlı satır ``error`` alanına
kısa mesaj olarak konur ve iş ``failed`` olur.

İş parçacığı sınırı: alt süreçlere ``OMP_NUM_THREADS`` / ``OPENBLAS_NUM_THREADS`` /
``MKL_NUM_THREADS`` / ``NUMEXPR_NUM_THREADS`` / ``VECLIB_MAXIMUM_THREADS`` ortam
değişkenleri (varsayılan 2) verilir. ``recon.run`` kendi bayraklarını sabit kurduğu
için ``recon.sfm --num-threads`` bu yoldan geçirilemiyor (Faz 1 dosyası değiştirilmedi);
bu yüzden pycolmap/Ceres iş parçacıkları yalnız ortam değişkeniyle kısıtlanır.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

__all__ = [
    "JobWorker",
    "STAGES",
    "STAGE_MESSAGES",
    "KNOWN_NAMES",
    "known_measures",
    "facade_arguments",
    "stage_arguments",
    "read_json",
    "write_json_atomic",
    "start_worker_thread",
    "stop_worker_thread",
    "get_worker",
    "main",
]

#: ``progress.json`` sırası ve ``stage_total`` (PLAN2 §"İş klasörü durumu").
STAGES = ("masks", "sfm", "dense", "facades", "estimate", "export")
STAGE_MESSAGES = {
    "masks": "Maskeler çıkarılıyor",
    "sfm": "Kamera pozları çıkarılıyor",
    "dense": "Nokta bulutu ve mesh",
    "facades": "Cephe ölçüleri hesaplanıyor",
    "estimate": "Ölçek ve tahmini hata",
    "export": "Dışa aktarım ve önizlemeler",
}
DONE_MESSAGE = "Hazır: 3B bina, ölçüler ve tahmini hata"
KNOWN_NAMES = ("uzun", "kisa", "yukseklik")
QUEUE_STATES = ("queued",)

THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

ERROR_TAIL_LINES = 6
ERROR_MAX_CHARS = 300


# --------------------------------------------------------------------------- #
# Küçük yardımcılar
# --------------------------------------------------------------------------- #


def now_iso() -> str:
    """Yerel saat diliminde ISO 8601 (``progress.json`` alanları)."""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def read_json(path: Any) -> Any:
    try:
        return json.loads(Path(path).read_text("utf-8"))
    except (OSError, ValueError):
        return None


def write_json_atomic(path: Any, payload: Any) -> None:
    """Yarım dosya bırakmadan JSON yaz (API aynı dosyayı okuyor)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.part")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8"
    )
    os.replace(tmp, path)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def known_measures(meta: Mapping[str, Any] | None) -> list[tuple[str, float]]:
    """``meta.known`` → ``[(ad, metre), ...]`` (geçersiz girdiler sessizce atılır).

    Kabul edilen biçimler::

        {"name": "kisa", "m": 2.30}                  # PLAN2 sözleşmesi
        [{"name": "kisa", "m": 2.30}, {"name": "uzun", "m": 4.49}]
        {"kisa": 2.30, "uzun": 4.49}
    """
    if not isinstance(meta, Mapping):
        return []
    known = meta.get("known")
    entries: list[Any]
    if isinstance(known, Mapping) and "name" not in known:
        entries = [{"name": key, "m": value} for key, value in known.items()]
    elif isinstance(known, (list, tuple)):
        entries = list(known)
    else:
        entries = [known]

    out: list[tuple[str, float]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        name = entry.get("name")
        value = entry.get("m", entry.get("metre"))
        if name not in KNOWN_NAMES or not _is_number(value):
            continue
        metres = float(value)
        if not (metres > 0.0):
            continue
        if any(existing == name for existing, _ in out):
            continue
        out.append((str(name), metres))
    return out


def facade_arguments(meta: Mapping[str, Any] | None) -> list[str]:
    """``meta.known`` → ``recon.facades`` bayrakları (ilk ölçü referans, kalanı kontrol)."""
    arguments: list[str] = []
    for index, (name, metres) in enumerate(known_measures(meta)):
        flag = "--facade-ref" if index == 0 else "--facade-check"
        arguments += [flag, f"{name}={metres:g}"]
    return arguments


def stage_arguments(
    stage: str,
    meta: Mapping[str, Any] | None,
    *,
    device: str = "cpu",
) -> list[str]:
    """Bir aşamanın ``recon.run``/modül bayrakları (``--work`` hariç)."""
    if stage in ("masks", "sfm", "dense", "facades"):
        arguments = ["--from", stage, "--to", stage]
        if stage == "masks":
            arguments += ["--device", device]
        if stage == "facades":
            arguments += facade_arguments(meta)
        return arguments
    return []


def _log_tail(path: Path, lines: int = ERROR_TAIL_LINES) -> list[str]:
    try:
        text = path.read_text("utf-8", errors="replace")
    except OSError:
        return []
    interesting = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.startswith("$ ")
    ]
    return interesting[-lines:]


# --------------------------------------------------------------------------- #
# İşçi
# --------------------------------------------------------------------------- #


class JobWorker:
    """Tek iş parçacıklı kuyruk: finalize edilmiş işleri sırayla işler."""

    def __init__(
        self,
        root: Path | str,
        *,
        python: str | None = None,
        threads: int = 2,
        poll_s: float = 2.0,
        skip: Iterable[str] = (),
        device: str = "cpu",
        repo: Path | str | None = None,
        runner: Callable[[Sequence[str], Path], int] | None = None,
        max_attempts: int = 2,
        stage_timeout_s: float | None = 3600.0,
        env: Mapping[str, str] | None = None,
        clock: Callable[[], str] | None = None,
    ) -> None:
        self.root = Path(root)
        self.python = python or sys.executable
        self.threads = max(1, int(threads))
        self.poll_s = float(poll_s)
        skipped = {str(item) for item in skip}
        unknown = skipped - set(STAGES)
        if unknown:
            raise ValueError(f"bilinmeyen aşama: {', '.join(sorted(unknown))}")
        self.stages: tuple[str, ...] = tuple(stage for stage in STAGES if stage not in skipped)
        self.device = device
        self.repo = Path(repo) if repo is not None else Path(__file__).resolve().parent.parent
        self.runner = runner
        self.max_attempts = max(1, int(max_attempts))
        self.stage_timeout_s = stage_timeout_s
        self._env_extra = dict(env or {})
        self._clock = clock or now_iso
        self._stop = threading.Event()

    # -- kök tarama ---------------------------------------------------------
    def job_dirs(self) -> list[Path]:
        """Kök altındaki aday klasörler (gizli/alt çizgi ile başlayanlar hariç)."""
        if not self.root.is_dir():
            return []
        candidates = [
            entry
            for entry in self.root.iterdir()
            if entry.is_dir() and not entry.name.startswith((".", "_"))
        ]
        return sorted(candidates, key=self._job_order)

    def _job_order(self, job: Path) -> tuple[float, str]:
        for name in ("frames.json", "meta.json"):
            try:
                return ((job / name).stat().st_mtime, job.name)
            except OSError:
                continue
        return (0.0, job.name)

    def is_finalized(self, job: Path) -> bool:
        """Yükleme bitmiş mi: kareler var **ve** finalize damgası yazılmış."""
        frames_dir = Path(job) / "frames"
        if not frames_dir.is_dir():
            return False
        try:
            if not any(frames_dir.glob("*.jpg")):
                return False
        except OSError:  # pragma: no cover - eşzamanlı silme
            return False
        state = read_json(Path(job) / "_job" / "state.json")
        if isinstance(state, Mapping) and state.get("finalized_at"):
            return True
        meta = read_json(Path(job) / "meta.json")
        return isinstance(meta, Mapping) and bool(meta.get("finalized_at"))

    def progress(self, job: Path) -> dict[str, Any] | None:
        payload = read_json(Path(job) / "progress.json")
        return payload if isinstance(payload, Mapping) else None

    def _state(self, job: Path) -> str:
        payload = self.progress(job)
        return str(payload.get("state")) if payload else ""

    def pending(self) -> list[Path]:
        """İşlenecek işler: finalize edilmiş, durumu ``queued`` ya da hiç ilerleme yok."""
        out: list[Path] = []
        for job in self.job_dirs():
            if not self.is_finalized(job):
                continue
            state = self._state(job)
            if state in ("", "queued") or state in QUEUE_STATES:
                out.append(job)
        return out

    # -- ilerleme ----------------------------------------------------------
    def write_progress(
        self,
        job: Path,
        *,
        state: str,
        stage: str | None,
        stage_index: int,
        message: str,
        started: str,
        error: str | None = None,
        attempts: int = 0,
    ) -> dict[str, Any]:
        payload = {
            "state": state,
            "stage": stage,
            "stage_index": int(stage_index),
            "stage_total": len(self.stages),
            "message": message,
            "started": started,
            "updated": self._clock(),
            "error": error,
            "attempts": int(attempts),
        }
        write_json_atomic(Path(job) / "progress.json", payload)
        return payload

    def recover_running(self) -> list[dict[str, Any]]:
        """Yeniden başlatma sonrası ``running`` kalmış işleri kuyruğa alır.

        Deneme sayısı ``max_attempts``e ulaştıysa iş ``failed`` işaretlenir; aksi
        hâlde yeniden kuyruğa alınır (süreç çökmüş olabilir).
        """
        recovered: list[dict[str, Any]] = []
        for job in self.job_dirs():
            payload = self.progress(job)
            if not payload or payload.get("state") != "running":
                continue
            attempts = int(payload.get("attempts") or 0)
            started = str(payload.get("started") or self._clock())
            if attempts >= self.max_attempts:
                state, message = "failed", "Sunucu yeniden başladı; iş yarıda kaldı."
                error = f"{payload.get('stage') or 'işlem'}: yeniden başlatma ile kesildi"
            else:
                state, message, error = (
                    "queued",
                    "Sunucu yeniden başladı; iş yeniden kuyruğa alındı.",
                    None,
                )
            recovered.append(
                self.write_progress(
                    job,
                    state=state,
                    stage=payload.get("stage"),
                    stage_index=int(payload.get("stage_index") or 0),
                    message=message,
                    started=started,
                    error=error,
                    attempts=attempts,
                )
            )
        return recovered

    # -- komutlar ----------------------------------------------------------
    def command(self, stage: str, job: Path, meta: Mapping[str, Any] | None = None) -> list[str]:
        """Bir aşamanın komut satırı."""
        if stage not in STAGES:
            raise ValueError(f"bilinmeyen aşama: {stage}")
        if meta is None:
            meta = read_json(Path(job) / "meta.json")
            meta = meta if isinstance(meta, Mapping) else {}
        if stage in ("masks", "sfm", "dense", "facades"):
            return [
                self.python,
                "-m",
                "recon.run",
                "--work",
                str(job),
                *stage_arguments(stage, meta, device=self.device),
            ]
        return [self.python, "-m", f"recon.{stage}", "--work", str(job)]

    def environment(self) -> dict[str, str]:
        environment = os.environ.copy()
        for key in THREAD_ENV_KEYS:
            environment[key] = str(self.threads)
        environment.setdefault("PYTHONUNBUFFERED", "1")
        environment.setdefault("TOKENIZERS_PARALLELISM", "false")
        environment.update(self._env_extra)
        return environment

    def _default_runner(self, command: Sequence[str], log_path: Path) -> int:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log:
            log.write("$ " + " ".join(command) + "\n")
            log.flush()
            try:
                proc = subprocess.run(
                    list(command),
                    cwd=str(self.repo),
                    env=self.environment(),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=self.stage_timeout_s,
                )
            except subprocess.TimeoutExpired:
                log.write(f"\n[worker] zaman aşımı: {self.stage_timeout_s} sn\n")
                log.flush()
                return 124
            except FileNotFoundError as exc:
                log.write(f"\n[worker] komut çalıştırılamadı: {exc}\n")
                return 127
        return int(proc.returncode)

    def _run(self, stage: str, job: Path) -> int:
        log_path = Path(job) / "logs" / f"{stage}.out.log"
        command = self.command(stage, job)
        if self.runner is not None:
            return int(self.runner(command, log_path))
        return self._default_runner(command, log_path)

    def failure_message(self, stage: str, job: Path) -> str:
        """Hata mesajı: aşama günlüğünün son anlamlı satırları (kısa tutulur)."""
        for name in (f"{stage}.log", f"{stage}.out.log"):
            tail = _log_tail(Path(job) / "logs" / name)
            if tail:
                text = tail[-1]
                if len(text) > ERROR_MAX_CHARS:
                    text = text[: ERROR_MAX_CHARS - 1] + "…"
                return f"{stage}: {text}"
        return f"{stage}: aşama hata koduyla çıktı"

    # -- işleme ------------------------------------------------------------
    def process(self, job: Path) -> dict[str, Any]:
        """Bir işi baştan sona işler; ``progress.json``ı her aşamada günceller."""
        job = Path(job)
        previous = self.progress(job) or {}
        attempts = int(previous.get("attempts") or 0) + 1
        started = str(previous.get("started") or self._clock())
        (job / "logs").mkdir(parents=True, exist_ok=True)

        if attempts > self.max_attempts:
            payload = self.write_progress(
                job,
                state="failed",
                stage=previous.get("stage"),
                stage_index=int(previous.get("stage_index") or 0),
                message="İş çok kez yarıda kaldı; yeniden denenmiyor.",
                started=started,
                error="deneme sınırı aşıldı",
                attempts=attempts,
            )
            return {"ok": False, "job": job.name, "progress": payload}

        total = len(self.stages)
        for index, stage in enumerate(self.stages, start=1):
            self.write_progress(
                job,
                state="running",
                stage=stage,
                stage_index=index,
                message=STAGE_MESSAGES.get(stage, stage),
                started=started,
                error=None,
                attempts=attempts,
            )
            returncode = self._run(stage, job)
            if returncode != 0:
                error = self.failure_message(stage, job)
                payload = self.write_progress(
                    job,
                    state="failed",
                    stage=stage,
                    stage_index=index,
                    message=f"{STAGE_MESSAGES.get(stage, stage)}: başarısız",
                    started=started,
                    error=error,
                    attempts=attempts,
                )
                return {"ok": False, "job": job.name, "stage": stage,
                        "returncode": returncode, "error": error, "progress": payload}

        payload = self.write_progress(
            job,
            state="done",
            stage=self.stages[-1] if self.stages else None,
            stage_index=total,
            message=DONE_MESSAGE,
            started=started,
            error=None,
            attempts=attempts,
        )
        result = read_json(job / "out" / "result.json")
        return {
            "ok": True,
            "job": job.name,
            "progress": payload,
            "result": result if isinstance(result, Mapping) else None,
        }

    def run_once(self) -> list[dict[str, Any]]:
        """Tek tur: kesilmiş işleri toparla, kuyruğu baştan sona işle."""
        self.recover_running()
        processed: list[dict[str, Any]] = []
        for job in self.pending():
            if self._stop.is_set():
                break
            processed.append(self.process(job))
        return processed

    def loop(self, stop_event: threading.Event | None = None) -> None:
        """Bekle-işle döngüsü (API iş parçacığı ve ``--loop``)."""
        stop = stop_event or self._stop
        while not stop.is_set():
            try:
                processed = self.run_once()
            except Exception as exc:  # döngü tek hatada durmaz
                print(f"[worker] tur hatası: {exc}", file=sys.stderr, flush=True)
                processed = []
            if not processed:
                stop.wait(self.poll_s)

    def stop(self) -> None:
        self._stop.set()


# --------------------------------------------------------------------------- #
# Sunucu tarafı (app.py) girişi
# --------------------------------------------------------------------------- #

_WORKERS: dict[str, JobWorker] = {}
_THREADS: dict[str, threading.Thread] = {}
_REGISTRY_LOCK = threading.Lock()


def start_worker_thread(root: Path | str, **kwargs: Any) -> threading.Thread:
    """Kök için arka plan işçisini başlatır (aynı kök için ikinci kez başlatmaz)."""
    key = str(Path(root).resolve())
    with _REGISTRY_LOCK:
        thread = _THREADS.get(key)
        if thread is not None and thread.is_alive():
            return thread
        worker = JobWorker(root, **kwargs)
        thread = threading.Thread(
            target=worker.loop, name=f"recon-worker:{key}", daemon=True
        )
        _WORKERS[key] = worker
        _THREADS[key] = thread
        thread.start()
        return thread


def stop_worker_thread(root: Path | str, timeout: float = 5.0) -> None:
    """İşçiyi durdurur (testler ve kapanış için)."""
    key = str(Path(root).resolve())
    with _REGISTRY_LOCK:
        worker = _WORKERS.pop(key, None)
        thread = _THREADS.pop(key, None)
    if worker is not None:
        worker.stop()
    if thread is not None and thread.is_alive():
        thread.join(timeout)


def get_worker(root: Path | str) -> JobWorker | None:
    """Kayıtlı işçi (yoksa ``None``)."""
    return _WORKERS.get(str(Path(root).resolve()))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m recon.worker",
        description="Yüklemesi biten recon işlerini sırayla işler (PLAN2 §C2).",
    )
    parser.add_argument("--root", required=True, type=Path, help="iş klasörlerinin kökü")
    parser.add_argument("--once", action="store_true", help="tek tur işle ve çık")
    parser.add_argument("--loop", action="store_true", help="bekle-işle döngüsü")
    parser.add_argument("--threads", type=int, default=2, help="alt süreçler için iş parçacığı (varsayılan 2)")
    parser.add_argument("--poll", type=float, default=2.0, help="döngü bekleme aralığı (sn)")
    parser.add_argument("--skip", default="", help="atlanacak aşamalar (virgülle: estimate,export)")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"), help="maske aygıtı")
    parser.add_argument("--max-attempts", type=int, default=2, help="yeniden başlatma sonrası deneme sınırı")
    parser.add_argument("--timeout", type=float, default=3600.0, help="aşama zaman aşımı (sn; 0 = yok)")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.once and args.loop:
        raise SystemExit("--once ve --loop birlikte verilemez")
    skip = [item.strip() for item in str(args.skip or "").split(",") if item.strip()]
    worker = JobWorker(
        args.root,
        threads=args.threads,
        poll_s=args.poll,
        skip=skip,
        device=args.device,
        max_attempts=args.max_attempts,
        stage_timeout_s=(args.timeout or None),
    )
    print(f"[worker] kök: {worker.root} · aşamalar: {', '.join(worker.stages)}", flush=True)
    if args.loop:
        try:
            worker.loop()
        except KeyboardInterrupt:  # pragma: no cover - elle kapatma
            print("[worker] kapatıldı", flush=True)
        return 0
    processed = worker.run_once()
    failed = [item for item in processed if not item.get("ok")]
    for item in processed:
        result = item.get("result") or {}
        scale = (result.get("scale") or {}) if isinstance(result, Mapping) else {}
        summary = ""
        if item.get("ok"):
            summary = (
                f"tamam · ölçek {scale.get('m_per_unit')} · "
                f"hata ±%{result.get('error_x95_pct')}"
            )
        else:
            summary = f"HATA · {item.get('error')}"
        if not args.quiet:
            print(f"[worker] {item.get('job')}: {summary}", flush=True)
    if not processed and not args.quiet:
        print("[worker] işlenecek iş yok", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
