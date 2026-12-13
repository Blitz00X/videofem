"""videoFEM recon: tek komutla video -> metrik 3B bina.

Aşamalar (her biri ayrı süreçte, recon/PLAN.md §4 klasör sözleşmesiyle):
    frames -> masks -> sfm -> dense -> facades -> metric -> evaluate

Örnek:
    .venv/bin/python -m recon.run --input video1.mp4 --input fotolar/ --work work/trafo \
        --known "uzun:..." --check "kisa:..."
    .venv/bin/python -m recon.run --work work/trafo --from metric --known-3d 12,345=4.49

Her aşama ayrı süreçte çalışır (pycolmap/torch durumları birbirine karışmasın) ve
süresi ``run_report.json``'a yazılır. Bir aşama hata verirse sonraki aşamalar
çalışmaz; hata kodu ve son satırlar rapora geçer. Ölçek kaynağı yoksa metric aşaması
hata verir: uydurma ölçek üretilmez.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

STAGES = ("frames", "masks", "sfm", "dense", "facades", "metric", "evaluate")


def build_commands(args: argparse.Namespace) -> dict[str, list[str]]:
    py = [sys.executable, "-m"]
    w = ["--work", str(args.work)]
    cmds: dict[str, list[str]] = {}

    c = py + ["recon.frames"] + w + ["--fps", str(args.fps)]
    for item in args.input or []:
        c += ["--input", str(item)]
    if args.max_side:
        c += ["--max-side", str(args.max_side)]
    cmds["frames"] = c

    c = py + ["recon.masks"] + w + ["--device", args.device]
    cmds["masks"] = c

    c = py + ["recon.sfm"] + w
    if args.sfm_max_image_size:
        c += ["--max-image-size", str(args.sfm_max_image_size)]
    if args.no_masks:
        c += ["--no-masks"]
    cmds["sfm"] = c

    c = py + ["recon.dense"] + w
    if args.device == "cuda":
        c += ["--run-mvs"]
    cmds["dense"] = c

    c = py + ["recon.facades"] + w
    if args.facade_ref:
        c += ["--ref", args.facade_ref]
    for k in args.facade_check or []:
        c += ["--check", k]
    cmds["facades"] = c

    c = py + ["recon.metric"] + w
    for k in args.known or []:
        c += ["--known", k]
    for k in args.known_3d or []:
        c += ["--known-3d", k]
    if args.webxr:
        c += ["--webxr"]
    if args.osm:
        c += ["--osm"]
    if args.osm_cache:
        c += ["--osm-cache", str(args.osm_cache)]
    c += ["--crop", args.crop]
    cmds["metric"] = c

    c = py + ["recon.evaluate"] + w
    for k in args.check or []:
        c += ["--check", k]
    for k in args.check_3d or []:
        c += ["--check-3d", k]
    cmds["evaluate"] = c
    return cmds


def run_stage(name: str, cmd: list[str], log_dir: Path, cwd: Path) -> dict:
    log_path = log_dir / f"{name}.log"
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    elapsed = round(time.time() - t0, 2)
    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]
    return {"stage": name, "returncode": proc.returncode, "elapsed_s": elapsed,
            "log": str(log_path), "tail": tail}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m recon.run",
        description="Video(lar)dan metrik 3B bina: frames -> masks -> sfm -> dense -> metric -> evaluate.",
    )
    p.add_argument("--input", "-i", action="append", help="video dosyası veya görüntü klasörü (tekrarlanabilir)")
    p.add_argument("--work", "-w", required=True, type=Path, help="çalışma klasörü")
    p.add_argument("--from", dest="start", choices=STAGES, default="frames", help="bu aşamadan başla")
    p.add_argument("--to", dest="stop", choices=STAGES, default="evaluate", help="bu aşamada dur")
    p.add_argument("--skip", action="append", choices=STAGES, default=[], help="aşamayı atla")
    p.add_argument("--fps", type=float, default=2.0, help="örnekleme hızı (kare/sn)")
    p.add_argument("--max-side", type=int, default=None, help="kare uzun kenar sınırı (px)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--sfm-max-image-size", type=int, default=None)
    p.add_argument("--no-masks", action="store_true", help="SfM'de maske kullanma")
    p.add_argument("--known", action="append", help="ölçek: işaretli kenar (recon.metric --known)")
    p.add_argument("--known-3d", action="append", help="ölçek: 3B nokta çifti (recon.metric --known-3d)")
    p.add_argument("--webxr", action="store_true", help="ölçek: webxr.json (Umeyama)")
    p.add_argument("--osm", action="store_true", help="ölçek: OSM ayak izi")
    p.add_argument("--osm-cache", type=Path, default=None)
    p.add_argument("--crop", choices=("auto", "osm", "mask", "none"), default="auto")
    p.add_argument("--facade-ref", help="cephe ölçeği: uzun|kisa|yukseklik=<metre> (recon.facades --ref)")
    p.add_argument("--facade-check", action="append", help="cephe kontrolü: ad=<metre> (recon.facades --check)")
    p.add_argument("--check", action="append", help="bağımsız kontrol (recon.evaluate --check)")
    p.add_argument("--check-3d", action="append", help="bağımsız kontrol 3B (recon.evaluate --check-3d)")
    args = p.parse_args(argv)
    # metric/evaluate yalnız bir ölçek kaynağı verildiyse çalışır; yoksa uydurma ölçek
    # yerine bu aşamalar atlanır (cephe ölçeği facades aşamasında kurulur).
    if not (args.known or args.known_3d or args.webxr or args.osm):
        args.skip = list(args.skip) + ["metric", "evaluate"]
    if args.start == "frames" and "frames" not in args.skip and not args.input:
        p.error("frames aşaması için en az bir --input gerekli (ya da --from ile sonraki bir aşamadan başla)")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    log_dir = args.work / "logs"
    log_dir.mkdir(exist_ok=True)
    repo = Path(__file__).resolve().parent.parent

    cmds = build_commands(args)
    order = STAGES[STAGES.index(args.start): STAGES.index(args.stop) + 1]
    report_path = args.work / "run_report.json"
    report = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": list(argv or sys.argv[1:]), "stages": []}
    rc = 0
    for name in order:
        if name in args.skip:
            report["stages"].append({"stage": name, "skipped": True})
            continue
        print(f"[recon] {name} ...", flush=True)
        res = run_stage(name, cmds[name], log_dir, repo)
        report["stages"].append(res)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        status = "tamam" if res["returncode"] == 0 else f"HATA (kod {res['returncode']})"
        print(f"[recon] {name}: {status}, {res['elapsed_s']} sn  ({res['log']})", flush=True)
        if res["returncode"] != 0:
            for line in res["tail"]:
                print("    " + line, flush=True)
            rc = res["returncode"]
            break
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    report["ok"] = rc == 0
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
