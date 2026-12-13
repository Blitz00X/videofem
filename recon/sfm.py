"""A3 · Pozlar: pycolmap ile karelerden kamera pozları ve seyrek model.

Sözleşme: ``recon/PLAN.md`` §4 (klasör düzeni) ve §5 A3 paketi.

Girdi (çalışma klasöründe):
    frames/000001.jpg ...      seçilmiş kareler (adlar sıfır dolgulu, sıralı)
    frames.json                (varsa) A1 çıktısı; "kept" alanına uyulur
    masks/000001.jpg.png       (varsa) COLMAP maske kuralı: 0 = yok say, 255 = kullan

Çıktı:
    database.db                COLMAP özellik/eşleşme veritabanı (türetilmiş)
    sparse/0/{cameras,images,points3D}.bin   en büyük model
    sfm_report.json            registered/total/points/mean_reproj_px/models/elapsed_s

Not: model içindeki görüntü adları **dosya adıdır** (``000001.jpg``), ``frames/000001.jpg``
değil. COLMAP maskesi ``<masks>/<ad>.png`` kuralıyla aranır; bu yüzden ``image_path``
``frames/`` klasörüdür ve adlar dosya adıdır.

CLI:
    python -m recon.sfm --work <work>
    python -m recon.sfm --work <work> --camera-model OPENCV --no-masks
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

# Görüntü uzantıları (küçük harfe çevrilerek karşılaştırılır).
FRAME_SUFFIXES = (".jpg", ".jpeg", ".png")

#: PLAN §5 A3: "≤ 150 karede exhaustive"
EXHAUSTIVE_LIMIT = 150

#: Sıralı eşleştirmede pencere (COLMAP varsayılanı 10).
SEQUENTIAL_OVERLAP = 10

#: Seçilmiş exhaustive için örnekleme adımı (her N'inci kare).
LOOP_STRIDE = 15

#: Çok küçük modelleri çöpe atma eşiği (kare sayısı).
MIN_MODEL_SIZE = 8


# --------------------------------------------------------------------------- #
# Saf yardımcılar (ağ, model, COLMAP çağrısı yok; testler doğrudan çağırır)
# --------------------------------------------------------------------------- #


def list_frame_names(work: str | Path, frames_subdir: str = "frames") -> list[str]:
    """``frames/`` içindeki kare dosya adlarını sıralı döndürür.

    ``frames.json`` varsa ve içinde ``kept`` alanı bulunan kayıtlar varsa, yalnız
    ``kept`` doğru olan ve diskte bulunan kareler alınır; aksi hâlde klasör taranır.
    """
    work = Path(work)
    frames_dir = work / frames_subdir
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Kare klasörü yok: {frames_dir}")

    on_disk = sorted(
        p.name
        for p in frames_dir.iterdir()
        if p.is_file() and p.suffix.lower() in FRAME_SUFFIXES
    )

    frames_json = work / "frames.json"
    if frames_json.is_file():
        try:
            entries = json.loads(frames_json.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            entries = None
        if isinstance(entries, list) and entries:
            kept = [
                str(e["name"])
                for e in entries
                if isinstance(e, dict)
                and e.get("name")
                and (e.get("kept") is None or e.get("kept"))
            ]
            chosen = [n for n in kept if n in on_disk]
            if chosen:
                return chosen
    if not on_disk:
        raise FileNotFoundError(
            f"Kare bulunamadı ({frames_dir}). Önce recon.frames çalıştırılmalı."
        )
    return on_disk


def find_masks_dir(work: str | Path, masks_subdir: str = "masks") -> Path | None:
    """Maske klasörünü döndürür; yoksa veya boşsa ``None``."""
    masks = Path(work) / masks_subdir
    if not masks.is_dir():
        return None
    if not any(p.is_file() for p in masks.iterdir()):
        return None
    return masks


def count_masks(masks_dir: Path, names: Sequence[str]) -> tuple[int, list[str]]:
    """Kaç karenin maskesi var; eksik olanların (en çok 5) listesi."""
    missing = [n for n in names if not (masks_dir / f"{n}.png").is_file()]
    return len(names) - len(missing), missing[:5]


@dataclass(frozen=True)
class MatchPlan:
    """Eşleştirme planı: hangi yöntem, hangi ek çiftler."""

    mode: str  # "exhaustive" | "sequential"
    overlap: int
    loop_stride: int
    loop_pairs: tuple[tuple[int, int], ...]
    reason: str = field(default="")


def plan_matching(
    n_frames: int,
    exhaustive_max: int = EXHAUSTIVE_LIMIT,
    overlap: int = SEQUENTIAL_OVERLAP,
    loop_stride: int = LOOP_STRIDE,
    max_loop_pairs: int = 2000,
) -> MatchPlan:
    """Kare sayısına göre eşleştirme planı (PLAN §5 A3).

    Az kare (<= ``exhaustive_max``) için tam eşleştirme. Çok kare için sıralı
    eşleştirme (video sırası) + her ``loop_stride``'ıncı kare arasında seçilmiş
    exhaustive çiftler (döngü kapatma yerine geçer; sözlük ağacı gerekmez).
    Çift sayısı ``max_loop_pairs`` sınırını aşarsa adım büyütülür.
    """
    if n_frames <= 0:
        raise ValueError("Kare sayısı pozitif olmalı")
    if n_frames <= exhaustive_max:
        return MatchPlan(
            mode="exhaustive",
            overlap=0,
            loop_stride=0,
            loop_pairs=(),
            reason=f"{n_frames} kare <= {exhaustive_max}: tam eşleştirme",
        )

    stride = max(1, loop_stride)
    while True:
        anchors = list(range(0, n_frames, stride))
        pairs = tuple(
            (a, b)
            for i, a in enumerate(anchors)
            for b in anchors[i + 1 :]
            if b - a > overlap
        )
        if len(pairs) <= max_loop_pairs or len(anchors) <= 2:
            break
        stride += 1

    return MatchPlan(
        mode="sequential",
        overlap=max(1, overlap),
        loop_stride=stride,
        loop_pairs=pairs,
        reason=(
            f"{n_frames} kare > {exhaustive_max}: sıralı (overlap {overlap}) + "
            f"her {stride}. karede seçilmiş exhaustive ({len(pairs)} çift)"
        ),
    )


def pairs_to_names(pairs: Iterable[tuple[int, int]], names: Sequence[str]) -> list[tuple[str, str]]:
    """İndeks çiftlerini kare adlarına çevirir."""
    return [(names[i], names[j]) for i, j in pairs]


def write_match_list(path: str | Path, pairs: Sequence[tuple[str, str]]) -> Path:
    """COLMAP ``match_list`` dosyası: her satırda iki görüntü adı."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{a} {b}" for a, b in pairs]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def choose_best_model(stats: dict[int, dict[str, int]]) -> int | None:
    """Modeller arasından en büyüğünü seçer: önce kayıtlı kare, sonra nokta sayısı.

    Beraberlikte en küçük model id'si kazanır (deterministik).
    """
    if not stats:
        return None
    return max(
        sorted(stats),
        key=lambda k: (stats[k].get("num_images", 0), stats[k].get("num_points3D", 0), -k),
    )


def _num_observations(rec: Any) -> int | None:
    """Gözlem (2B ölçüm) sayısı; COLMAP sürümüne göre adı değişebilir."""
    for name in ("compute_num_observations", "num_observations"):
        fn = getattr(rec, name, None)
        if callable(fn):
            try:
                return int(fn())
            except Exception:
                continue
    return None


def _mean_reproj_px(rec: Any) -> float | None:
    """Ortalama yeniden izdüşüm hatası (px); hesaplanamazsa ``None``."""
    try:
        obs = _num_observations(rec)
        if rec.num_points3D() == 0 or obs == 0:
            return None
        return float(rec.compute_mean_reprojection_error())
    except Exception:  # COLMAP sürümleri arasında imza farkı olabilir
        return None


def summarize_reconstruction(rec: Any, total: int) -> dict[str, Any]:
    """Bir ``pycolmap.Reconstruction`` için rapor alanları (saf: COLMAP çağırmaz)."""
    return {
        "registered": int(rec.num_reg_images()),
        "total": int(total),
        "points": int(rec.num_points3D()),
        "mean_reproj_px": _mean_reproj_px(rec),
        "mean_track_length": float(rec.compute_mean_track_length())
        if rec.num_points3D()
        else None,
        "observations": _num_observations(rec),
    }


def registered_ratio(registered: int, total: int) -> float:
    """Kayıtlı kare oranı (0..1); toplam sıfırsa 0."""
    return 0.0 if total <= 0 else registered / total


# --------------------------------------------------------------------------- #
# COLMAP (pycolmap) aşamaları
# --------------------------------------------------------------------------- #


def _pycolmap():
    import pycolmap  # yerel import: modül yalnız SfM çalışırken COLMAP'e ihtiyaç duyar

    return pycolmap


def create_database(db_path: str | Path) -> Path:
    """Boş COLMAP veritabanı oluşturur (varsa siler, türetilmiş dosyadır)."""
    pycolmap = _pycolmap()
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    pycolmap.Database.open(db_path).close()
    return db_path


def import_images(
    db_path: str | Path,
    frames_dir: str | Path,
    names: Sequence[str],
    camera_model: str = "SIMPLE_RADIAL",
) -> None:
    """Kareleri veritabanına yazar.

    ``CameraMode.AUTO``: aynı boyut (ve EXIF odak) taşıyan kareler bir kamerayı
    paylaşır. Video kareleri tek kamerada toplanır; farklı çözünürlükteki
    fotoğraflar kendi kameralarını alır. ``SINGLE`` fotoğrafları videonun
    iç parametrelerine zorlayıp kaydı bozuyordu (Balçova trafo: 21 fotoğrafın
    hiçbiri kaydolmadı, 2026-12-12).
    """
    pycolmap = _pycolmap()
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = camera_model
    pycolmap.import_images(
        str(db_path),
        str(frames_dir),
        pycolmap.CameraMode.AUTO,
        list(names),
        reader,
    )


def extract_features(
    db_path: str | Path,
    frames_dir: str | Path,
    names: Sequence[str],
    masks_dir: str | Path | None = None,
    max_image_size: int = -1,
    max_num_features: int = 8192,
    num_threads: int = -1,
    use_gpu: bool = False,
) -> None:
    """SIFT özellik çıkarma; ``masks_dir`` verilirse maske kullanılır."""
    pycolmap = _pycolmap()
    reader = pycolmap.ImageReaderOptions()
    if masks_dir is not None:
        # COLMAP maskesi: <mask_path>/<image_name>.png
        reader.mask_path = str(masks_dir)
    sift = pycolmap.SiftExtractionOptions()
    sift.max_num_features = int(max_num_features)
    opts = pycolmap.FeatureExtractionOptions()
    opts.max_image_size = int(max_image_size)
    opts.num_threads = int(num_threads)
    opts.use_gpu = bool(use_gpu)
    opts.sift = sift
    pycolmap.extract_features(
        str(db_path),
        str(frames_dir),
        list(names),
        pycolmap.CameraMode.AUTO,
        reader,
        opts,
    )


def match_features(
    db_path: str | Path,
    plan: MatchPlan,
    names: Sequence[str],
    match_list_path: str | Path | None = None,
    num_threads: int = -1,
    seed: int = 0,
) -> dict[str, int]:
    """Plandaki eşleştirmeyi uygular; eşleşme sayaçlarını döndürür.

    ``seed`` iki görünüm geometrisi RANSAC'ına verilir; böylece aynı girdi aynı
    eşleşmeyi üretir (COLMAP varsayılanı rastgele tohumdur).
    """
    pycolmap = _pycolmap()
    # pycolmap >= 4: eşleştirici ayarları FeatureMatchingOptions içinde (sift: SiftMatchingOptions)
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = int(num_threads)
    verify = pycolmap.TwoViewGeometryOptions()
    verify.ransac.random_seed = int(seed)
    device = pycolmap.Device.auto

    if plan.mode == "exhaustive":
        pairing = pycolmap.ExhaustivePairingOptions()
        pycolmap.match_exhaustive(
            str(db_path), matching, pairing, verify, device
        )
        loop_pairs = 0
    elif plan.mode == "sequential":
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = int(plan.overlap)
        pairing.quadratic_overlap = True
        pairing.loop_detection = False
        pairing.num_threads = int(num_threads)
        pycolmap.match_sequential(str(db_path), matching, pairing, verify, device)

        loop_pairs = 0
        if plan.loop_pairs:
            pairs = pairs_to_names(plan.loop_pairs, names)
            path = write_match_list(
                match_list_path or Path(db_path).with_name("match_list.txt"), pairs
            )
            imported = pycolmap.ImportedPairingOptions()
            imported.match_list_path = str(path)
            pycolmap.match_image_pairs(
                str(db_path), matching, imported, verify, device
            )
            loop_pairs = len(pairs)
    else:  # pragma: no cover - plan_matching yalnız iki mod üretir
        raise ValueError(f"Bilinmeyen eşleştirme modu: {plan.mode}")

    stats = database_stats(db_path)
    stats["loop_pairs"] = loop_pairs
    return stats


def database_stats(db_path: str | Path) -> dict[str, int]:
    """Veritabanı sayaçları: görüntü, anahtar nokta, eşleşmiş/doğrulanmış çift, inlier."""
    pycolmap = _pycolmap()
    with pycolmap.Database.open(str(db_path)) as db:
        return {
            "images": int(db.num_images()),
            "keypoints": int(db.num_keypoints()),
            "matched_pairs": int(db.num_matched_image_pairs()),
            "verified_pairs": int(db.num_verified_image_pairs()),
            "inlier_matches": int(db.num_inlier_matches()),
        }


def run_mapping(
    db_path: str | Path,
    frames_dir: str | Path,
    output_dir: str | Path,
    min_model_size: int = MIN_MODEL_SIZE,
    multiple_models: bool = True,
    num_threads: int = -1,
    seed: int = 0,
) -> dict[int, Any]:
    """Artımlı eşleme (incremental mapping); model sözlüğü döndürür."""
    pycolmap = _pycolmap()
    opts = pycolmap.IncrementalPipelineOptions()
    opts.multiple_models = bool(multiple_models)
    opts.min_model_size = int(min_model_size)
    opts.num_threads = int(num_threads)
    opts.random_seed = int(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return dict(
        pycolmap.incremental_mapping(
            str(db_path), str(frames_dir), str(output_dir), opts
        )
    )


def write_model(rec: Any, out_dir: str | Path) -> Path:
    """Modeli COLMAP ikili biçiminde ``sparse/0`` benzeri klasöre yazar."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)  # türetilmiş çıktı; önceki denemenin artığı
    out_dir.mkdir(parents=True, exist_ok=True)
    rec.create_image_dirs(str(out_dir))
    rec.write(str(out_dir))
    return out_dir


# --------------------------------------------------------------------------- #
# Ana akış
# --------------------------------------------------------------------------- #


def run_sfm(
    work: str | Path,
    camera_model: str = "SIMPLE_RADIAL",
    use_masks: bool = True,
    max_image_size: int = -1,
    max_num_features: int = 8192,
    exhaustive_max: int = EXHAUSTIVE_LIMIT,
    overlap: int = SEQUENTIAL_OVERLAP,
    loop_stride: int = LOOP_STRIDE,
    min_model_size: int = MIN_MODEL_SIZE,
    frames_subdir: str = "frames",
    masks_subdir: str = "masks",
    num_threads: int = -1,
    seed: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Tam SfM akışını çalıştırır, ``sfm_report.json`` yazar, raporu döndürür.

    ``seed`` RANSAC ve artımlı eşlemeye verilir: aynı girdi + aynı tohum aynı
    sonucu vermeli. COLMAP varsayılanı rastgele olduğu için bu şart.
    """
    pycolmap = _pycolmap()
    pycolmap.set_random_seed(int(seed))
    work = Path(work)
    started = time.time()
    stages: dict[str, float] = {}

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    names = list_frame_names(work, frames_subdir)
    frames_dir = work / frames_subdir
    masks_dir = find_masks_dir(work, masks_subdir) if use_masks else None
    mask_hits, mask_missing = (
        count_masks(masks_dir, names) if masks_dir is not None else (0, [])
    )
    if masks_dir is not None and mask_hits < len(names):
        log(
            f"[sfm] maske: {mask_hits}/{len(names)} karede var, "
            f"{len(names) - mask_hits} kare maskesiz işlenecek"
            + (f" (örn. {mask_missing[0]}.png yok)" if mask_missing else "")
        )

    plan = plan_matching(len(names), exhaustive_max=exhaustive_max, overlap=overlap, loop_stride=loop_stride)
    log(f"[sfm] {len(names)} kare, eşleştirme: {plan.reason}")

    db_path = work / "database.db"
    create_database(db_path)

    t0 = time.time()
    import_images(db_path, frames_dir, names, camera_model=camera_model)
    stages["import_s"] = round(time.time() - t0, 2)

    t0 = time.time()
    extract_features(
        db_path,
        frames_dir,
        names,
        masks_dir=masks_dir,
        max_image_size=max_image_size,
        max_num_features=max_num_features,
        num_threads=num_threads,
    )
    stages["features_s"] = round(time.time() - t0, 2)
    log(f"[sfm] özellikler {stages['features_s']} s")

    t0 = time.time()
    match_stats = match_features(
        db_path,
        plan,
        names,
        match_list_path=work / "sfm" / "match_list.txt",
        num_threads=num_threads,
        seed=seed,
    )
    stages["matching_s"] = round(time.time() - t0, 2)
    log(
        f"[sfm] eşleştirme {stages['matching_s']} s · "
        f"{match_stats.get('verified_pairs', 0)} doğrulanmış çift, "
        f"{match_stats.get('inlier_matches', 0)} inlier"
    )

    t0 = time.time()
    models = run_mapping(
        db_path,
        frames_dir,
        work / "sparse" / "_models",
        min_model_size=min_model_size,
        num_threads=num_threads,
        seed=seed,
    )
    stages["mapping_s"] = round(time.time() - t0, 2)
    model_stats = {
        int(k): {
            "num_images": int(v.num_reg_images()),
            "num_points3D": int(v.num_points3D()),
        }
        for k, v in models.items()
    }
    log(
        "[sfm] eşleme "
        f"{stages['mapping_s']} s · modeller: "
        + (", ".join(f"#{k}={v['num_images']} kare" for k, v in sorted(model_stats.items())) or "yok")
    )

    best = choose_best_model(model_stats)
    report: dict[str, Any] = {
        "ok": best is not None,
        "registered": 0,
        "total": len(names),
        "points": 0,
        "mean_reproj_px": None,
        "models": {str(k): v["num_images"] for k, v in sorted(model_stats.items())},
        "elapsed_s": 0.0,
        "camera_model": camera_model,
        "seed": int(seed),
        "image_names": "basename",
        "matching": {
            "mode": plan.mode,
            "overlap": plan.overlap,
            "loop_stride": plan.loop_stride,
            "loop_pairs": match_stats.get("loop_pairs", 0),
            "reason": plan.reason,
        },
        "masks": {
            "dir": str(masks_dir) if masks_dir is not None else None,
            "used": masks_dir is not None,
            "frames_with_mask": mask_hits,
            "frames_without_mask": len(names) - mask_hits,
        },
        "database": {
            "path": str(db_path),
            **{k: int(v) for k, v in match_stats.items() if k != "loop_pairs"},
            "loop_pairs": int(match_stats.get("loop_pairs", 0)),
        },
        "stages_s": stages,
        "sparse_dir": str(work / "sparse" / "0"),
        "notes": [],
    }

    if best is None:
        report["error"] = (
            "Hiç model oluşmadı: kayıtlı kare yok. Olası nedenler: yetersiz örtüşme, "
            "çok bulanık/tekrarlı kareler, maske fazla agresif."
        )
        report["elapsed_s"] = round(time.time() - started, 2)
        _write_report(work, report)
        log(f"[sfm] HATA: {report['error']}")
        return report

    rec = models[best]
    summary = summarize_reconstruction(rec, len(names))
    report.update(
        {
            "registered": summary["registered"],
            "points": summary["points"],
            "mean_reproj_px": summary["mean_reproj_px"],
            "mean_track_length": summary["mean_track_length"],
            "observations": summary["observations"],
            "registered_ratio": round(registered_ratio(summary["registered"], len(names)), 4),
            "model_id": best,
            "model": {
                "id": best,
                "num_images": summary["registered"],
                "num_points3D": summary["points"],
            },
        }
    )
    write_model(rec, work / "sparse" / "0")

    if len(model_stats) > 1:
        dropped = {k: v["num_images"] for k, v in model_stats.items() if k != best}
        report["notes"].append(
            f"Birden çok model bulundu; en büyüğü (#{best}) sparse/0'a yazıldı, "
            f"diğerleri yalnız sparse/_models altında: {dropped}"
        )
    if report["registered"] < len(names):
        report["notes"].append(
            f"{len(names) - report['registered']} kare modele girmedi "
            "(kayıtsız kareler metric aşamasında kullanılamaz)"
        )
    if mask_hits < len(names) and masks_dir is not None:
        report["notes"].append(
            f"{len(names) - mask_hits} kare maskesiz işlendi (maske kapsamı eksik)"
        )

    report["elapsed_s"] = round(time.time() - started, 2)
    _write_report(work, report)
    log(
        f"[sfm] bitti: {report['registered']}/{report['total']} kare kayıtlı, "
        f"{report['points']} nokta, ortalama izdüşüm hatası "
        f"{report['mean_reproj_px'] if report['mean_reproj_px'] is not None else 'ölçülmedi'} px, "
        f"{report['elapsed_s']} s"
    )
    return report


def _write_report(work: Path, report: dict[str, Any]) -> Path:
    path = Path(work) / "sfm_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m recon.sfm",
        description="Karelerden COLMAP/pycolmap ile kamera pozları (A3).",
    )
    p.add_argument("--work", required=True, help="Çalışma klasörü (PLAN §4)")
    p.add_argument(
        "--camera-model",
        default="SIMPLE_RADIAL",
        choices=["SIMPLE_RADIAL", "OPENCV"],
        help="Tek kamera modeli (varsayılan SIMPLE_RADIAL)",
    )
    p.add_argument("--no-masks", action="store_true", help="masks/ klasörünü kullanma")
    p.add_argument(
        "--max-image-size",
        type=int,
        default=-1,
        help="SIFT için en büyük kenar (px); -1 = orijinal (varsayılan)",
    )
    p.add_argument("--max-num-features", type=int, default=8192)
    p.add_argument(
        "--exhaustive-max",
        type=int,
        default=EXHAUSTIVE_LIMIT,
        help="Bu kare sayısına kadar tam eşleştirme (varsayılan 150)",
    )
    p.add_argument("--overlap", type=int, default=SEQUENTIAL_OVERLAP, help="Sıralı eşleştirme penceresi")
    p.add_argument("--loop-stride", type=int, default=LOOP_STRIDE, help="Seçilmiş exhaustive adımı")
    p.add_argument("--min-model-size", type=int, default=MIN_MODEL_SIZE)
    p.add_argument("--num-threads", type=int, default=-1)
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RANSAC ve artımlı eşleme tohumu (varsayılan 0: tekrarlanabilir)",
    )
    p.add_argument("--quiet", action="store_true", help="ilerleme satırlarını yazma")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pycolmap = _pycolmap()
    if args.quiet:
        pycolmap.logging.minloglevel = pycolmap.logging.WARNING
    try:
        report = run_sfm(
            args.work,
            camera_model=args.camera_model,
            use_masks=not args.no_masks,
            max_image_size=args.max_image_size,
            max_num_features=args.max_num_features,
            exhaustive_max=args.exhaustive_max,
            overlap=args.overlap,
            loop_stride=args.loop_stride,
            min_model_size=args.min_model_size,
            num_threads=args.num_threads,
            seed=args.seed,
            verbose=not args.quiet,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[sfm] HATA: {exc}", file=sys.stderr)
        return 4
    return 0 if report.get("ok") else 3


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
