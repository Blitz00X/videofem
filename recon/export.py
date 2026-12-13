"""recon.export: iş klasöründen siteye verilecek çıktılar (recon/PLAN2.md §C2).

    python -m recon.export --work <work> [--max-points 60000] [--no-previews]

Girdi (Faz 1 + C1 sözleşmesi):

    sparse/0/                 COLMAP seyrek modeli (model birimi)
    building_masks/           bina maskeleri (varsa; yoksa bütün noktalar)
    estimate.json             ölçek + boyutlar (yoksa ölçek raporlanmaz)
    sfm_report.json           kayıt / izdüşüm istatistiği
    metric/building_facades.ply  (varsa) yedek konum kaynağı

Çıktı:

    out/building.ply          ikili PLY, metre, +Z yukarı, zemin z=0, renkli, ≤60 000 nokta
    out/preview_top.png       üstten görünüm: ölçü çizgileri + ± etiketleri
    out/preview_3d.png        3B görünüm
    out/result.json           estimate.json + files + registered/total/reproj_px

Nokta dönüşümü ``recon.facades.write_metric`` ile **aynı** adımlardır (bina maskesi oyu
→ dönüşüm: yerçekimi ``metric.estimate_gravity`` → ``rotation_up_to_z`` → zemin z=0 →
aykırı atma → ölçek). Konumlar bu yüzden ``metric/building_facades.ply`` ile birebir
aynıdır (trafo verisinde 7 656 noktada doğrulandı, bkz. C2.md); o dosya yalnız seyrek
model okunamadığında yedek kaynak olarak kullanılır. Fark: renk, seyrek modelden
(``SparseModel.colors``) geldiği için PLY renkli çıkar; ``metric/building_facades.ply``
renk taşımıyor.

Ölçek ``estimate.json``'dan gelir. Ölçek yoksa (``scale.m_per_unit`` null) PLY **model
biriminde** yazılır ve ``result.json`` bunu ``export.units: "model"`` + uyarı ile
söyler; uydurma ölçek üretilmez.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from recon import metric as M

__all__ = [
    "ExportError",
    "MAX_POINTS",
    "DIM_NAMES",
    "DIM_TITLES",
    "read_ply",
    "write_ply_binary",
    "read_json",
    "write_json_atomic",
    "align_and_ground",
    "outlier_filter",
    "select_subset",
    "tr_number",
    "fmt_pct",
    "dimension_label",
    "error_label",
    "dimension_lines",
    "build_result",
    "export_work",
    "main",
]

#: Site tarayıcıda 60 000 noktayı rahat taşıyor (PLY ~1,1 MB, ikili).
MAX_POINTS = 60_000
DIM_NAMES = ("uzun", "kisa", "yukseklik")
DIM_TITLES = {"uzun": "Uzun kenar", "kisa": "Kısa kenar", "yukseklik": "Yükseklik"}


class ExportError(RuntimeError):
    """Dışa aktarım yapılamadı (kullanıcıya gösterilebilir kısa mesaj)."""


# --------------------------------------------------------------------------- #
# JSON / dosya yardımcıları
# --------------------------------------------------------------------------- #


def read_json(path: Path) -> Any:
    """JSON oku; yoksa veya bozuksa ``None`` (export akışı durmaz)."""
    try:
        return json.loads(Path(path).read_text("utf-8"))
    except (OSError, ValueError):
        return None


def write_json_atomic(path: Path, payload: Any) -> None:
    """Yarım dosya bırakmadan JSON yaz (API eşzamanlı okuyor)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    tmp.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=1, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _jsonable(value: Any) -> Any:
    """numpy skalerlerini/ dizilerini JSON'a çevirir (uydurma değer yok, yalnız tür)."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# PLY okuma/yazma
# --------------------------------------------------------------------------- #

_PLY_DTYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


_TR_ASCII = str.maketrans({"ı": "i", "İ": "I", "ş": "s", "Ş": "S", "ğ": "g", "Ğ": "G",
                           "ç": "c", "Ç": "C", "ö": "o", "Ö": "O", "ü": "u", "Ü": "U"})


def ply_comment(text: str) -> str:
    """PLY başlığı ASCII olmalı: Türkçe harfler sadeleştirilir."""
    plain = str(text).translate(_TR_ASCII)
    return plain.encode("ascii", "replace").decode("ascii")


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """PLY nokta bulutunu okur (ascii + binary; ilk element ``vertex`` olmalı).

    Yalnız skaler özellikler desteklenir (yüz/liste özelliği olan mesh dosyaları
    okunmaz — export onlara ihtiyaç duymuyor). Renk varsa ``(N,3) uint8`` döner.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ExportError(f"{path}: okunamadı ({exc})") from exc
    marker = b"end_header"
    index = raw.find(marker)
    if index < 0:
        raise ExportError(f"{path}: PLY başlığı yok (end_header)")
    header = raw[:index].decode("ascii", "replace")
    body = raw[index + len(marker) :]
    while body[:1] in (b"\r", b"\n"):
        body = body[1:]

    fmt: str | None = None
    elements: list[dict[str, Any]] = []
    for line in header.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1]
        elif parts[0] == "element" and len(parts) >= 3:
            elements.append({"name": parts[1], "count": int(parts[2]), "props": [], "list": False})
        elif parts[0] == "property" and len(parts) >= 3:
            if not elements:
                raise ExportError(f"{path}: element olmadan property")
            if parts[1] == "list":
                elements[-1]["list"] = True
            else:
                elements[-1]["props"].append((parts[2], parts[1]))
    if not elements or elements[0]["name"] != "vertex":
        raise ExportError(f"{path}: ilk element vertex değil")
    vertex = elements[0]
    if vertex["list"]:
        raise ExportError(f"{path}: vertex içinde liste özelliği okunmuyor")
    names = [name for name, _ in vertex["props"]]
    for needed in ("x", "y", "z"):
        if needed not in names:
            raise ExportError(f"{path}: vertex içinde {needed} yok")

    if fmt == "ascii":
        lines = [line for line in body.decode("ascii", "replace").splitlines() if line.strip()]
        if len(lines) < vertex["count"]:
            raise ExportError(f"{path}: eksik gövde ({len(lines)}/{vertex['count']} satır)")
        rows = [line.split()[: len(names)] for line in lines[: vertex["count"]]]
        try:
            table = np.array(rows, dtype=np.float64)
        except ValueError as exc:
            raise ExportError(f"{path}: gövde çözümlenemedi ({exc})") from exc
        columns = {name: table[:, i] for i, name in enumerate(names)}
    elif fmt in ("binary_little_endian", "binary_big_endian"):
        missing = [typ for _, typ in vertex["props"] if typ not in _PLY_DTYPES]
        if missing:
            raise ExportError(f"{path}: bilinmeyen PLY türü {missing[0]}")
        dtype = np.dtype([(name, _PLY_DTYPES[typ]) for name, typ in vertex["props"]])
        dtype = dtype.newbyteorder("<" if fmt.endswith("little_endian") else ">")
        needed_bytes = dtype.itemsize * vertex["count"]
        if len(body) < needed_bytes:
            raise ExportError(f"{path}: gövde kısa ({len(body)}/{needed_bytes} bayt)")
        table = np.frombuffer(body[:needed_bytes], dtype=dtype, count=vertex["count"])
        columns = {name: table[name] for name in names}
    else:
        raise ExportError(f"{path}: PLY biçimi desteklenmiyor ({fmt})")

    points = np.column_stack([columns["x"], columns["y"], columns["z"]]).astype(np.float64)
    colors = None
    for keys in (("red", "green", "blue"), ("r", "g", "b"),
                 ("diffuse_red", "diffuse_green", "diffuse_blue")):
        if all(key in columns for key in keys):
            colors = np.column_stack([columns[key] for key in keys]).astype(np.uint8)
            break
    return points, colors


def write_ply_binary(
    path: Path,
    points: np.ndarray,
    colors: np.ndarray | None = None,
    *,
    comment: str = "",
) -> int:
    """İkili (little endian) PLY yazar; yazılan nokta sayısını döndürür."""
    path = Path(path)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    finite = np.isfinite(pts).all(axis=1)
    if not finite.all():
        pts = pts[finite]
    palette = None
    if colors is not None:
        candidate = np.asarray(colors).reshape(-1, 3)
        if candidate.shape[0] != pts.shape[0]:
            candidate = candidate[finite] if candidate.shape[0] == finite.shape[0] else None
        if candidate is not None:
            palette = np.clip(candidate, 0, 255).astype(np.uint8)

    fields: list[tuple[str, str]] = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    header = ["ply", "format binary_little_endian 1.0"]
    if comment:
        header.append("comment " + ply_comment(comment.replace("\n", " ")))
    header += [
        f"element vertex {pts.shape[0]}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if palette is not None:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    header.append("end_header")

    table = np.empty(pts.shape[0], dtype=np.dtype(fields))
    table["x"], table["y"], table["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    if palette is not None:
        table["red"], table["green"], table["blue"] = (
            palette[:, 0],
            palette[:, 1],
            palette[:, 2],
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(table.tobytes())
    return int(pts.shape[0])


# --------------------------------------------------------------------------- #
# Geometri yardımcıları (recon.facades.write_metric ile aynı adımlar)
# --------------------------------------------------------------------------- #


def align_and_ground(
    points: np.ndarray,
    up: Sequence[float],
    plane_point: Sequence[float] | None,
) -> tuple[np.ndarray, float]:
    """Noktaları ``up`` +Z'ye gelecek şekilde döndürür ve zemini z=0'a indirir.

    Zemin düzlemi yoksa zemin seviyesi z dağılımının P2'sidir (facades.py ile aynı).
    """
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    rotation = M.rotation_up_to_z(up)
    aligned = (rotation @ cloud.T).T
    if plane_point is not None:
        ground = float((rotation @ np.asarray(plane_point, dtype=np.float64).reshape(3))[2])
    elif aligned.shape[0]:
        ground = float(np.percentile(aligned[:, 2], 2))
    else:
        ground = 0.0
    aligned[:, 2] -= ground
    return aligned, ground


def outlier_filter(points: np.ndarray, quantile: float = 97.0, factor: float = 1.2) -> np.ndarray:
    """Yatayda medyandan uzak noktaları atar (``facades.analyse`` ile aynı kural)."""
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if cloud.shape[0] < 4:
        return np.ones(cloud.shape[0], dtype=bool)
    median = np.median(cloud, axis=0)
    distance = np.linalg.norm(cloud[:, :2] - median[:2], axis=1)
    limit = float(np.percentile(distance, quantile)) * factor
    return distance < limit


def select_subset(
    points: np.ndarray,
    colors: np.ndarray | None,
    max_points: int = MAX_POINTS,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Siteye gidecek noktaları sınırlar; seçim tekrarlanabilir (tohum sabit)."""
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    palette = None
    if colors is not None:
        candidate = np.asarray(colors).reshape(-1, 3)
        if candidate.shape[0] == cloud.shape[0]:
            palette = candidate
    count = cloud.shape[0]
    if max_points <= 0 or count <= max_points:
        return cloud, palette, np.arange(count)
    indices = np.sort(np.random.default_rng(seed).choice(count, size=int(max_points), replace=False))
    return cloud[indices], (None if palette is None else palette[indices]), indices


def _load_model(work: Path) -> Any:
    """Seyrek COLMAP modelini okur (testlerde monkeypatch edilir)."""
    model_dir = Path(work) / "sparse" / "0"
    if not any((model_dir / name).exists() for name in ("cameras.bin", "cameras.txt")):
        raise ExportError(f"{model_dir}: COLMAP seyrek modeli yok")
    return M.load_sparse_model(model_dir)


def _building_cloud(work: Path, model: Any) -> dict[str, Any]:
    """Bina noktaları: maske oyu → yukarı yönü → zemin z=0 → aykırı atma."""
    work = Path(work)
    points = np.asarray(model.points, dtype=np.float64).reshape(-1, 3)
    colors = getattr(model, "colors", None)
    colors = None if colors is None else np.asarray(colors).reshape(-1, 3)
    mask_info: dict[str, Any] | None = None
    masks_dir = work / "building_masks"
    if masks_dir.is_dir():
        try:
            selected, mask_info = M.building_mask_votes(model, masks_dir, vote_threshold=0.5)
        except Exception as exc:  # maske okunamazsa bütün noktalar kalır
            mask_info = {"error": str(exc)}
            selected = None
        if selected is not None and int(selected.sum()) >= 50:
            points = points[selected]
            colors = None if colors is None else colors[selected]

    gravity = M.estimate_gravity(
        np.asarray(model.points, dtype=np.float64),
        getattr(model, "centers", None),
        camera_ups=getattr(model, "camera_ups", None),
        seed=42,
    )
    aligned, ground = align_and_ground(points, gravity["up"], gravity.get("plane_point"))
    keep = outlier_filter(aligned)
    aligned = aligned[keep]
    if colors is not None and colors.shape[0] == keep.shape[0]:
        colors = colors[keep]
    elif colors is not None:
        colors = None
    return {
        "points": aligned,
        "colors": colors,
        "ground_level": ground,
        "gravity": {
            "source": gravity.get("source"),
            "up": [float(v) for v in np.asarray(gravity["up"], dtype=np.float64)],
            "plane_point": None if gravity.get("plane_point") is None
            else [float(v) for v in np.asarray(gravity["plane_point"], dtype=np.float64)],
        },
        "mask": mask_info,
    }


# --------------------------------------------------------------------------- #
# Etiket biçimlendirme (Türkçe ondalık virgül)
# --------------------------------------------------------------------------- #


def tr_number(value: Any, digits: int = 2) -> str:
    """``3.56`` → ``"3,56"``; sayı değilse boş dizge."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(number):
        return ""
    return f"{number:.{digits}f}".replace(".", ",")


def fmt_pct(value: Any, digits: int = 0) -> str:
    """``35.0`` → ``"%35"``; yoksa boş dizge."""
    text = tr_number(value, digits)
    return f"%{text}" if text else ""


def _dim(dims: Mapping[str, Any] | None, name: str) -> dict[str, Any]:
    if not isinstance(dims, Mapping):
        return {}
    item = dims.get(name)
    return item if isinstance(item, Mapping) else {}


def dimension_label(name: str, dim: Mapping[str, Any] | None) -> str:
    """``{"m": 3.56, "x95_pct": 35, "lower_bound": true}`` → ``"Uzun kenar 3,56 m ± %35 (en az)"``."""
    title = DIM_TITLES.get(name, name)
    item = dim or {}
    metres = item.get("m")
    value = tr_number(metres)
    if not value:
        return f"{title}: ölçülmedi"
    pct = fmt_pct(item.get("x95_pct"))
    if pct:
        label = f"{title} {value} m ± {pct}"
    else:
        label = f"{title} {value} m (hata tahmini yok)"
    if item.get("lower_bound"):
        label += " (en az)"
    return label


def error_label(result: Mapping[str, Any] | None) -> str:
    """Genel hata satırı: ``"Tahmini hata ±%35 (95%)"``."""
    item = result or {}
    pct = fmt_pct(item.get("error_x95_pct"))
    if not pct:
        return "Tahmini hata: ölçülmedi"
    return f"Tahmini hata ±{pct} (95%)"


def dimension_lines(
    dims: Mapping[str, Any] | None,
    extent: Sequence[float],
) -> list[dict[str, Any]]:
    """Üstten önizlemede çizilecek ölçü çizgileri (saf hesap, matplotlib yok).

    ``extent`` = ``(x_min, x_max, y_min, y_max)``. Uzun kenar bulutun altına, kısa
    kenar soluna çizilir; çizgi **ölçülen** uzunluktadır, bulutun uzanımı farklı
    olabilir (kısmi görüş). Ölçüsü olmayan eksen atlanır.
    """
    x_min, x_max, y_min, y_max = (float(v) for v in extent)
    span = max(x_max - x_min, y_max - y_min, 1e-6)
    margin = 0.10 * span
    lines: list[dict[str, Any]] = []
    for name, axis in (("uzun", "x"), ("kisa", "y")):
        item = _dim(dims, name)
        try:
            length = float(item.get("m"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(length) or length <= 0:
            continue
        if axis == "x":
            y = y_min - margin
            lines.append(
                {
                    "name": name,
                    "axis": axis,
                    "p0": [x_min, y],
                    "p1": [x_min + length, y],
                    "label": dimension_label(name, item),
                    "rotation": 0,
                    "extent": [x_min, x_max],
                }
            )
        else:
            x = x_min - margin
            lines.append(
                {
                    "name": name,
                    "axis": axis,
                    "p0": [x, y_min],
                    "p1": [x, y_min + length],
                    "label": dimension_label(name, item),
                    "rotation": 90,
                    "extent": [y_min, y_max],
                }
            )
    return lines


# --------------------------------------------------------------------------- #
# result.json
# --------------------------------------------------------------------------- #


def build_result(
    estimate: Mapping[str, Any] | None,
    sfm_report: Mapping[str, Any] | None,
    files: Mapping[str, str],
    *,
    export_info: Mapping[str, Any] | None = None,
    warnings: Iterable[str] | None = None,
) -> dict[str, Any]:
    """``estimate.json`` + ``sfm_report.json`` + dosya listesi → ``result.json`` gövdesi."""
    estimate = estimate if isinstance(estimate, Mapping) else {}
    sfm = sfm_report if isinstance(sfm_report, Mapping) else {}

    def _number(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            return None
        number = float(value)
        return number if math.isfinite(number) else None

    registered = _number(sfm.get("registered"))
    total = _number(sfm.get("total"))
    reproj = _number(sfm.get("mean_reproj_px"))
    result: dict[str, Any] = {
        "ok": bool(estimate.get("ok", True)),
        "registered": int(registered) if registered is not None else estimate.get("registered"),
        "total": int(total) if total is not None else estimate.get("total"),
        "reproj_px": round(reproj, 3) if reproj is not None else estimate.get("reproj_px"),
        "scale": estimate.get("scale"),
        "dims": estimate.get("dims") or {},
        "error_x95_pct": estimate.get("error_x95_pct"),
        "calibrated": bool(estimate.get("calibrated", False)),
    }
    merged: list[str] = []
    for item in list(estimate.get("warnings") or []) + list(warnings or []):
        if isinstance(item, str) and item and item not in merged:
            merged.append(item)
    result["warnings"] = merged
    result["files"] = dict(files)
    estimate_files = estimate.get("files")
    if isinstance(estimate_files, Mapping) and dict(estimate_files) != dict(files):
        result["estimate_files"] = dict(estimate_files)
    if export_info:
        result["export"] = dict(export_info)
    for key, value in estimate.items():  # C1'in eklediği alanlar korunur
        if key not in result:
            result[key] = value
    return result


# --------------------------------------------------------------------------- #
# Önizlemeler
# --------------------------------------------------------------------------- #


def _preview_title(work_name: str, result: Mapping[str, Any]) -> str:
    parts = [work_name] if work_name else []
    parts.append(error_label(result))
    parts.append("kalibre edilmedi")
    return " · ".join(parts)


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def render_top(
    path: Path,
    points: np.ndarray,
    colors: np.ndarray | None,
    dims: Mapping[str, Any] | None,
    result: Mapping[str, Any],
    *,
    title: str = "",
) -> None:
    """Üstten görünüm: noktalar + ölçü çizgileri + ± etiketleri."""
    plt = _setup_matplotlib()
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    figure, axes = plt.subplots(figsize=(6.4, 6.4))
    if cloud.shape[0]:
        xy = cloud[:, :2]
        if colors is not None and len(colors) == cloud.shape[0]:
            palette = np.asarray(colors, dtype=np.float64) / 255.0
            axes.scatter(xy[:, 0], xy[:, 1], c=palette, s=3, linewidths=0)
        else:
            axes.scatter(xy[:, 0], xy[:, 1], c=cloud[:, 2], cmap="viridis", s=3, linewidths=0)
        x_min, x_max = float(xy[:, 0].min()), float(xy[:, 0].max())
        y_min, y_max = float(xy[:, 1].min()), float(xy[:, 1].max())
    else:  # pragma: no cover - boş bulut zaten hata verir
        x_min = x_max = y_min = y_max = 0.0

    span = max(x_max - x_min, y_max - y_min, 1e-6)
    for line in dimension_lines(dims, (x_min, x_max, y_min, y_max)):
        (x0, y0), (x1, y1) = line["p0"], line["p1"]
        axes.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={"arrowstyle": "<->", "color": "#c0392b", "lw": 1.2},
        )
        mid_x, mid_y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        offset = 0.03 * span
        if line["axis"] == "x":
            axes.text(mid_x, mid_y + 0.015 * span, line["label"], ha="center", va="bottom",
                      fontsize=8, color="#c0392b")
        else:
            axes.text(mid_x - 0.02 * span, mid_y, line["label"], ha="right", va="center",
                      fontsize=8, color="#c0392b", rotation=90)
    # ölçü çizgileri eksen etiketlerine değmesin: alt/sol boşluk bırakılır.
    # Pencere kare yapılır ki eşit ölçek (aspect) sınırları bozmasın.
    x_lo, x_hi = x_min - 0.16 * span, x_max + 0.05 * span
    y_lo, y_hi = y_min - 0.16 * span, y_max + 0.05 * span
    size = max(x_hi - x_lo, y_hi - y_lo)
    centre_x, centre_y = (x_lo + x_hi) / 2.0, (y_lo + y_hi) / 2.0
    axes.set_xlim(centre_x - size / 2.0, centre_x + size / 2.0)
    axes.set_ylim(centre_y - size / 2.0, centre_y + size / 2.0)
    axes.set_aspect("equal", adjustable="box")
    axes.set_xlabel("x (m)")
    axes.set_ylabel("y (m)")
    axes.grid(alpha=0.2, lw=0.4)
    axes.set_title(title or _preview_title("", result), fontsize=9)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def render_3d(
    path: Path,
    points: np.ndarray,
    colors: np.ndarray | None,
    dims: Mapping[str, Any] | None,
    result: Mapping[str, Any],
    *,
    title: str = "",
) -> None:
    """3B görünüm: noktalar + yükseklik çizgisi."""
    plt = _setup_matplotlib()
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    figure = plt.figure(figsize=(6.4, 5.4))
    axes = figure.add_subplot(projection="3d")
    if cloud.shape[0]:
        if colors is not None and len(colors) == cloud.shape[0]:
            palette = np.asarray(colors, dtype=np.float64) / 255.0
            axes.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], c=palette, s=2, linewidths=0)
        else:
            axes.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], c=cloud[:, 2],
                         cmap="viridis", s=2, linewidths=0)
        spans = np.ptp(cloud, axis=0)
        spans[spans <= 0] = 1.0
        axes.set_box_aspect(tuple(float(v) for v in spans))
    height = _dim(dims, "yukseklik")
    try:
        height_m = float(height.get("m"))
    except (TypeError, ValueError):
        height_m = 0.0
    if cloud.shape[0] and math.isfinite(height_m) and height_m > 0:
        # yükseklik çizgisi binanın zemin temasına konur (bulutun köşesine değil:
        # aykırı noktalar köşeyi boşluğa taşıyabiliyor)
        low = float(np.percentile(cloud[:, 2], 5))
        contact = cloud[cloud[:, 2] <= low + 1e-9]
        anchor = np.median(contact[:, :2] if contact.shape[0] else cloud[:, :2], axis=0)
        axes.plot([anchor[0], anchor[0]], [anchor[1], anchor[1]], [0.0, height_m],
                  color="#c0392b", lw=1.4)
        axes.text(float(anchor[0]), float(anchor[1]), height_m * 1.06,
                  dimension_label("yukseklik", height),
                  fontsize=7, color="#c0392b", zorder=5,
                  bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#c0392b",
                        "lw": 0.5, "alpha": 0.85})
    axes.set_xlabel("x (m)")
    axes.set_ylabel("y (m)")
    axes.set_zlabel("z (m)")
    axes.view_init(elev=18, azim=-62)
    axes.set_title(title or _preview_title("", result), fontsize=9)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


# --------------------------------------------------------------------------- #
# Akış
# --------------------------------------------------------------------------- #


def _scale_value(estimate: Mapping[str, Any] | None) -> float | None:
    scale = (estimate or {}).get("scale") if isinstance(estimate, Mapping) else None
    if not isinstance(scale, Mapping):
        return None
    value = scale.get("m_per_unit")
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number > 0 else None


def _extent(points: np.ndarray) -> dict[str, float]:
    if points.shape[0] == 0:
        return {"x": 0.0, "y": 0.0, "z": 0.0}
    spans = np.ptp(points, axis=0)
    return {"x": float(spans[0]), "y": float(spans[1]), "z": float(spans[2])}


def export_work(
    work: Path,
    *,
    max_points: int = MAX_POINTS,
    previews: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """İş klasöründen ``out/`` çıktılarını üretir ve ``result.json`` gövdesini döndürür."""
    work = Path(work)
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []
    estimate = read_json(work / "estimate.json")
    if not isinstance(estimate, Mapping):
        estimate = {}
        warnings.append("estimate.json yok: ölçek ve boyut tahmini raporlanmadı.")
    sfm_report = read_json(work / "sfm_report.json")
    if not isinstance(sfm_report, Mapping):
        sfm_report = {}
        warnings.append("sfm_report.json yok: kayıt/izdüşüm istatistiği raporlanmadı.")

    scale = _scale_value(estimate)
    source = "sparse/0 bina noktaları"
    metric_ply = work / "metric" / "building_facades.ply"

    points: np.ndarray
    colors: np.ndarray | None
    cloud_info: dict[str, Any] = {}
    pre_scaled = False  # yedek kaynak zaten metre çerçevesinde mi
    units_from_ply: str | None = None
    try:
        model = _load_model(work)
        cloud = _building_cloud(work, model)
        points = cloud["points"]
        colors = cloud["colors"]
        cloud_info = {"gravity": cloud["gravity"], "mask": cloud["mask"],
                      "n_model_points": int(getattr(model, "points").shape[0])}
    except Exception as exc:
        if not metric_ply.is_file():
            raise ExportError(f"nokta bulutu üretilemedi: {exc}") from exc
        points, colors = read_ply(metric_ply)
        points = np.asarray(points, dtype=np.float64)
        facades = read_json(work / "facades.json")
        fac_scale = _scale_value(facades if isinstance(facades, Mapping) else None)
        if fac_scale is None:
            factor_note = ("facades.json'da ölçek yok: metric PLY olduğu gibi alındı "
                           "(metre varsayıldı)")
            units_from_ply = "m"
        elif scale is not None:
            points = points * (scale / fac_scale)
            factor_note = f"cephe ölçeği {fac_scale:.4f} → tahmin ölçeği {scale:.4f}"
            units_from_ply = "m"
        else:
            factor_note = f"cephe ölçeği {fac_scale:.4f} olduğu gibi (tahmin ölçeği yok)"
            units_from_ply = "m"
        source = "metric/building_facades.ply (yedek)"
        pre_scaled = True
        warnings.append(
            "Seyrek model okunamadı, metric/building_facades.ply kullanıldı "
            f"({factor_note})."
        )
        cloud_info = {}

    if points.shape[0] == 0:
        raise ExportError("bina noktası yok: dışa aktarılacak bulut boş")

    if pre_scaled:
        units = units_from_ply or "m"
    elif scale is None:
        units = "model"
        warnings.append(
            "Ölçek yok (estimate.scale.m_per_unit null): PLY model biriminde yazıldı, "
            "metre değil."
        )
    else:
        units = "m"
        points = points * scale

    exported, palette, indices = select_subset(points, colors, max_points, seed=seed)
    if palette is None and colors is not None:
        warnings.append("Renkler nokta sayısıyla eşleşmedi: PLY renksiz yazıldı.")
    if indices.shape[0] < points.shape[0]:
        warnings.append(
            f"Nokta bulutu {points.shape[0]} → {indices.shape[0]} noktaya seyreltildi."
        )
    below = float((exported[:, 2] < -0.05).mean() * 100.0) if exported.shape[0] else 0.0
    if below >= 5.0:
        warnings.append(
            f"Noktaların %{tr_number(below, 1)}'i zemin düzleminin 5 cm'den fazla altında "
            "(kaide/merdiven veya zemin kestirimi kayması); z=0 kestirilen zemin düzlemidir."
        )

    unit_label = "metre, +Z yukarı, zemin z=0" if units == "m" else "model birimi (ölçek yok)"
    ply_path = out_dir / "building.ply"
    written = write_ply_binary(
        ply_path, exported, palette,
        comment=f"videoFEM recon.export ({unit_label}) kaynak: {source}",
    )

    files = {
        "building_ply": "building.ply",
        "preview_top": "preview_top.png",
        "preview_3d": "preview_3d.png",
    }
    export_info: dict[str, Any] = {
        "created": now_iso(),
        "units": units,
        "scale_m_per_unit": scale,
        "points_total": int(points.shape[0]),
        "points_exported": int(written),
        "source": source,
        "colored": palette is not None,
        "extent": _extent(exported),
        "max_points": int(max_points),
    }
    if cloud_info:
        export_info["gravity_source"] = cloud_info.get("gravity", {}).get("source")
        export_info["building_mask"] = cloud_info.get("mask")

    title = _preview_title(work.name, {"error_x95_pct": estimate.get("error_x95_pct")})
    if previews:
        for name, function, suffix in (
            ("preview_top.png", render_top, "üstten"),
            ("preview_3d.png", render_3d, "3B"),
        ):
            try:
                function(
                    out_dir / name,
                    exported,
                    palette,
                    estimate.get("dims") or {},
                    {"error_x95_pct": estimate.get("error_x95_pct")},
                    title=f"{title} · {suffix}",
                )
            except Exception as exc:  # önizleme çizilemezse eksik kalır, iş durmaz
                warnings.append(f"{name} çizilemedi: {exc}")
                files.pop("preview_top" if name == "preview_top.png" else "preview_3d", None)
                (out_dir / name).unlink(missing_ok=True)

    result = build_result(
        estimate,
        sfm_report,
        files,
        export_info=export_info,
        warnings=warnings,
    )
    write_json_atomic(out_dir / "result.json", result)
    return result


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m recon.export",
        description="İş klasöründen building.ply, önizlemeler ve result.json üretir.",
    )
    parser.add_argument("--work", required=True, type=Path, help="çalışma klasörü (PLAN.md §4)")
    parser.add_argument("--max-points", type=int, default=MAX_POINTS,
                        help=f"PLY'de en fazla nokta (varsayılan {MAX_POINTS})")
    parser.add_argument("--no-previews", action="store_true", help="PNG önizlemeleri çizme")
    parser.add_argument("--seed", type=int, default=0, help="seyreltme tohumu")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    work = args.work.resolve()
    try:
        result = export_work(
            work,
            max_points=args.max_points,
            previews=not args.no_previews,
            seed=args.seed,
        )
    except ExportError as exc:
        print(f"[export] HATA: {exc}")
        return 3
    if not args.quiet:
        info = result.get("export", {})
        print(f"[export] {info.get('points_exported')} nokta, birim: {info.get('units')}, "
              f"kaynak: {info.get('source')}")
        for name in DIM_NAMES:
            item = (result.get("dims") or {}).get(name)
            if isinstance(item, Mapping):
                print(f"[export] {dimension_label(name, item)}")
        print(f"[export] {error_label(result)}")
        for warning in result.get("warnings") or []:
            print(f"[export] ! {warning}")
        print(f"[export] yazıldı: {work / 'out' / 'result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
