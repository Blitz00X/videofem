"""recon.metric — metrik ölçek, z-yukarı metrik çıktılar ve bina kesimi (A4).

PLAN.md §5 A4: ölçek kaynakları öncelik sırasıyla

1. ``--known "<ad>:<uç1>|<uç2>=<metre>"`` — işaretlenmiş iki nokta, en az iki
   karede görülüyorsa üçgenleme; tek karede görülüyorsa seyrek noktalara ışın
   yakınlığı ile oturtma (PLAN: "en yakın ışın kesişimi"). Alternatif:
   ``--known-3d "i,j=<metre>"`` (3B nokta kimlikleri).
2. ``webxr.json`` + kare zaman damgaları → ``scale.umeyama_webxr.align_webxr_to_sfm``.
3. OSM ayak izi (``meta.json`` GPS) → zemine dik yerçekimi, bina noktalarının
   üstten izdüşümü, OSM izine 2B benzerlik oturtması (kenar + yaw + öteleme).

Yerçekimi zemin düzleminden (RANSAC) gelir; ``--up`` ile elle verilebilir.
Çıktı: ``scale.json``, ``metric/points.ply``, ``metric/mesh.ply`` (varsa),
``metric/building.ply`` (OSM izi + tampon veya bina maskesi oylaması).

Uydurma sayı üretilmez: ölçek kaynağı yoksa modül hata verir, varsayılan ölçek
uydurmaz. Ölçülemeyen belirsizlik ``null`` olarak yazılır.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scale.osm_footprint import (  # noqa: E402
    extract_topdown_obb,
    fetch_osm_footprints,
    read_ply_xyz,
    scale_from_footprint,
)
from scale.umeyama_webxr import align_webxr_to_sfm  # noqa: E402

__all__ = [
    "CameraView",
    "Known3DSpec",
    "KnownSpec",
    "MetricError",
    "SparseModel",
    "combine_scale_sources",
    "estimate_gravity",
    "load_sparse_model",
    "main",
    "measure_segment",
    "parse_known_3d",
    "parse_known_spec",
    "rotation_up_to_z",
    "write_ply",
]

# Ölçek kaynaklarının PLAN §2 öncelik sırası.
PRIORITY: tuple[str, ...] = ("known", "known_3d", "webxr", "osm")
_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

_DEFAULT_PIXEL_SIGMA_PX = 1.0
_DEFAULT_SNAP_PX = 4.0
_DEFAULT_KNOWN_SIGMA_M = 0.005
_DEFAULT_POINT_SIGMA_M = 0.02
_MIN_TRIANGLE_ANGLE_DEG = 1.0
_DEFAULT_COMBINE_PCT = 3.0


class MetricError(RuntimeError):
    """Ölçek kurulamadığında yükseltilir; sahte ölçek üretilmez."""


# ---------------------------------------------------------------------------
# Kamera görünümü ve seyrek model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraView:
    """Tek bir kayıtlı kare: iç parametreler, poz ve (varsa) pycolmap kamerası.

    ``r``/``t`` dünya→kamera dönüşümüdür (COLMAP kuralı); kamera merkezi
    ``-R^T t``. ``camera`` verilirse (pycolmap kamera nesnesi) radyal bozunum
    ``cam_from_img``/``img_from_cam`` ile tam hesaba katılır; verilmezse iğne
    deliği modeli kullanılır (testler ve bozunumsuz modeller).

    Not: kamera nesnesi burada **tutulur**. pycolmap kamera nesnesine bağlı
    metotlar, nesne yaşamadığı sürece geçersiz belleğe bakabilir; bu yüzden
    bağlı metot yerine nesnenin kendisi saklanır.
    """

    name: str
    width: int
    height: int
    k: np.ndarray
    r: np.ndarray
    t: np.ndarray
    camera: Any | None = None

    @property
    def center(self) -> np.ndarray:
        return -self.r.T @ self.t

    @property
    def focal(self) -> float:
        return float((self.k[0, 0] + self.k[1, 1]) / 2.0)

    def normalized(self, xy: np.ndarray) -> np.ndarray:
        """Piksel → normalize kamera düzlemi (bozunum varsa giderilir)."""

        points = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if self.camera is not None:
            return np.asarray(self.camera.cam_from_img(points), dtype=np.float64).reshape(-1, 2)
        return np.column_stack(
            (
                (points[:, 0] - self.k[0, 2]) / self.k[0, 0],
                (points[:, 1] - self.k[1, 2]) / self.k[1, 1],
            )
        )

    def ray(self, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
        """Pikselden dünya ışını: (başlangıç = kamera merkezi, birim yön)."""

        normalized = self.normalized(np.array([[x, y]], dtype=np.float64))[0]
        direction_cam = np.array([normalized[0], normalized[1], 1.0])
        direction = self.r.T @ direction_cam
        norm = float(np.linalg.norm(direction))
        if not math.isfinite(norm) or norm <= 0.0:
            raise MetricError(f"{self.name}: ışın yönü hesaplanamadı")
        return self.center, direction / norm

    def pixels(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Dünya noktalarını piksele izdüşür; ÖN koşul maskesini ayrı döndürür."""

        points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        cam = points @ self.r.T + self.t
        depth = cam[:, 2]
        if self.camera is not None:
            ahead = depth > 0.0
            out = np.full((points.shape[0], 2), np.nan, dtype=np.float64)
            if np.any(ahead):
                out[ahead] = np.asarray(
                    self.camera.img_from_cam(cam[ahead]), dtype=np.float64
                ).reshape(-1, 2)
            return out, ahead
        safe = np.where(np.abs(depth) < 1e-12, 1e-12, depth)
        uv = np.column_stack((cam[:, 0] / safe, cam[:, 1] / safe))
        px = np.column_stack(
            (
                uv[:, 0] * self.k[0, 0] + self.k[0, 2],
                uv[:, 1] * self.k[1, 1] + self.k[1, 2],
            )
        )
        return px, depth > 0.0


@dataclass
class SparseModel:
    """Seyrek COLMAP modeli + kare başına 2B gözlemler (maske oylaması için)."""

    views: dict[str, CameraView]
    points: np.ndarray
    point_ids: np.ndarray
    colors: np.ndarray | None = None
    observations: dict[int, list[tuple[str, float, float]]] = field(default_factory=dict)
    source: str = ""
    reconstruction: Any | None = None
    """pycolmap nesnesi; kamera nesneleri buna referans verdiği için tutulur."""

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64).reshape(-1, 3)
        self.point_ids = np.asarray(self.point_ids, dtype=np.int64).reshape(-1)
        if self.points.shape[0] != self.point_ids.shape[0]:
            raise MetricError("nokta sayısı ile nokta kimliği sayısı uyuşmuyor")

    @property
    def centers(self) -> np.ndarray:
        return np.array([view.center for view in self.views.values()], dtype=np.float64)

    @property
    def camera_ups(self) -> np.ndarray:
        """Kare başına "kameranın yukarısı" (COLMAP kuralında ``-R^T e_y``)."""

        down = np.array([0.0, 1.0, 0.0])
        return np.array(
            [-view.r.T @ down for view in self.views.values()], dtype=np.float64
        ).reshape(-1, 3)

    @property
    def diagonal(self) -> float:
        if self.points.shape[0] < 2:
            return 1.0
        span = np.ptp(self.points, axis=0)
        diagonal = float(np.linalg.norm(span))
        return diagonal if diagonal > 0.0 else 1.0

    def index_of(self, point_id: int) -> int:
        hits = np.flatnonzero(self.point_ids == int(point_id))
        if hits.size == 0:
            raise MetricError(f"3B nokta kimliği modelde yok: {point_id}")
        return int(hits[0])

    def point_of(self, point_id: int) -> np.ndarray:
        return self.points[self.index_of(point_id)]


def load_sparse_model(path: str | Path) -> SparseModel:
    """COLMAP seyrek modelini (binary veya metin) pycolmap ile okur.

    ``path`` ya model klasörüdür (``cameras.bin``/``.txt`` içeren) ya da iş
    klasörüdür; iş klasörü verilirse ``sparse/0`` aranır.
    """

    try:
        import pycolmap
    except ImportError as exc:  # pragma: no cover - venv'de kurulu
        raise MetricError(
            "pycolmap bulunamadı; seyrek model okunamıyor "
            "(~/repos/videofem/.venv/bin/python kullanın)"
        ) from exc

    model_path, work_path = _resolve_model_path(Path(path))
    reconstruction = pycolmap.Reconstruction(str(model_path))
    if reconstruction.num_reg_images() == 0:
        raise MetricError(f"{model_path}: kayıtlı kare yok")

    views: dict[str, CameraView] = {}
    observations: dict[int, list[tuple[str, float, float]]] = {}
    for image in reconstruction.images.values():
        camera = image.camera
        pose = image.cam_from_world()
        views[image.name] = CameraView(
            name=image.name,
            width=int(camera.width),
            height=int(camera.height),
            k=np.asarray(camera.calibration_matrix(), dtype=np.float64),
            r=np.asarray(pose.rotation.matrix(), dtype=np.float64),
            t=np.asarray(pose.translation, dtype=np.float64),
            camera=camera,
        )
        for point2d in image.points2D:
            if not point2d.has_point3D():
                continue
            observations.setdefault(int(point2d.point3D_id), []).append(
                (image.name, float(point2d.xy[0]), float(point2d.xy[1]))
            )

    point_ids: list[int] = []
    xyz: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    for point3d_id, point3d in reconstruction.points3D.items():
        point_ids.append(int(point3d_id))
        xyz.append(np.asarray(point3d.xyz, dtype=np.float64))
        colors.append(np.asarray(point3d.color, dtype=np.uint8))

    return SparseModel(
        views=views,
        points=np.array(xyz, dtype=np.float64).reshape(-1, 3),
        point_ids=np.array(point_ids, dtype=np.int64),
        colors=np.array(colors, dtype=np.uint8).reshape(-1, 3) if colors else None,
        observations=observations,
        source=str(model_path.relative_to(work_path)) if work_path is not None else str(model_path),
        reconstruction=reconstruction,
    )


def _resolve_model_path(path: Path) -> tuple[Path, Path | None]:
    """İş klasörü veya model klasörü verildiğinde model klasörünü bulur."""

    markers = ("cameras.bin", "cameras.txt")
    if any((path / marker).exists() for marker in markers):
        return path, None
    candidate = path / "sparse" / "0"
    if any((candidate / marker).exists() for marker in markers):
        return candidate, path
    raise MetricError(
        f"{path}: COLMAP seyrek modeli yok (cameras.bin/cameras.txt beklenirdi; "
        "önce recon.sfm çalışmalı)"
    )


# ---------------------------------------------------------------------------
# Ölçü metni ayrıştırma
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KnownSpec:
    """Tek bir metrik ölçü: iki uç, her ucun 1+ karedeki pikseli, gerçek metre."""

    name: str
    kind: str
    metres: float
    endpoints: tuple[tuple[tuple[str, float, float], ...], ...]
    raw: str

    @property
    def signature(self) -> str:
        parts = []
        for endpoint in self.endpoints:
            observations = sorted(
                (name, round(float(x), 2), round(float(y), 2)) for name, x, y in endpoint
            )
            parts.append(";".join(f"{n}@{x:.2f},{y:.2f}" for n, x, y in observations))
        return "known|" + " || ".join(parts)


@dataclass(frozen=True)
class Known3DSpec:
    """İki 3B nokta kimliği ile verilmiş metrik ölçü."""

    name: str
    kind: str
    metres: float
    point_ids: tuple[int, int]
    raw: str

    @property
    def signature(self) -> str:
        first, second = sorted(self.point_ids)
        return f"known_3d|{first},{second}"


def _is_number(text: str) -> bool:
    try:
        float(text)
    except (TypeError, ValueError):
        return False
    return True


def _looks_like_image(token: str) -> bool:
    lowered = token.strip().lower()
    return lowered.endswith(_IMAGE_SUFFIXES) or "/" in lowered


def _parse_observations(text: str) -> tuple[tuple[str, float, float], ...]:
    """``img:x,y;img2:x,y`` gözlem listesini çözer."""

    observations: list[tuple[str, float, float]] = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise MetricError(
                f"gözlem '<kare>:<x>,<y>' biçiminde olmalı, alınan: {chunk!r}"
            )
        image, coords = chunk.rsplit(":", 1)
        pieces = coords.split(",")
        if len(pieces) != 2:
            raise MetricError(f"piksel koordinatı '<x>,<y>' olmalı, alınan: {coords!r}")
        try:
            x = float(pieces[0])
            y = float(pieces[1])
        except ValueError as exc:
            raise MetricError(f"piksel koordinatı sayı değil: {coords!r}") from exc
        image = image.strip()
        if not image:
            raise MetricError(f"kare adı boş: {chunk!r}")
        observations.append((image, x, y))
    if not observations:
        raise MetricError("gözlem listesi boş")
    return tuple(observations)


def parse_known_spec(text: str) -> KnownSpec:
    """``--known`` metnini çözer.

    Kabul edilen biçimler::

        "<ad>:<uç1>|<uç2>=<metre>"                 (genel biçim)
        "<uç1>|<uç2>=<metre>"                      (ad isteğe bağlı)
        "<kare>:<x1>,<y1>:<x2>,<y2>=<metre>"       (PLAN §5 kısa yazımı)
        "<ad>:<kare>:<x1>,<y1>:<x2>,<y2>=<metre>"

    ``<uç>`` = ``<kare>:<x>,<y>[;<kare>:<x>,<y>]...`` — aynı fiziksel nokta
    birden çok karede işaretlenebilir (üçgenleme için gerekli).
    """

    raw = text.strip()
    if not raw:
        raise MetricError("--known metni boş")
    if "=" not in raw:
        raise MetricError(f"--known '<...>=<metre>' biçiminde olmalı: {raw!r}")
    body, metres_text = raw.rsplit("=", 1)
    try:
        metres = float(metres_text)
    except ValueError as exc:
        raise MetricError(f"metre değeri sayı değil: {metres_text!r}") from exc
    if not math.isfinite(metres) or metres <= 0.0:
        raise MetricError(f"metre değeri pozitif olmalı: {metres_text!r}")

    name: str | None = None
    body = body.strip()

    if "|" in body:
        if ":" in body:
            head, tail = body.split(":", 1)
            if head.strip() and not _looks_like_image(head):
                name = head.strip()
                body = tail
        pieces = body.split("|")
        if len(pieces) != 2:
            raise MetricError(f"--known tam iki uç içermeli ('uç1|uç2'): {raw!r}")
        endpoints = tuple(_parse_observations(piece) for piece in pieces)
    else:
        tokens = [token.strip() for token in body.split(":")]
        coord_like = [
            len(token.split(",")) == 2
            and _is_number(token.split(",")[0])
            and _is_number(token.split(",")[1])
            for token in tokens
        ]
        if len(tokens) == 3 and coord_like[1] and coord_like[2] and _looks_like_image(tokens[0]):
            image = tokens[0]
            endpoints = (
                ((image, float(tokens[1].split(",")[0]), float(tokens[1].split(",")[1])),),
                ((image, float(tokens[2].split(",")[0]), float(tokens[2].split(",")[1])),),
            )
        elif (
            len(tokens) == 4
            and coord_like[2]
            and coord_like[3]
            and _looks_like_image(tokens[1])
        ):
            name = tokens[0]
            image = tokens[1]
            endpoints = (
                ((image, float(tokens[2].split(",")[0]), float(tokens[2].split(",")[1])),),
                ((image, float(tokens[3].split(",")[0]), float(tokens[3].split(",")[1])),),
            )
        else:
            raise MetricError(
                "--known çözülemedi. Genel biçim: "
                "'<ad>:<kare>:<x>,<y>|<kare>:<x>,<y>=<metre>' "
                f"(aldığım: {raw!r})"
            )

    return KnownSpec(
        name=name if name is not None else "olcu",
        kind="known",
        metres=metres,
        endpoints=endpoints,
        raw=raw,
    )


def parse_known_3d(text: str) -> Known3DSpec:
    """``--known-3d "i,j=<metre>"`` metnini çözer (isteğe bağlı ``ad:`` öneki)."""

    raw = text.strip()
    if "=" not in raw:
        raise MetricError(f"--known-3d '<i>,<j>=<metre>' biçiminde olmalı: {raw!r}")
    body, metres_text = raw.rsplit("=", 1)
    try:
        metres = float(metres_text)
    except ValueError as exc:
        raise MetricError(f"metre değeri sayı değil: {metres_text!r}") from exc
    if not math.isfinite(metres) or metres <= 0.0:
        raise MetricError(f"metre değeri pozitif olmalı: {metres_text!r}")

    name = "3d"
    if ":" in body:
        head, tail = body.split(":", 1)
        name = head.strip() or "3d"
        body = tail
    pieces = [piece.strip() for piece in body.split(",")]
    if len(pieces) != 2:
        raise MetricError(f"--known-3d tam iki nokta kimliği içermeli: {raw!r}")
    try:
        ids = (int(pieces[0]), int(pieces[1]))
    except ValueError as exc:
        raise MetricError(f"nokta kimlikleri tam sayı değil: {body!r}") from exc
    if ids[0] == ids[1]:
        raise MetricError(f"aynı nokta iki kez verilmiş: {raw!r}")
    return Known3DSpec(name=name, kind="known_3d", metres=metres, point_ids=ids, raw=raw)


# ---------------------------------------------------------------------------
# Ölçü geometrisi: ışın, üçgenleme, ışın oturtma
# ---------------------------------------------------------------------------


def _closest_points_on_rays(
    origin_a: np.ndarray,
    direction_a: np.ndarray,
    origin_b: np.ndarray,
    direction_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """İki ışının en yakın noktaları: (pa, pb, ta, tb, açı_rad)."""

    # w0 = a - b konvansiyonu: t ve s, ışın yönleri boyunca POZİTİF mesafelerdir.
    delta = origin_a - origin_b
    cosine = float(direction_a @ direction_b)
    d = float(direction_a @ delta)
    e = float(direction_b @ delta)
    denominator = 1.0 - cosine * cosine
    if abs(denominator) < 1e-12:
        raise MetricError("ışınlar paralel; üçgenleme tanımsız")
    t_a = (cosine * e - d) / denominator
    t_b = (e - cosine * d) / denominator
    point_a = origin_a + t_a * direction_a
    point_b = origin_b + t_b * direction_b
    angle = float(math.acos(max(-1.0, min(1.0, cosine))))
    return point_a, point_b, float(t_a), float(t_b), angle


def triangulate_observations(
    model: SparseModel,
    observations: Sequence[tuple[str, float, float]],
    *,
    pixel_sigma_px: float = _DEFAULT_PIXEL_SIGMA_PX,
    min_angle_deg: float = _MIN_TRIANGLE_ANGLE_DEG,
    snap_px: float = _DEFAULT_SNAP_PX,
) -> dict[str, Any]:
    """Bir işaretli noktayı 3B'ye çözer.

    İki veya daha fazla karede işaretlenmişse en geniş açılı ışın çifti
    üçgenlenir. Tek karede işaretlenmişse ışına en yakın seyrek nokta
    (``snap_px`` piksel konisi içinde) kullanılır; bu durumda belirsizlik
    kestirilemez ve ``sigma_model`` ``None`` döner.
    """

    views: list[CameraView] = []
    for image, x, y in observations:
        del x, y
        if image not in model.views:
            raise MetricError(
                f"{image}: kare modelde kayıtlı değil (kayıtlı kare sayısı: "
                f"{len(model.views)})"
            )
        views.append(model.views[image])

    if len(observations) >= 2:
        best: dict[str, Any] | None = None
        for i in range(len(observations)):
            for j in range(i + 1, len(observations)):
                if observations[i][0] == observations[j][0]:
                    continue
                origin_i, direction_i = views[i].ray(observations[i][1], observations[i][2])
                origin_j, direction_j = views[j].ray(observations[j][1], observations[j][2])
                try:
                    point_a, point_b, t_a, t_b, angle = _closest_points_on_rays(
                        origin_i, direction_i, origin_j, direction_j
                    )
                except MetricError:
                    continue
                if t_a <= 0.0 or t_b <= 0.0:
                    continue
                if best is None or angle > best["angle_rad"]:
                    best = {
                        "point": (point_a + point_b) / 2.0,
                        "angle_rad": angle,
                        "gap": float(np.linalg.norm(point_a - point_b)),
                        "depth": (t_a + t_b) / 2.0,
                        "pair": (views[i], views[j]),
                    }
        if best is None:
            raise MetricError(
                "işaretli nokta için üçgenlenecek geçerli ışın çifti yok "
                "(kareler aynı ya da nokta kamera arkasında)"
            )
        angle_deg = math.degrees(best["angle_rad"])
        if angle_deg < min_angle_deg:
            raise MetricError(
                f"ışın açısı çok küçük ({angle_deg:.2f}° < {min_angle_deg}°); "
                "üçgenleme güvenilmez — noktayı daha uzak bir karede de işaretleyin"
            )
        view_a, view_b = best["pair"]
        focal = (view_a.focal + view_b.focal) / 2.0
        sigma_model = float(
            pixel_sigma_px
            * best["depth"]
            / (focal * max(math.sin(best["angle_rad"]), 1e-6))
        )
        return {
            "point": best["point"],
            "method": "triangulation",
            "n_views": len(observations),
            "angle_deg": angle_deg,
            "gap": best["gap"],
            "sigma_model": sigma_model,
            "views_used": [view_a.name, view_b.name],
        }

    image, x, y = observations[0]
    view = views[0]
    pixels, ahead = view.pixels(model.points)
    if not np.any(ahead):
        raise MetricError(f"{image}: hiçbir 3B nokta kamera önünde değil")
    errors = np.linalg.norm(pixels - np.array([x, y], dtype=np.float64), axis=1)
    candidate = ahead & np.isfinite(errors) & (errors <= snap_px)
    if not np.any(candidate):
        nearest = float(np.nanmin(np.where(ahead, errors, np.nan)))
        raise MetricError(
            f"{image}: ({x:.1f},{y:.1f}) yakınında {snap_px} px içinde seyrek nokta yok "
            f"(en yakın {nearest:.1f} px); noktayı ikinci bir karede de işaretleyin"
        )
    indices = np.flatnonzero(candidate)
    origin, direction = view.ray(x, y)
    offsets = model.points[indices] - origin
    along = offsets @ direction
    perpendicular = np.linalg.norm(
        offsets - along[:, None] * direction[None, :], axis=1
    )
    order = np.lexsort((along, perpendicular))
    chosen = int(indices[order[0]])
    return {
        "point": model.points[chosen].copy(),
        "method": "ray_snap",
        "n_views": 1,
        "angle_deg": None,
        "gap": float(perpendicular[order[0]]),
        "sigma_model": None,
        "view": image,
        "pixel_error": float(errors[chosen]),
        "n_candidates": int(indices.size),
        "point_id": int(model.point_ids[chosen]),
    }


def measure_segment(
    model: SparseModel,
    spec: KnownSpec | Known3DSpec,
    *,
    pixel_sigma_px: float = _DEFAULT_PIXEL_SIGMA_PX,
    snap_px: float = _DEFAULT_SNAP_PX,
    known_sigma_m: float = _DEFAULT_KNOWN_SIGMA_M,
    point_sigma_m: float = _DEFAULT_POINT_SIGMA_M,
    min_angle_deg: float = _MIN_TRIANGLE_ANGLE_DEG,
) -> dict[str, Any]:
    """Ölçüyü model biriminde ölçer ve m/birim oranını döndürür.

    ``sigma_pct`` birinci mertebe tahmindir: uç konum belirsizliği
    ``sigma_px * derinlik / (odak * sin(ışın açısı))`` ile gerçek ölçünün
    okuma hatası birlikte eklenir. Işın oturtma (tek kare) kullanıldıysa
    ``sigma_pct`` ``None`` döner — uydurulmaz.
    """

    if isinstance(spec, Known3DSpec):
        point_a = model.point_of(spec.point_ids[0])
        point_b = model.point_of(spec.point_ids[1])
        # point_sigma_m metre cinsindendir; model birimine çevrilir ki aşağıdaki
        # göreli belirsizlik doğru olsun (sigma_model = sigma_m * uzunluk / metre).
        raw_length = float(np.linalg.norm(point_b - point_a))
        if not math.isfinite(raw_length) or raw_length <= 0.0:
            raise MetricError(f"{spec.name}: 3B nokta çifti çakışık")
        sigma_model = float(point_sigma_m) * raw_length / float(spec.metres)
        endpoints: list[dict[str, Any]] = [
            {
                "method": "point_id",
                "point_id": int(spec.point_ids[0]),
                "sigma_model": sigma_model,
            },
            {
                "method": "point_id",
                "point_id": int(spec.point_ids[1]),
                "sigma_model": sigma_model,
            },
        ]
    else:
        if len(spec.endpoints) != 2:
            raise MetricError(f"{spec.name}: ölçü iki uç içermeli")
        resolved = [
            triangulate_observations(
                model,
                endpoint,
                pixel_sigma_px=pixel_sigma_px,
                min_angle_deg=min_angle_deg,
                snap_px=snap_px,
            )
            for endpoint in spec.endpoints
        ]
        point_a = resolved[0]["point"]
        point_b = resolved[1]["point"]
        endpoints = resolved

    length = float(np.linalg.norm(point_b - point_a))
    if not math.isfinite(length) or length <= 0.0:
        raise MetricError(f"{spec.name}: ölçülen uzunluk sıfır")
    m_per_unit = float(spec.metres / length)

    sigmas = [endpoint.get("sigma_model") for endpoint in endpoints]
    sigma_pct: float | None = None
    sigma_components: dict[str, Any] = {
        "known_sigma_m": float(known_sigma_m),
        "endpoint_sigma_model": sigmas,
    }
    if all(value is not None for value in sigmas):
        sigma_length = float(math.hypot(*[float(value) for value in sigmas]))
        relative_model = sigma_length / length
        relative_known = float(known_sigma_m) / float(spec.metres)
        sigma_pct = 100.0 * math.hypot(relative_model, relative_known)
        sigma_components["relative_model_pct"] = 100.0 * relative_model
        sigma_components["relative_known_pct"] = 100.0 * relative_known
    else:
        sigma_components["note"] = (
            "ışın oturtma (tek kare) kullanıldı; üçgenleme belirsizliği kestirilemiyor"
        )

    return {
        "name": spec.name,
        "kind": spec.kind,
        "raw": spec.raw,
        "signature": spec.signature,
        "metres": float(spec.metres),
        "model_length": length,
        "m_per_unit": m_per_unit,
        "sigma_pct": sigma_pct,
        "sigma_components": sigma_components,
        "endpoints": [
            {key: value for key, value in endpoint.items() if key != "point"}
            for endpoint in endpoints
        ],
    }


# ---------------------------------------------------------------------------
# Yerçekimi (zemin düzlemi) ve çerçeve dönüşümü
# ---------------------------------------------------------------------------


def fit_plane_pca(points: np.ndarray) -> dict[str, Any]:
    """Noktaların PCA düzlemi: merkez, normal ve düzlük ölçütleri."""

    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if cloud.shape[0] < 3:
        raise MetricError("düzlem için en az üç nokta gerekli")
    centroid = cloud.mean(axis=0)
    centered = cloud - centroid
    covariance = centered.T @ centered / max(1, cloud.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    normal = eigenvectors[:, 2]
    scale = float(eigenvalues[0]) if eigenvalues[0] > 0.0 else 1.0
    return {
        "centroid": centroid,
        "normal": normal / max(float(np.linalg.norm(normal)), 1e-12),
        "flatness_ratio": float(eigenvalues[2] / scale),
        "elongation_ratio": float(eigenvalues[1] / scale),
        "residual_rms": float(math.sqrt(max(eigenvalues[2], 0.0))),
    }


def ransac_plane(
    points: np.ndarray,
    *,
    threshold: float,
    iterations: int = 400,
    seed: int | None = 42,
    max_points: int = 20000,
) -> dict[str, Any]:
    """RANSAC düzlem: en çok iç noktalı düzlem + iç noktalarda PCA incelmesi."""

    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cloud = cloud[np.isfinite(cloud).all(axis=1)]
    if cloud.shape[0] < 3:
        raise MetricError("RANSAC düzlem için en az üç geçerli nokta gerekli")
    rng = np.random.default_rng(seed)
    if cloud.shape[0] > max_points:
        sample = cloud[rng.choice(cloud.shape[0], size=max_points, replace=False)]
    else:
        sample = cloud

    best_mask: np.ndarray | None = None
    best_normal: np.ndarray | None = None
    best_key: tuple[int, float] | None = None
    n_sample = sample.shape[0]
    for _ in range(max(1, int(iterations))):
        chosen = rng.choice(n_sample, size=3, replace=False)
        p0, p1, p2 = sample[chosen]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-12:
            continue
        normal = normal / norm
        distances = np.abs((sample - p0) @ normal)
        mask = distances <= threshold
        count = int(np.count_nonzero(mask))
        if count < 3:
            continue
        key = (count, -float(distances[mask].mean()))
        if best_key is None or key > best_key:
            best_key = key
            best_mask = mask
            best_normal = normal

    if best_mask is None or best_normal is None:
        raise MetricError("RANSAC düzlem bulunamadı (noktalar dejenere)")

    refined = fit_plane_pca(sample[best_mask])
    normal = refined["normal"]
    if float(normal @ best_normal) < 0.0:
        normal = -normal
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    distances = np.abs((sample - refined["centroid"]) @ normal)
    inliers = distances <= threshold
    return {
        "centroid": refined["centroid"],
        "normal": normal,
        "inliers": int(np.count_nonzero(inliers)),
        "total": int(n_sample),
        "inlier_fraction": float(np.count_nonzero(inliers) / n_sample),
        "threshold": float(threshold),
        "residual_rms": float(math.sqrt(np.mean(distances[inliers] ** 2))),
    }


def estimate_gravity(
    points: np.ndarray,
    centers: np.ndarray | None = None,
    *,
    camera_ups: np.ndarray | None = None,
    threshold: float | None = None,
    iterations: int = 400,
    seed: int | None = 42,
    manual_up: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Yerçekimi yönünü (yukarı birim vektör) model koordinatlarında kestirir.

    Sinyal sırası:

    1. ``manual_up`` — kullanıcı verdi, hiçbir şey doğrulanmaz.
    2. ``camera_ups`` — kare başına "kameranın yukarısı" (COLMAP'te ``-R^T e_y``).
       Telefon yürürken kabaca dik tutulduğu için bu, işaret dahil doğru yönü
       verir. Zemin düzlemi RANSAC'ı bu yönü yalnızca inceltir ve zemin
       seviyesini (``plane_point``) bulur.
    3. Yalnız nokta bulutu — alt dilimlerde RANSAC; **işaret** noktaların
       çoğunluğunun üstte kalmasıyla seçilir. Bu yol zemin ile çatıyı
       ayırt edemez (ikisi de "destek düzlemi" gibi görünür), bu yüzden
       ``sign_ambiguous`` uyarısı döner.

    Dönen sözlük ``up``, ``source``, ``plane_point`` (zemin düzlemi noktası),
    ``inliers``, ``inlier_fraction`` ve uyarı notlarını içerir.
    """

    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cloud = cloud[np.isfinite(cloud).all(axis=1)]
    if cloud.shape[0] < 3:
        raise MetricError("yerçekimi için en az üç geçerli nokta gerekli")

    if manual_up is not None:
        up = np.asarray(manual_up, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(up))
        if not math.isfinite(norm) or norm <= 0.0:
            raise MetricError("--up vektörü geçersiz")
        return {
            "up": up / norm,
            "source": "manual",
            "plane_point": None,
            "inliers": None,
            "inlier_fraction": None,
            "sign_ambiguous": False,
            "note": "--up ile elle verildi; zemin düzlemi doğrulanmadı",
        }

    if threshold is None:
        threshold = max(float(np.linalg.norm(np.ptp(cloud, axis=0))) * 0.005, 1e-9)

    # 1) Kamera eksenlerinden yön ipucu (işaret buradan gelir).
    hint: np.ndarray | None = None
    hint_info: dict[str, Any] | None = None
    if camera_ups is not None:
        directions = np.asarray(camera_ups, dtype=np.float64).reshape(-1, 3)
        directions = directions[np.isfinite(directions).all(axis=1)]
        if directions.shape[0] >= 3:
            lengths = np.linalg.norm(directions, axis=1)
            valid = lengths > 1e-12
            if int(np.count_nonzero(valid)) >= 3:
                unit = directions[valid] / lengths[valid, None]
                mean = unit.mean(axis=0)
                # Uyum: tam hizalı birim vektörlerde |ortalama| = 1, rastgele 0.
                consistency = float(np.linalg.norm(mean))
                if consistency >= 0.7:
                    hint = mean / consistency
                    hint_info = {
                        "n_views": int(unit.shape[0]),
                        "consistency": consistency,
                    }

    # 2) Kamera merkezleri düzlemi (yürüyüş düzlemi) — yalnız tanılama/ipucu.
    center_info: dict[str, Any] | None = None
    center_normal: np.ndarray | None = None
    if centers is not None:
        center_cloud = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
        if center_cloud.shape[0] >= 3:
            try:
                plane = fit_plane_pca(center_cloud)
            except MetricError:
                plane = None
            if (
                plane is not None
                and plane["flatness_ratio"] <= 0.10
                and plane["elongation_ratio"] >= 0.05
            ):
                center_normal = plane["normal"]
                center_info = {
                    "flatness_ratio": plane["flatness_ratio"],
                    "elongation_ratio": plane["elongation_ratio"],
                }

    min_band = max(12, int(0.02 * cloud.shape[0]))

    # 3) İpucu varsa: alt dilimde zemin düzlemi (işaret korunur).
    if hint is not None:
        projection = (cloud - cloud.mean(axis=0)) @ hint
        band = cloud[projection <= float(np.percentile(projection, 30.0))]
        plane = None
        if band.shape[0] >= min_band:
            try:
                plane = ransac_plane(band, threshold=threshold, iterations=iterations, seed=seed)
            except MetricError:
                plane = None
        if plane is not None and abs(float(plane["normal"] @ hint)) >= 0.8:
            normal = np.asarray(plane["normal"], dtype=np.float64)
            if float(normal @ hint) < 0.0:
                normal = -normal
            normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
            return {
                "up": normal,
                "source": "camera_axes+ground",
                "plane_point": np.asarray(plane["centroid"], dtype=np.float64),
                "inliers": int(plane["inliers"]),
                "inlier_fraction": float(plane["inlier_fraction"]),
                "threshold": float(threshold),
                "camera_axes": hint_info,
                "camera_plane": center_info,
                "sign_ambiguous": False,
                "note": (
                    "yön kamera eksenlerinden (COLMAP -R^T e_y) geldi; düzlem "
                    "yalnızca inceltme ve zemin seviyesi için kullanıldı"
                ),
            }
        return {
            "up": hint,
            "source": "camera_axes",
            "plane_point": None,
            "inliers": None,
            "inlier_fraction": None,
            "threshold": float(threshold),
            "camera_axes": hint_info,
            "camera_plane": center_info,
            "sign_ambiguous": False,
            "note": "zemin düzlemi bulunamadı; yön yalnız kamera eksenlerinden",
        }

    # 4) Yalnız nokta bulutu: dilimlerde RANSAC, işaret çoğunluktan.
    candidates: list[dict[str, Any]] = []
    for axis in list(range(3)) + (["camera_plane"] if center_normal is not None else []):
        if axis == "camera_plane":
            projection = (cloud - cloud.mean(axis=0)) @ center_normal
            source = "camera_centers_plane"
        else:
            projection = cloud[:, axis]
            source = f"ground_axis_{axis}"
        band = cloud[projection <= float(np.percentile(projection, 30.0))]
        if band.shape[0] < min_band:
            continue
        try:
            plane = ransac_plane(band, threshold=threshold, iterations=iterations, seed=seed)
        except MetricError:
            continue
        candidates.append(
            {
                "normal": plane["normal"],
                "centroid": plane["centroid"],
                "inliers": plane["inliers"],
                "inlier_fraction": plane["inlier_fraction"],
                "source": source,
            }
        )

    if not candidates:
        raise MetricError(
            "zemin düzlemi bulunamadı; yerçekimini --up x,y,z ile elle verin"
        )

    best = max(candidates, key=lambda item: (item["inliers"], item["inlier_fraction"]))
    normal = np.asarray(best["normal"], dtype=np.float64)
    centroid = np.asarray(best["centroid"], dtype=np.float64)
    if float(np.mean((cloud - centroid) @ normal)) < 0.0:
        normal = -normal
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    return {
        "up": normal,
        "source": best["source"],
        "plane_point": centroid,
        "inliers": int(best["inliers"]),
        "inlier_fraction": float(best["inlier_fraction"]),
        "threshold": float(threshold),
        "camera_plane": center_info,
        "sign_ambiguous": True,
        "note": (
            "kamera ekseni ipucu yok: işaret noktaların çoğunluğundan seçildi; "
            "zemin ile çatı karışabilir (belirsiz)"
        ),
    }


def rotation_up_to_z(up: Sequence[float]) -> np.ndarray:
    """``up`` vektörünü +Z'ye taşıyan en küçük dönme matrisi (Rodrigues)."""

    vector = np.asarray(up, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 0.0:
        raise MetricError("yerçekimi vektörü geçersiz")
    vector = vector / norm
    target = np.array([0.0, 0.0, 1.0])
    cosine = float(np.clip(vector @ target, -1.0, 1.0))
    if cosine > 1.0 - 1e-12:
        return np.eye(3)
    if cosine < -1.0 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(vector, target)
    sine = float(np.linalg.norm(axis))
    axis = axis / sine
    angle = math.atan2(sine, cosine)
    k_matrix = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return (
        np.eye(3)
        + math.sin(angle) * k_matrix
        + (1.0 - math.cos(angle)) * (k_matrix @ k_matrix)
    )


def rotation_2d(angle_rad: float) -> np.ndarray:
    """Düzlemsel (z ekseni etrafında) 2x2 dönme."""

    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)


def rotation_z(angle_rad: float) -> np.ndarray:
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )


def transform_points(
    points: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: Sequence[float],
) -> np.ndarray:
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return float(scale) * (cloud @ np.asarray(rotation, dtype=np.float64).T) + np.asarray(
        translation, dtype=np.float64
    ).reshape(1, 3)


# ---------------------------------------------------------------------------
# 2B yardımcılar: dışbükey zarf, poligon içi, poligon mesafesi, IoU
# ---------------------------------------------------------------------------


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """2B dışbükey zarf köşeleri (scipy)."""

    from scipy.spatial import ConvexHull

    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    cloud = cloud[np.isfinite(cloud).all(axis=1)]
    if cloud.shape[0] < 3:
        raise MetricError("dışbükey zarf için en az üç nokta gerekli")
    try:
        hull = ConvexHull(cloud)
    except Exception as exc:  # pragma: no cover - dejenere bulut
        raise MetricError("dışbükey zarf hesaplanamadı (dejenere bulut)") from exc
    return cloud[hull.vertices]


def points_in_polygon(points: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Düzlemsel ışın atma ile poligon içi testi (vektörel)."""

    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    polygon = np.asarray(ring, dtype=np.float64).reshape(-1, 2)
    if polygon.shape[0] < 3:
        raise MetricError("poligon en az üç köşe içermeli")
    inside = np.zeros(cloud.shape[0], dtype=bool)
    x = cloud[:, 0]
    y = cloud[:, 1]
    for index in range(polygon.shape[0]):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % polygon.shape[0]]
        if y1 == y2:
            continue
        crosses = (y1 > y) != (y2 > y)
        if not np.any(crosses):
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            x_intersect = (x2 - x1) * (y - y1) / (y2 - y1) + x1
        inside ^= crosses & (x < x_intersect)
    return inside


def distance_to_polygon(points: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Her noktanın poligon kenarına en kısa uzaklığı."""

    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    polygon = np.asarray(ring, dtype=np.float64).reshape(-1, 2)
    if polygon.shape[0] < 3:
        raise MetricError("poligon en az üç köşe içermeli")
    best = np.full(cloud.shape[0], np.inf, dtype=np.float64)
    for index in range(polygon.shape[0]):
        start = polygon[index]
        segment = polygon[(index + 1) % polygon.shape[0]] - start
        length_sq = float(segment @ segment)
        if length_sq <= 0.0:
            continue
        offsets = cloud - start
        t = np.clip((offsets @ segment) / length_sq, 0.0, 1.0)
        projection = start + t[:, None] * segment[None, :]
        best = np.minimum(best, np.linalg.norm(cloud - projection, axis=1))
    return best


def polygon_iou(
    ring_a: np.ndarray,
    ring_b: np.ndarray,
    *,
    grid: int = 96,
) -> float:
    """İki poligonun örtüşmesi (düzgün ızgarada IoU yaklaşıklığı)."""

    first = np.asarray(ring_a, dtype=np.float64).reshape(-1, 2)
    second = np.asarray(ring_b, dtype=np.float64).reshape(-1, 2)
    steps = max(8, int(grid))
    lower = np.minimum(first.min(axis=0), second.min(axis=0))
    upper = np.maximum(first.max(axis=0), second.max(axis=0))
    axis_x = np.linspace(lower[0], upper[0], steps)
    axis_y = np.linspace(lower[1], upper[1], steps)
    mesh_x, mesh_y = np.meshgrid(axis_x, axis_y)
    samples = np.column_stack((mesh_x.ravel(), mesh_y.ravel()))
    inside_a = points_in_polygon(samples, first)
    inside_b = points_in_polygon(samples, second)
    union = int(np.count_nonzero(inside_a | inside_b))
    if union == 0:
        return 0.0
    return float(np.count_nonzero(inside_a & inside_b) / union)


# ---------------------------------------------------------------------------
# Ölçek kaynakları
# ---------------------------------------------------------------------------


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MetricError(f"{path}: JSON okunamadı ({exc})") from exc


def scale_from_known(
    model: SparseModel,
    specs: Sequence[KnownSpec | Known3DSpec],
    *,
    pixel_sigma_px: float = _DEFAULT_PIXEL_SIGMA_PX,
    snap_px: float = _DEFAULT_SNAP_PX,
    known_sigma_m: float = _DEFAULT_KNOWN_SIGMA_M,
    point_sigma_m: float = _DEFAULT_POINT_SIGMA_M,
    min_angle_deg: float = _MIN_TRIANGLE_ANGLE_DEG,
) -> list[dict[str, Any]]:
    """Her verilmiş ölçüyü ayrı bir ölçek kaynağına çevirir (hata gizlenmez)."""

    sources: list[dict[str, Any]] = []
    for spec in specs:
        try:
            measured = measure_segment(
                model,
                spec,
                pixel_sigma_px=pixel_sigma_px,
                snap_px=snap_px,
                known_sigma_m=known_sigma_m,
                point_sigma_m=point_sigma_m,
                min_angle_deg=min_angle_deg,
            )
        except MetricError as exc:
            sources.append(
                {
                    "name": spec.name,
                    "kind": spec.kind,
                    "value": None,
                    "sigma_pct": None,
                    "signature": spec.signature,
                    "raw": spec.raw,
                    "error": str(exc),
                }
            )
            continue
        sources.append(
            {
                "name": spec.name,
                "kind": spec.kind,
                "value": measured["m_per_unit"],
                "sigma_pct": measured["sigma_pct"],
                "signature": measured["signature"],
                "raw": measured["raw"],
                "detail": {
                    "metres": measured["metres"],
                    "model_length": measured["model_length"],
                    "endpoints": measured["endpoints"],
                    "sigma_components": measured["sigma_components"],
                },
            }
        )
    return sources


def scale_from_webxr(
    model: SparseModel,
    work: Path,
    *,
    threshold_m: float = 0.15,
    seed: int | None = 42,
    n_iters: int = 400,
) -> dict[str, Any]:
    """``webxr.json`` ile SfM kamera merkezlerini Umeyama ile hizalar."""

    empty = {
        "name": "webxr",
        "kind": "webxr",
        "value": None,
        "sigma_pct": None,
        "signature": "webxr|yok",
    }
    webxr_path = work / "webxr.json"
    if not webxr_path.exists():
        return dict(empty, error=f"{webxr_path.name} yok; WebXR yolu kullanılamaz")

    trajectory = _read_json(webxr_path, default=[])
    if not isinstance(trajectory, list) or len(trajectory) < 3:
        return dict(empty, error="webxr.json en az üç poz içermeli")

    xr_poses: list[dict[str, Any]] = []
    for entry in trajectory:
        if not isinstance(entry, Mapping):
            continue
        position = entry.get("position") or entry.get("pos")
        if position is None:
            continue
        xr_poses.append({"t": entry.get("t"), "pos": list(position)})
    if len(xr_poses) < 3:
        return dict(empty, error="webxr.json içinde kullanılabilir 'position' yok")

    times: dict[str, float] = {}
    frames = _read_json(work / "frames.json", default=None)
    if isinstance(frames, list):
        for entry in frames:
            if not isinstance(entry, Mapping):
                continue
            name = entry.get("name")
            moment = entry.get("t")
            if name and isinstance(moment, (int, float)) and math.isfinite(float(moment)):
                times[str(name)] = float(moment)

    sfm_poses = [
        {"t": times[name], "pos": view.center.tolist()}
        for name, view in model.views.items()
        if name in times
    ]
    if len(sfm_poses) < 3:
        return dict(
            empty,
            error=(
                "frames.json içinde kayıtlı karelerin zaman damgası yok; "
                "WebXR eşleştirmesi kurulamadı"
            ),
        )

    try:
        result = align_webxr_to_sfm(
            sfm_poses, xr_poses, n_iters=n_iters, threshold_m=threshold_m, seed=seed
        )
    except (ValueError, RuntimeError) as exc:
        return dict(empty, error=f"WebXR hizalaması başarısız: {exc}")

    sigma = result.get("uncertainty_pct")
    return {
        "name": "webxr",
        "kind": "webxr",
        "value": float(result["scale_m_per_unit"]),
        "sigma_pct": None if sigma is None else float(sigma),
        "signature": "webxr|trajectory",
        "detail": {
            "n_pairs": result.get("n_pairs"),
            "n_inliers": result.get("n_inliers"),
            "inlier_ratio": result.get("inlier_ratio"),
            "rmse_m": result.get("rmse_m"),
            "path_length_ratio": result.get("path_length_ratio"),
            "pairing": result.get("pairing"),
            "threshold_m": float(threshold_m),
        },
    }


def _serialise_footprints(footprints: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Ayak izlerini JSON'a çevirir (numpy dizileri liste olur)."""

    out: list[dict[str, Any]] = []
    for entry in footprints:
        item: dict[str, Any] = {}
        for key, value in entry.items():
            if isinstance(value, np.ndarray):
                item[key] = value.tolist()
            elif isinstance(value, (np.floating, np.integer)):
                item[key] = value.item()
            else:
                item[key] = value
        out.append(item)
    return out


def save_footprint_cache(path: Path, footprints: Sequence[Mapping[str, Any]]) -> None:
    """Ayak izlerini yeniden kullanılabilir JSON önbelleğine yazar."""

    write_json(path, _serialise_footprints(footprints))


def load_footprints(
    meta: Mapping[str, Any],
    *,
    radius_m: float,
    cache: Path | None,
    timeout: float = 20.0,
    retries: int = 2,
    backoff_s: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """OSM ayak izlerini önbellekten veya Overpass'tan alır.

    Overpass yoğunken 502 döndürebilir; üstel bekleme ile birkaç kez denenir
    ve son hata açık mesajla yükseltilir (sessizce boş liste dönülmez).
    """

    if cache is not None:
        payload = _read_json(cache, default=None)
        if not isinstance(payload, list):
            raise MetricError(f"{cache}: ayak izi listesi (JSON dizi) beklenirdi")
        footprints: list[dict[str, Any]] = []
        for entry in payload:
            if not isinstance(entry, Mapping):
                raise MetricError(f"{cache}: ayak izi kaydı nesne değil")
            item = dict(entry)
            for key in ("corners_2d", "rings_local"):
                if item.get(key) is not None:
                    item[key] = np.asarray(item[key], dtype=np.float64)
            footprints.append(item)
        return footprints, {"origin": "cache", "path": str(cache), "n": len(footprints)}

    gps = meta.get("gps")
    if not gps or len(gps) != 2:
        raise MetricError(
            "meta.json içinde GPS yok; OSM ölçeği için gps:[lat,lon] gerekli "
            "(veya --osm-cache ile önbellek verin)"
        )
    attempts = max(1, int(retries) + 1)
    footprints: list[dict[str, Any]] = []
    last_error: Exception | None = None
    used_attempts = 0
    for attempt in range(attempts):
        used_attempts = attempt + 1
        try:
            footprints = list(
                fetch_osm_footprints(
                    float(gps[0]), float(gps[1]), radius_m=radius_m, timeout=timeout
                )
            )
            last_error = None
            break
        except (RuntimeError, ValueError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(max(0.0, float(backoff_s)) * (2**attempt))
    if last_error is not None:
        raise MetricError(
            f"OSM ayak izi alınamadı ({used_attempts} deneme): {last_error}"
        ) from last_error
    if not footprints:
        raise MetricError(f"OSM'de {radius_m:.0f} m yarıçapta bina bulunamadı (gps={list(gps)})")
    return footprints, {
        "origin": "overpass",
        "gps": [float(gps[0]), float(gps[1])],
        "radius_m": float(radius_m),
        "n": len(footprints),
        "attempts": used_attempts,
    }


def pick_footprint(
    footprints: Sequence[Mapping[str, Any]], selector: str | None
) -> Mapping[str, Any]:
    """Ayak izini seçer: verilen kimlik veya sorgu noktasına en yakın bina."""

    if not footprints:
        raise MetricError("ayak izi listesi boş")
    if selector:
        for entry in footprints:
            candidate = f"{entry.get('osm_type')}/{entry.get('osm_id')}"
            if selector in (candidate, str(entry.get("osm_id"))):
                return entry
        raise MetricError(f"OSM ayak izi seçilemedi: {selector}")
    return min(footprints, key=lambda entry: float(entry.get("distance_m", 0.0)))


def scale_from_osm(
    building_points: np.ndarray,
    *,
    footprint: Mapping[str, Any],
    up: np.ndarray,
    plane_point: np.ndarray | None,
    source_text: Mapping[str, Any],
) -> dict[str, Any]:
    """OSM ayak izinden ölçek + yaw + çapa kestirir (ENU çerçevesi)."""

    rotation_up = rotation_up_to_z(up)
    cloud = np.asarray(building_points, dtype=np.float64).reshape(-1, 3)
    if cloud.shape[0] < 10:
        raise MetricError("OSM ölçeği için en az 10 bina noktası gerekli")

    # Zemine oturan noktalar bina zarfına katılmaz: geniş zemin düzlemi OBB'yi
    # şişirip ölçeği bozar. Eşik model köşegenine göre ölçeklenir.
    kept_ground_filter = None
    if plane_point is not None:
        heights = (cloud - np.asarray(plane_point, dtype=np.float64).reshape(1, 3)) @ np.asarray(
            up, dtype=np.float64
        ).reshape(3)
        tolerance = max(0.005 * float(np.linalg.norm(np.ptp(cloud, axis=0))), 1e-9)
        keep = heights > tolerance
        if int(np.count_nonzero(keep)) >= max(10, int(0.25 * cloud.shape[0])):
            kept_ground_filter = {
                "tolerance_model_units": tolerance,
                "n_removed": int(np.count_nonzero(~keep)),
            }
            cloud = cloud[keep]

    levelled = cloud @ rotation_up.T

    try:
        obb = extract_topdown_obb(levelled)
    except ValueError as exc:
        raise MetricError(f"bina OBB'si çıkarılamadı: {exc}") from exc

    osm_short = float(footprint["short_side_m"])
    osm_long = float(footprint["long_side_m"])
    try:
        fit = scale_from_footprint(obb, osm_short, osm_long)
    except ValueError as exc:
        raise MetricError(f"OSM ölçek oturtması başarısız: {exc}") from exc
    scale = float(fit["scale_m_per_unit"])

    ring = footprint.get("rings_local")
    if ring is None or len(ring) == 0:
        ring = footprint.get("corners_2d")
    if ring is None or len(ring) == 0:
        raise MetricError("OSM ayak izi halkası yok (rings_local/corners_2d)")
    ring = np.asarray(ring, dtype=np.float64)
    if ring.ndim != 2 or ring.shape[1] != 2 or ring.shape[0] < 3:
        raise MetricError("OSM ayak izi halkası geçersiz")

    if plane_point is not None:
        z_ground = float((np.asarray(plane_point, dtype=np.float64) @ rotation_up.T)[2])
    else:
        z_ground = float(np.percentile(levelled[:, 2], 2.0))

    # Zarf yalnız OBB dikdörtgeni içindeki noktalardan kurulur; aksi halde geniş
    # zemin düzlemi zarfı şişirir ve OSM oturtması yanlış yaw seçer.
    base_angle = float(obb["angle_rad"])
    obb_center = np.asarray(obb["center_2d"], dtype=np.float64).reshape(2)
    long_axis = np.array([math.cos(base_angle), math.sin(base_angle)])
    short_axis = np.array([-math.sin(base_angle), math.cos(base_angle)])
    relative = levelled[:, :2] - obb_center
    inside_obb = (
        np.abs(relative @ long_axis) <= 0.5 * float(obb["long_side"]) * 1.03
    ) & (np.abs(relative @ short_axis) <= 0.5 * float(obb["short_side"]) * 1.03)
    if int(np.count_nonzero(inside_obb)) < 3:
        inside_obb = np.ones(levelled.shape[0], dtype=bool)
    hull = convex_hull_2d(levelled[inside_obb, :2])
    osm_angle = float(footprint.get("angle_rad", 0.0))
    ring_center = ring.mean(axis=0)

    best: dict[str, Any] | None = None
    for quarter in range(4):
        yaw = osm_angle - base_angle + quarter * math.pi / 2.0
        rotated_hull = hull @ rotation_2d(yaw).T
        anchor_xy = rotated_hull.mean(axis=0)
        # IoU ve köşe sapması metre biriminde yapılır: zarf önce ölçeklenir.
        moved = scale * (rotated_hull - anchor_xy) + ring_center
        iou = polygon_iou(moved, ring)
        if best is None or iou > best["iou"]:
            best = {
                "yaw": float(yaw),
                "iou": float(iou),
                "hull": moved,
                "anchor_xy": anchor_xy,
                "rotated_hull": rotated_hull,
            }
    if best is None:  # pragma: no cover - döngü her zaman en az bir kez döner
        raise MetricError("OSM yaw seçilemedi")

    rotation = rotation_z(best["yaw"]) @ rotation_up
    anchor_model = np.array(
        [float(best["anchor_xy"][0]), float(best["anchor_xy"][1]), z_ground]
    )
    anchor_metric = np.array([float(ring_center[0]), float(ring_center[1]), 0.0])

    inside = points_in_polygon(best["hull"], ring)
    distance = np.where(inside, 0.0, distance_to_polygon(best["hull"], ring))

    return {
        "name": "osm",
        "kind": "osm",
        "value": scale,
        "sigma_pct": float(fit["uncertainty_pct"]),
        "signature": f"osm|{footprint.get('osm_type')}/{footprint.get('osm_id')}",
        "detail": {
            "footprint": {
                "osm_type": footprint.get("osm_type"),
                "osm_id": footprint.get("osm_id"),
                "name": footprint.get("name"),
                "distance_m": footprint.get("distance_m"),
                "short_side_m": osm_short,
                "long_side_m": osm_long,
                "height_m": footprint.get("height_m"),
                "angle_rad": osm_angle,
            },
            "obb_model_units": {
                "short_side": float(obb["short_side"]),
                "long_side": float(obb["long_side"]),
                "height": float(obb["height"]),
                "angle_rad": base_angle,
            },
            "predicted_m": fit["predicted_m"],
            "residual_m": fit["residual_m"],
            "residual_pct": fit["residual_pct"],
            "aspect_mismatch_pct": float(fit["aspect_mismatch_pct"]),
            "yaw_rad": best["yaw"],
            "iou": best["iou"],
            "corner_deviation_m": {
                "n_corners": int(best["hull"].shape[0]),
                "mean_m": float(np.mean(distance)),
                "max_m": float(np.max(distance)),
                "inside_fraction": float(np.mean(inside)),
                "note": "model zarfı köşelerinin OSM poligonuna uzaklığı; poligon içi 0 sayılır",
            },
            "n_building_points": int(levelled.shape[0]),
            "ground_filter": kept_ground_filter,
            "source": dict(source_text),
        },
        "frame": {
            "kind": "metric_zup_enu",
            "rotation": rotation.tolist(),
            # Çapa, döndürülmüş çerçevede: metric = scale * (R @ x)_rotated - scale*anchor + anchor_metric
            "anchor_rotated": anchor_model.tolist(),
            "anchor_metric": anchor_metric.tolist(),
            "osm_scale": scale,
        },
        "ring": ring.tolist(),
    }


# ---------------------------------------------------------------------------
# Bina kesimi (OSM poligonu veya bina maskesi oylaması)
# ---------------------------------------------------------------------------


def _mask_path(masks_dir: Path, image_name: str) -> Path | None:
    stem = Path(image_name).stem
    for candidate in (
        masks_dir / f"{image_name}.png",
        masks_dir / f"{stem}.png",
        masks_dir / f"{image_name}.PNG",
        masks_dir / f"{stem}.PNG",
    ):
        if candidate.exists():
            return candidate
    return None


def building_mask_votes(
    model: SparseModel,
    masks_dir: Path,
    *,
    vote_threshold: float = 0.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Seyrek noktaların gözlemlerinden 'bina' oyu toplar."""

    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise MetricError("maske oylaması için opencv gerekli") from exc

    masks: dict[str, np.ndarray | None] = {}
    usable = 0
    for image_name in model.views:
        path = _mask_path(masks_dir, image_name)
        image = None if path is None else cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        masks[image_name] = image
        if image is not None:
            usable += 1
    if usable == 0:
        raise MetricError(f"{masks_dir}: okunabilir bina maskesi yok")

    votes = np.zeros(model.points.shape[0], dtype=np.int32)
    seen = np.zeros(model.points.shape[0], dtype=np.int32)
    lookup = {int(pid): index for index, pid in enumerate(model.point_ids)}
    for point_id, hits in model.observations.items():
        index = lookup.get(int(point_id))
        if index is None:
            continue
        for image_name, x, y in hits:
            mask = masks.get(image_name)
            if mask is None:
                continue
            height, width = mask.shape[:2]
            column = int(round(x))
            row = int(round(y))
            if not (0 <= row < height and 0 <= column < width):
                continue
            seen[index] += 1
            if mask[row, column] > 127:
                votes[index] += 1
    fraction = np.where(seen > 0, votes / np.maximum(seen, 1), np.nan)
    selected = np.isfinite(fraction) & (fraction >= vote_threshold)
    return selected, {
        "method": "building_mask",
        "masks_dir": str(masks_dir),
        "n_masks": usable,
        "n_points_with_observation": int(np.count_nonzero(seen > 0)),
        "n_selected": int(np.count_nonzero(selected)),
        "vote_threshold": float(vote_threshold),
    }


def dense_mask_votes(
    model: SparseModel,
    points: np.ndarray,
    masks_dir: Path,
    *,
    vote_threshold: float = 0.5,
    max_views: int = 8,
    max_points: int = 250_000,
    seed: int | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Yoğun nokta bulutunu maskelere izdüşürüp bina oyu toplar."""

    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise MetricError("maske oylaması için opencv gerekli") from exc

    cloud_all = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    if cloud_all.shape[0] > max_points:
        indices = np.sort(rng.choice(cloud_all.shape[0], size=max_points, replace=False))
    else:
        indices = np.arange(cloud_all.shape[0])
    cloud = cloud_all[indices]

    names = [name for name in model.views if _mask_path(masks_dir, name) is not None]
    if not names:
        raise MetricError(f"{masks_dir}: okunabilir bina maskesi yok")
    if len(names) > max_views:
        picks = np.linspace(0, len(names) - 1, max_views).round().astype(int)
        names = [names[int(index)] for index in picks]

    votes = np.zeros(cloud.shape[0], dtype=np.int32)
    seen = np.zeros(cloud.shape[0], dtype=np.int32)
    for name in names:
        path = _mask_path(masks_dir, name)
        if path is None:  # pragma: no cover - names filtreden geçti
            continue
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        pixels, ahead = model.views[name].pixels(cloud)
        height, width = mask.shape[:2]
        rows = np.round(pixels[:, 1])
        columns = np.round(pixels[:, 0])
        valid = (
            ahead
            & np.isfinite(rows)
            & np.isfinite(columns)
            & (rows >= 0)
            & (rows < height)
            & (columns >= 0)
            & (columns < width)
        )
        if not np.any(valid):
            continue
        rows_int = rows[valid].astype(int)
        columns_int = columns[valid].astype(int)
        seen[valid] += 1
        votes[valid] += (mask[rows_int, columns_int] > 127).astype(np.int32)

    fraction = np.where(seen > 0, votes / np.maximum(seen, 1), np.nan)
    selected = np.isfinite(fraction) & (fraction >= vote_threshold)
    full = np.zeros(cloud_all.shape[0], dtype=bool)
    full[indices] = selected
    return full, {
        "method": "building_mask_dense",
        "masks_dir": str(masks_dir),
        "n_views": len(names),
        "n_points_projected": int(cloud.shape[0]),
        "n_selected": int(np.count_nonzero(full)),
        "vote_threshold": float(vote_threshold),
    }


def crop_by_polygon(points: np.ndarray, ring: np.ndarray, *, buffer_m: float) -> np.ndarray:
    """Poligon içindeki (tampon kadar yakınındaki) noktalar."""

    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    horizontal = cloud[:, :2]
    inside = points_in_polygon(horizontal, ring)
    if buffer_m and buffer_m > 0.0:
        inside = inside | (distance_to_polygon(horizontal, ring) <= float(buffer_m))
    return inside


# ---------------------------------------------------------------------------
# Yazma yardımcıları
# ---------------------------------------------------------------------------


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    """ASCII PLY yazar (x,y,z ve isteğe bağlı rgb)."""

    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    palette = None
    if colors is not None:
        candidate = np.asarray(colors).reshape(-1, 3)
        if candidate.shape[0] == cloud.shape[0]:
            palette = candidate.astype(np.uint8)
    header = [
        "ply",
        "format ascii 1.0",
        "comment videoFEM recon.metric (metre, +Z yukari)",
        f"element vertex {cloud.shape[0]}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if palette is not None:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    header.append("end_header")
    rows = ["\n".join(header)]
    if palette is not None:
        for point, color in zip(cloud.tolist(), palette.tolist()):
            rows.append(
                f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                f"{color[0]} {color[1]} {color[2]}"
            )
    else:
        for point in cloud.tolist():
            rows.append(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f}")
    path.write_text("\n".join(rows) + "\n", encoding="ascii")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Ölçek birleştirme ve çerçeve
# ---------------------------------------------------------------------------


def _priority(item: Mapping[str, Any]) -> tuple[int, int]:
    kind = str(item.get("kind"))
    return (PRIORITY.index(kind) if kind in PRIORITY else 99, int(item.get("index", 0)))


def combine_scale_sources(
    sources: Sequence[Mapping[str, Any]],
    *,
    combine: bool = True,
    threshold_pct: float = _DEFAULT_COMBINE_PCT,
    forced: str | None = None,
) -> dict[str, Any]:
    """PLAN §2 öncelik sırasına göre ölçeği seçer, uyumlu kaynakları birleştirir.

    Birincil kaynak, öncelik sırasında (known → known_3d → webxr → osm) değeri
    olan ilk kaynaktır. Diğer kaynaklar yalnız birincil ile ``threshold_pct``
    içinde uyuşuyorsa ters varyans ağırlığıyla birleştirilir; uyuşmayan kaynak
    ``used=false`` ve ``difference_pct`` ile raporlanır (gizlenmez).
    """

    usable = [
        dict(source, index=index)
        for index, source in enumerate(sources)
        if source.get("value") is not None
    ]
    if not usable:
        raise MetricError(
            "hiçbir ölçek kaynağı kurulamadı (--known / --known-3d / --webxr / --osm "
            "verilmedi veya hepsi başarısız). Ölçek uydurulmadı."
        )

    if forced:
        chosen = [item for item in usable if forced in (item.get("name"), item.get("kind"))]
        if not chosen:
            raise MetricError(f"--scale-source {forced!r} kullanılabilir kaynaklarda yok")
        primary = chosen[0]
    else:
        primary = min(usable, key=_priority)

    entries: list[dict[str, Any]] = []
    weighted: list[tuple[str, float, float]] = []
    warnings: list[str] = []

    for item in usable:
        value = float(item["value"])
        difference = 100.0 * abs(value / float(primary["value"]) - 1.0) if primary["value"] else None
        entry = {
            "name": item.get("name"),
            "kind": item.get("kind"),
            "value": value,
            "sigma_pct": item.get("sigma_pct"),
            "signature": item.get("signature"),
            "raw": item.get("raw"),
            "difference_pct": difference,
            "used": False,
            "detail": item.get("detail"),
        }
        sigma = item.get("sigma_pct")
        finite_sigma = sigma is not None and float(sigma) > 0.0
        if item is primary:
            entry["used"] = True
            entry["role"] = "primary"
            if finite_sigma:
                weighted.append((str(item.get("kind")), value, float(sigma)))
        else:
            agrees = difference is not None and difference <= float(threshold_pct)
            entry["agrees"] = agrees
            if not agrees:
                warnings.append(
                    f"{item.get('kind')} kaynağı birincil ile %{difference:.2f} farklı "
                    f"(eşik %{threshold_pct:.2f}); ölçeğe katılmadı"
                )
            elif combine and finite_sigma:
                entry["used"] = True
                entry["role"] = "blend"
                weighted.append((str(item.get("kind")), value, float(sigma)))
        entries.append(entry)

    for item in sources:
        if item.get("value") is None:
            entries.append(
                {
                    "name": item.get("name"),
                    "kind": item.get("kind"),
                    "value": None,
                    "sigma_pct": None,
                    "signature": item.get("signature"),
                    "raw": item.get("raw"),
                    "used": False,
                    "error": item.get("error"),
                }
            )

    if len(weighted) > 1:
        weights = np.array([1.0 / (sigma * sigma) for _, _, sigma in weighted])
        values = np.array([value for _, value, _ in weighted])
        value = float((weights * values).sum() / weights.sum())
        sigma_pct = float(math.sqrt(1.0 / float(weights.sum())))
        kinds = [kind for kind, _, _ in weighted]
        method = "combined(" + "+".join(kinds) + ")"
    else:
        value = float(primary["value"])
        sigma = primary.get("sigma_pct")
        sigma_pct = None if sigma is None else float(sigma)
        method = str(primary.get("kind"))

    return {
        "m_per_unit": value,
        "sigma_pct": sigma_pct,
        "method": method,
        "primary": {
            "name": primary.get("name"),
            "kind": primary.get("kind"),
            "signature": primary.get("signature"),
        },
        "sources": entries,
        "warnings": warnings,
    }


def build_frame(
    *,
    scale: float,
    up: np.ndarray,
    building_points: np.ndarray,
    plane_point: np.ndarray | None,
    osm_entry: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Metrik çerçeveyi kurar: dönme, çapa, öteleme.

    ``metric = scale * (R @ x_model - anchor_rotated) + anchor_metric``.
    OSM kullanıldıysa çerçeve ENU'dur (doğu +X, kuzey +Y, yer düzlemi z=0);
    aksi halde dönme yalnız yerçekimini +Z'ye taşır ve bina merkezi orijine,
    zemin düzlemi z=0'a gelir.

    Not: ``anchor_rotated`` döndürülmüş (z-yukarı) çerçevededir; ``R`` ile
    çarpılmaz. JSON'a yazılan ``anchor_model`` ise model çerçevesindedir
    (``R^T @ anchor_rotated``) ve yalnız denetim içindir.
    """

    if osm_entry is not None:
        frame = osm_entry["frame"]
        rotation = np.asarray(frame["rotation"], dtype=np.float64)
        anchor_rotated = np.asarray(frame["anchor_rotated"], dtype=np.float64)
        anchor_metric = np.asarray(frame["anchor_metric"], dtype=np.float64)
        kind = str(frame.get("kind", "metric_zup_enu"))
    else:
        rotation = rotation_up_to_z(up)
        levelled = np.asarray(building_points, dtype=np.float64).reshape(-1, 3) @ rotation.T
        if plane_point is not None:
            z_ground = float((np.asarray(plane_point, dtype=np.float64) @ rotation.T)[2])
        else:
            z_ground = float(np.percentile(levelled[:, 2], 2.0))
        anchor_rotated = np.array(
            [float(np.mean(levelled[:, 0])), float(np.mean(levelled[:, 1])), z_ground]
        )
        anchor_metric = np.zeros(3, dtype=np.float64)
        kind = "metric_zup_building"

    anchor_model = rotation.T @ anchor_rotated
    translation = anchor_metric - float(scale) * anchor_rotated
    return {
        "kind": kind,
        "scale": float(scale),
        "rotation": rotation.tolist(),
        "anchor_model": anchor_model.tolist(),
        "anchor_rotated": anchor_rotated.tolist(),
        "anchor_metric": anchor_metric.tolist(),
        "translation": translation.tolist(),
        "note": (
            "metric = scale * (R @ model - anchor_rotated) + anchor_metric; "
            "birim metre, +Z yukarı"
        ),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_vector(text: str) -> tuple[float, float, float]:
    pieces = [piece.strip() for piece in text.split(",")]
    if len(pieces) != 3:
        raise argparse.ArgumentTypeError("vektör 'x,y,z' biçiminde olmalı")
    try:
        return (float(pieces[0]), float(pieces[1]), float(pieces[2]))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"vektör sayı değil: {text!r}") from exc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m recon.metric",
        description=(
            "A4: seyrek COLMAP modelinden metrik ölçek kurar; z-yukarı metrik PLY "
            "çıktıları ve bina kesimini üretir. Ölçek kaynağı yoksa hata verir "
            "(uydurma ölçek yok)."
        ),
    )
    parser.add_argument("--work", required=True, help="iş klasörü (PLAN §4 sözleşmesi)")
    parser.add_argument("--sparse", default="sparse/0", help="model klasörü (varsayılan: sparse/0)")
    parser.add_argument(
        "--known",
        action="append",
        default=[],
        metavar="SPEC",
        help="işaretli kenar: '<ad>:<kare>:<x>,<y>[;<kare>:<x>,<y>]|<kare>:<x>,<y>=<metre>'",
    )
    parser.add_argument(
        "--known-3d",
        action="append",
        default=[],
        metavar="I,J=M",
        help="3B nokta çifti: '[<ad>:]<i>,<j>=<metre>'",
    )
    parser.add_argument("--webxr", action="store_true", help="webxr.json ile Umeyama ölçeğini kullan")
    parser.add_argument("--osm", action="store_true", help="OSM ayak izi ölçeğini kullan (ağ/önbellek)")
    parser.add_argument(
        "--osm-cache",
        default=None,
        help="OSM ayak izi önbelleği (JSON dizi); verilirse ağ kullanılmaz",
    )
    parser.add_argument("--osm-radius", type=float, default=60.0, help="Overpass yarıçapı (m)")
    parser.add_argument(
        "--osm-retries", type=int, default=2, help="Overpass yeniden deneme sayısı (502 için)"
    )
    parser.add_argument("--osm-id", default=None, help="belirli ayak izi: '<tip>/<id>' veya '<id>'")
    parser.add_argument("--osm-dump", default=None, help="ayak izlerini JSON önbelleğine yaz ve dur")
    parser.add_argument("--seed", type=int, default=42, help="RANSAC/örnekleme tohumu")
    parser.add_argument(
        "--pixel-sigma",
        type=float,
        default=_DEFAULT_PIXEL_SIGMA_PX,
        help="işaretleme standart sapması (px)",
    )
    parser.add_argument(
        "--snap-px", type=float, default=_DEFAULT_SNAP_PX, help="tek karede ışın oturtma yarıçapı (px)"
    )
    parser.add_argument(
        "--min-angle-deg",
        type=float,
        default=_MIN_TRIANGLE_ANGLE_DEG,
        help="en küçük üçgenleme açısı (derece)",
    )
    parser.add_argument(
        "--known-sigma-m",
        type=float,
        default=_DEFAULT_KNOWN_SIGMA_M,
        help="gerçek ölçünün okuma hatası (m)",
    )
    parser.add_argument(
        "--point-sigma-m",
        type=float,
        default=_DEFAULT_POINT_SIGMA_M,
        help="--known-3d için 3B nokta konum varsayımı (m)",
    )
    parser.add_argument("--webxr-threshold", type=float, default=0.15, help="WebXR RANSAC eşiği (m)")
    parser.add_argument("--up", type=_parse_vector, default=None, help="yerçekimini elle ver: 'x,y,z'")
    parser.add_argument(
        "--plane-threshold", type=float, default=None, help="zemin düzlemi RANSAC eşiği (model birimi)"
    )
    parser.add_argument("--scale-source", default=None, help="belirli kaynağı zorla (ad veya tür)")
    parser.add_argument("--no-combine", action="store_true", help="uyumlu kaynakları birleştirme")
    parser.add_argument(
        "--combine-threshold-pct",
        type=float,
        default=_DEFAULT_COMBINE_PCT,
        help="birleştirme uyum eşiği (%%)",
    )
    parser.add_argument(
        "--crop",
        choices=["auto", "osm", "mask", "none"],
        default="auto",
        help="bina kesimi yöntemi",
    )
    parser.add_argument("--crop-buffer", type=float, default=0.5, help="OSM poligonu tamponu (m)")
    parser.add_argument("--mask-vote", type=float, default=0.5, help="bina maskesi oy eşiği (0-1)")
    parser.add_argument("--no-mesh", action="store_true", help="metric/mesh.ply yazma")
    parser.add_argument("--json", action="store_true", help="scale.json özetini stdout'a yaz")
    return parser


def _collect_sources(args: argparse.Namespace, model: SparseModel, work: Path) -> list[dict[str, Any]]:
    """Verilen bayraklara göre ölçek kaynaklarını hesaplar."""

    sources: list[dict[str, Any]] = []
    specs: list[KnownSpec | Known3DSpec] = []
    for text in args.known:
        specs.append(parse_known_spec(text))
    for text in args.known_3d:
        specs.append(parse_known_3d(text))
    if specs:
        sources.extend(
            scale_from_known(
                model,
                specs,
                pixel_sigma_px=args.pixel_sigma,
                snap_px=args.snap_px,
                known_sigma_m=args.known_sigma_m,
                point_sigma_m=args.point_sigma_m,
                min_angle_deg=args.min_angle_deg,
            )
        )
    if args.webxr:
        sources.append(
            scale_from_webxr(model, work, threshold_m=args.webxr_threshold, seed=args.seed)
        )
    return sources


def _building_points(
    args: argparse.Namespace, model: SparseModel, work: Path, warnings: list[str]
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Ölçek için kullanılacak nokta kümesini (varsa bina maskesiyle) seçer."""

    masks_dir = work / "building_masks"
    if args.crop not in ("auto", "mask", "osm") or not masks_dir.is_dir():
        return model.points, None
    try:
        mask, info = building_mask_votes(model, masks_dir, vote_threshold=args.mask_vote)
    except MetricError as exc:
        warnings.append(str(exc))
        return model.points, {"method": "building_mask", "error": str(exc)}
    if int(info["n_selected"]) < 20:
        info["used_for_scale"] = False
        warnings.append(
            f"bina maskesi yalnız {info['n_selected']} nokta seçti; ölçekte tüm noktalar kullanıldı"
        )
        return model.points, info
    info["used_for_scale"] = True
    return model.points[mask], info


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Ölçeği kurar, metrik çıktıları yazar ve ``scale.json`` içeriğini döndürür."""

    work = Path(args.work).expanduser().resolve()
    if not work.is_dir():
        raise MetricError(f"iş klasörü yok: {work}")
    sparse = Path(args.sparse)
    model = load_sparse_model(sparse if sparse.is_absolute() else work / sparse)

    warnings: list[str] = []
    meta = _read_json(work / "meta.json", default={}) or {}
    if not isinstance(meta, Mapping):
        raise MetricError("meta.json bir nesne olmalı")

    footprints: list[dict[str, Any]] = []
    footprint_source: dict[str, Any] | None = None
    if args.osm or args.osm_cache or args.osm_dump:
        try:
            footprints, footprint_source = load_footprints(
                meta,
                radius_m=args.osm_radius,
                cache=Path(args.osm_cache).expanduser().resolve() if args.osm_cache else None,
                retries=args.osm_retries,
            )
        except MetricError as exc:
            if args.osm_dump:
                raise
            # OSM kurulamaması diğer ölçek kaynaklarını düşürmemeli.
            warnings.append(str(exc))
            footprints, footprint_source = [], None
        if args.osm_dump and footprints:
            save_footprint_cache(Path(args.osm_dump).expanduser().resolve(), footprints)
            print(f"A4: {len(footprints)} ayak izi yazıldı: {args.osm_dump}")

    sources = _collect_sources(args, model, work)
    building_points, mask_info = _building_points(args, model, work, warnings)

    gravity = estimate_gravity(
        model.points,
        model.centers,
        camera_ups=model.camera_ups,
        threshold=args.plane_threshold,
        seed=args.seed,
        manual_up=args.up,
    )
    up = np.asarray(gravity["up"], dtype=np.float64)

    osm_entry: dict[str, Any] | None = None
    if footprints:
        chosen = pick_footprint(footprints, args.osm_id)
        try:
            osm_entry = scale_from_osm(
                building_points,
                footprint=chosen,
                up=up,
                plane_point=gravity.get("plane_point"),
                source_text=footprint_source or {},
            )
            if args.osm:
                sources.append(osm_entry)
        except MetricError as exc:
            warnings.append(f"OSM ölçeği kurulamadı: {exc}")

    if not any(source.get("value") is not None for source in sources):
        detail = "; ".join(
            f"{source.get('kind')}: {source.get('error')}"
            for source in sources
            if source.get("error")
        )
        extra = (" Kurulamayan kaynaklar: " + detail) if detail else ""
        raise MetricError(
            "hiçbir ölçek kaynağı kurulamadı (--known / --known-3d / --webxr / --osm)."
            " Ölçek uydurulmadı." + extra + ((" Uyarılar: " + "; ".join(warnings)) if warnings else "")
        )

    combined = combine_scale_sources(
        sources,
        combine=not args.no_combine,
        threshold_pct=args.combine_threshold_pct,
        forced=args.scale_source,
    )
    warnings.extend(combined.get("warnings", []))

    scale = float(combined["m_per_unit"])
    frame = build_frame(
        scale=scale,
        up=up,
        building_points=building_points,
        plane_point=gravity.get("plane_point"),
        osm_entry=osm_entry,
    )
    rotation = np.asarray(frame["rotation"], dtype=np.float64)
    translation = np.asarray(frame["translation"], dtype=np.float64)

    metric_points = transform_points(model.points, scale, rotation, translation)
    export_points = metric_points
    export_colors = model.colors
    export_source = model.source or str(args.sparse)
    fused_path = work / "dense" / "fused.ply"
    if fused_path.exists():
        try:
            dense = read_ply_xyz(str(fused_path))
            export_points = transform_points(dense, scale, rotation, translation)
            export_colors = None
            export_source = "dense/fused.ply"
        except ValueError as exc:
            warnings.append(f"dense/fused.ply okunamadı: {exc}")

    metric_dir = work / "metric"
    write_ply(metric_dir / "points.ply", export_points, export_colors)

    mesh_path = work / "dense" / "mesh.ply"
    if mesh_path.exists() and not args.no_mesh:
        try:
            mesh_points = read_ply_xyz(str(mesh_path))
            write_ply(metric_dir / "mesh.ply", transform_points(mesh_points, scale, rotation, translation))
        except ValueError as exc:
            warnings.append(f"dense/mesh.ply okunamadı: {exc}")
    elif not mesh_path.exists():
        warnings.append("dense/mesh.ply yok (yoğun aşama çalışmamış): metric/mesh.ply yazılmadı")

    crop_report: dict[str, Any] = {"method": "none", "n_points": int(export_points.shape[0])}
    building_written = False
    if osm_entry is not None and args.crop in ("auto", "osm"):
        ring = np.asarray(osm_entry["ring"], dtype=np.float64)
        selected = crop_by_polygon(export_points, ring, buffer_m=args.crop_buffer)
        count = int(np.count_nonzero(selected))
        if count >= 20:
            write_ply(
                metric_dir / "building.ply",
                export_points[selected],
                None if export_colors is None else export_colors[selected],
            )
            crop_report = {
                "method": "osm",
                "polygon_source": osm_entry["signature"],
                "buffer_m": float(args.crop_buffer),
                "n_points": count,
                "n_input": int(export_points.shape[0]),
            }
            building_written = True
        else:
            warnings.append(f"OSM kesimi yalnız {count} nokta bıraktı; building.ply yazılmadı")

    masks_dir = work / "building_masks"
    if not building_written and args.crop in ("auto", "mask") and masks_dir.is_dir():
        try:
            if export_source == "dense/fused.ply":
                mask, info = dense_mask_votes(
                    model, export_points, masks_dir, vote_threshold=args.mask_vote
                )
            else:
                mask, info = building_mask_votes(model, masks_dir, vote_threshold=args.mask_vote)
            count = int(np.count_nonzero(mask))
            if count >= 20:
                write_ply(
                    metric_dir / "building.ply",
                    export_points[mask],
                    None if export_colors is None else export_colors[mask],
                )
                crop_report = dict(info, n_points=count, n_input=int(export_points.shape[0]))
                building_written = True
            else:
                warnings.append(f"bina maskesi yalnız {count} nokta seçti; building.ply yazılmadı")
        except MetricError as exc:
            warnings.append(str(exc))

    if not building_written:
        warnings.append(
            "bina kesimi yapılmadı: OSM poligonu veya bina maskesi yok "
            "(metric/building.ply üretilmedi)"
        )

    payload: dict[str, Any] = {
        "m_per_unit": scale,
        "sigma_pct": combined["sigma_pct"],
        "method": combined["method"],
        "sources": combined["sources"],
        "gravity": up.tolist(),
        "frame": frame,
        "gravity_detail": {
            "source": gravity["source"],
            "inliers": gravity.get("inliers"),
            "inlier_fraction": gravity.get("inlier_fraction"),
            "plane_point": None if gravity.get("plane_point") is None else np.asarray(gravity["plane_point"]).tolist(),
            "note": gravity.get("note"),
        },
        "crop": crop_report,
        "inputs": {
            "model": model.source or str(args.sparse),
            "n_registered_images": len(model.views),
            "n_points": int(model.points.shape[0]),
            "n_metric_points": int(export_points.shape[0]),
            "points_export_source": export_source,
            "n_metric_building_points": crop_report.get("n_points") if building_written else None,
        },
        "params": {
            "sparse": str(args.sparse),
            "pixel_sigma_px": float(args.pixel_sigma),
            "snap_px": float(args.snap_px),
            "min_angle_deg": float(args.min_angle_deg),
            "known_sigma_m": float(args.known_sigma_m),
            "point_sigma_m": float(args.point_sigma_m),
            "webxr_threshold_m": float(args.webxr_threshold),
            "crop_buffer_m": float(args.crop_buffer),
            "mask_vote": float(args.mask_vote),
            "combine": not args.no_combine,
            "combine_threshold_pct": float(args.combine_threshold_pct),
            "seed": int(args.seed),
            "osm_radius_m": float(args.osm_radius),
        },
        "warnings": warnings,
    }
    if osm_entry is not None:
        payload["osm"] = {
            "signature": osm_entry["signature"],
            "detail": osm_entry.get("detail"),
            "used_for_scale": bool(args.osm),
            "footprint_source": footprint_source,
            "n_footprints": len(footprints),
            "chosen_osm_id": osm_entry["signature"],
        }
    if mask_info is not None:
        payload["building_masks"] = mask_info
    if args.scale_source:
        payload["forced_source"] = args.scale_source

    write_json(work / "scale.json", payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        payload = run(args)
    except MetricError as exc:
        print(f"recon.metric: {exc}", file=sys.stderr)
        return 3
    if args.json:
        print(json.dumps(payload, indent=1, ensure_ascii=False))
        return 0
    sigma = payload["sigma_pct"]
    sigma_text = "belirsizlik ölçülmedi" if sigma is None else f"±%{sigma:.2f}"
    print(f"ölçek: {payload['m_per_unit']:.6g} m/birim ({payload['method']}, {sigma_text})")
    print(f"yerçekimi: {np.round(payload['gravity'], 4).tolist()} ({payload['gravity_detail']['source']})")
    print(
        f"metric nokta: {payload['inputs']['n_metric_points']} "
        f"({payload['inputs']['points_export_source']})"
    )
    print(f"bina kesimi: {payload['crop'].get('method')} ({payload['crop'].get('n_points')} nokta)")
    for warning in payload["warnings"]:
        print(f"uyarı: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
