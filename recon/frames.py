"""Frame selection for the videoFEM recon pipeline (package A1).

Turns one or more videos and/or image folders into the work-layout frame set
described in ``recon/PLAN.md`` §4 / §5-A1::

    <work>/frames/000001.jpg ...   # yalnız tutulan kareler
    <work>/frames.json             # bütün adayların karar kaydı
    <work>/meta.json               # kaynak/lar, örnekleme, seçim özeti

Pipeline per source::

    hedef örnekleme (1/fps'lik pencere) -> pencerede en keskin kare
      -> bulanıklık eleme (komşu medyanına göre)
      -> neredeyse aynı eleme (ORB yer değiştirmesi < eşik)
      -> yerinde dönme işaretleme (saf dönme modeli) [atılmaz]

Public API (saf fonksiyonlar, CLI'dan bağımsız):

* :func:`working_gray`: 640 px (uzun kenar) gri çalışma görüntüsü
* :func:`laplace_sharpness`: Laplace varyansı (odak ölçütü)
* :func:`match_motion`: iki kare arasında ORB eşleşmesi + homografi + dönme modeli
* :func:`select_frames`: dosya sözleşmesini üreten ana akış
* :func:`main`: ``python -m recon.frames`` girişi

Ölçü birimleri: ``sharpness`` Laplace varyansı (birimsiz), ``motion_px`` ve
``*_px`` alanları **çalışma görüntüsü** pikseli (uzun kenar 640 px), ``t`` saniye.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import cv2
import numpy as np

TOOL_TAG = "recon.frames"
SHARPNESS_LONG_SIDE = 640
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm", ".mpg", ".mpeg"}
FRAME_NAME_RE = re.compile(r"^\d{6}\.jpg$")

# Karar sözlüğü (frames.json "reason" alanı).
REASON_OK = "ok"
REASON_ROTATION = "rotation"
REASON_BLURRY = "blurry"
REASON_DUPLICATE = "duplicate"

REQUIRED_FRAME_KEYS = ("name", "t", "src", "sharpness", "kept", "reason", "width", "height")
REQUIRED_META_KEYS = ("fps", "duration", "source", "webxr", "gps")


class FrameSelectionError(RuntimeError):
    """Çerçeve seçimi yapılamadığında yükseltilir (Türkçe mesaj)."""


# --------------------------------------------------------------------------- #
# Görüntü yardımcıları
# --------------------------------------------------------------------------- #
def working_gray(image: np.ndarray, long_side: int = SHARPNESS_LONG_SIDE) -> np.ndarray:
    """Return a grayscale copy whose longest side is ``long_side`` pixels.

    Bütün keskinlik ve hareket ölçümleri bu ölçekte yapılır; böylece eşikler
    (örn. ``motion_px``) çözünürlükten bağımsız sabit kalır.
    """
    if image is None or getattr(image, "size", 0) == 0:
        raise FrameSelectionError("Boş görüntü verildi.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    if max(h, w) == 0:
        raise FrameSelectionError("Sıfır boyutlu görüntü verildi.")
    scale = float(long_side) / float(max(h, w))
    if abs(scale - 1.0) <= 1e-3:
        return gray
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(gray, size, interpolation=interp)


def laplace_sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian: yüksek = keskin, düşük = bulanık."""
    if gray is None or gray.size == 0:
        return 0.0
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def _resize_long_side(image: np.ndarray, max_side: int | None) -> np.ndarray:
    """Uzun kenarı ``max_side``'a indir (yalnız küçültür); ``None`` ise aynen döner."""
    if not max_side or max_side <= 0:
        return image
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image
    scale = float(max_side) / float(longest)
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- #
# Hareket / dönme ölçümü
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MotionEstimate:
    """İki kare arasındaki hareketin özeti (çalışma görüntüsü pikseli).

    Attributes:
        matches: Lowe oran testini geçen ORB eşleşme sayısı.
        inliers: Homografi RANSAC'ının iç saydığı eşleşme sayısı.
        inlier_ratio: ``inliers / matches`` (eşleşme yoksa 0.0).
        motion_px: İç eşleşmelerin yer değiştirmesinin medyanı (kamera durmuş
            ise ~0, yürürken onlarca piksel).
        homography_px: Serbest homografi modelinin iç eşleşmelerdeki medyan
            artık hatası; parallax (derinlik farkı) varsa büyür.
        rotation_px: Saf dönme modelinin (``K R K^-1``) aynı noktalardaki medyan
            hatası; ``None`` ise model kurulamadı.
        rotation_like: Hareket saf dönme ile açıklanabiliyor mu (yerinde dönme).
        low_parallax: Kareler tek bir homografiyle ve 1 px altı artıkla
            açıklanıyor (parallax yok). Dönme işaretlemesinden daha gevşek bir
            göstergedir: düz bir duvarın önünden yandan geçmek de bunu sağlar.
    """

    matches: int
    inliers: int
    inlier_ratio: float
    motion_px: float | None
    homography_px: float | None
    rotation_px: float | None
    rotation_like: bool
    low_parallax: bool = False


def _orb(max_features: int) -> Any:
    return cv2.ORB_create(nfeatures=max_features, scaleFactor=1.2, nlevels=8, fastThreshold=12)


def _rotation_matrix(rotation_vector: np.ndarray) -> np.ndarray:
    """Rodrigues: 3'lü eksen-açı vektörü -> 3x3 dönme matrisi."""
    theta = float(np.linalg.norm(rotation_vector))
    k = np.asarray(rotation_vector, dtype=np.float64).reshape(3) / theta if theta > 1e-12 else np.zeros(3)
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    if theta <= 1e-12:
        return np.eye(3)
    return np.eye(3) + math.sin(theta) * kx + (1.0 - math.cos(theta)) * (kx @ kx)


def _pure_rotation_residual(
    points_a: np.ndarray,
    points_b: np.ndarray,
    homography: np.ndarray,
    shape: Sequence[int],
    focal_ratio: float,
) -> float | None:
    """Fit ``K R K^-1`` (saf dönme) and return its median reprojection error.

    ``shape`` çalışma görüntüsünün (h, w). Odak uzaklığı ``focal_ratio * uzun kenar``
    ile kabaca tahmin edilir; telefon kamerası için ~0.8 (≈ 64° yatay görüş)
    makul bir varsayımdır ve yalnız bu işaretlemenin kalitesini etkiler.
    """
    if homography is None or len(points_a) < 8:
        return None
    height, width = int(shape[0]), int(shape[1])
    focal = float(focal_ratio) * float(max(height, width))
    if focal <= 1.0:
        return None
    k_matrix = np.array(
        [[focal, 0.0, (width - 1) / 2.0], [0.0, focal, (height - 1) / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    k_inv = np.linalg.inv(k_matrix)
    m = k_inv @ np.asarray(homography, dtype=np.float64) @ k_matrix
    det = float(np.linalg.det(m))
    if not math.isfinite(det) or abs(det) < 1e-12:
        return None
    m = m / math.copysign(abs(det) ** (1.0 / 3.0), det)

    # En yakın dönme matrisi (SVD projeksiyonu) başlangıç noktası olur.
    u, _, vt = np.linalg.svd(m)
    r0 = u @ np.diag([1.0, 1.0, math.copysign(1.0, float(np.linalg.det(u @ vt)))]) @ vt
    try:
        rv0 = cv2.Rodrigues(r0)[0].ravel()
    except cv2.error:
        return None

    pts_a = np.asarray(points_a, dtype=np.float64).reshape(-1, 1, 2)[:300]
    pts_b = np.asarray(points_b, dtype=np.float64).reshape(-1, 1, 2)[:300]

    def residuals(rotation_vector: np.ndarray) -> np.ndarray:
        rot = _rotation_matrix(rotation_vector)
        model = k_matrix @ rot @ k_inv
        projected = cv2.perspectiveTransform(pts_a, model)
        return (projected - pts_b).ravel()

    try:
        from scipy.optimize import least_squares

        solution = least_squares(residuals, rv0, method="lm", max_nfev=200)
        error = solution.fun.reshape(-1, 2)
    except Exception:  # scipy yok / yakınsamadı: işaretleme yapılmaz
        return None
    if not np.all(np.isfinite(error)):
        return None
    return float(np.median(np.linalg.norm(error, axis=1)))


def match_motion(
    previous_gray: np.ndarray,
    current_gray: np.ndarray,
    *,
    max_features: int = 1500,
    ratio_test: float = 0.75,
    ransac_px: float = 3.0,
    focal_ratio: float = 0.8,
    rotation_min_px: float = 3.0,
    rotation_min_inliers: int = 20,
    rotation_min_inlier_ratio: float = 0.85,
    rotation_max_homography_px: float = 0.8,
    rotation_max_px: float = 0.75,
    rotation_rel: float = 0.05,
) -> MotionEstimate:
    """ORB + RANSAC homografi + saf dönme modeli ile iki kareyi karşılaştır.

    Karar eşiği (``dup_px``) burada değil çağıranda uygulanır: ``motion_px``
    pratikte 0 ise kamera durmuştur.
    ``rotation_like`` ise hareket saf dönmeyle açıklanıyor demektir (yerinde
    dönme): bu kare **atılmaz**, yalnız işaretlenir.

    Dönme ölçütü iki şartı birlikte ister: saf dönme modelinin artığı hem
    ``rotation_max_px`` altında (mutlak, ORB gürültü tabanı) hem de yer
    değiştirmenin ``rotation_rel`` katı altında (göreli). Tek başına mutlak eşik
    yetmez: 1 px'lik öteleme ile 1°'lik dönme iki karede ayırt edilemez, göreli
    şart küçük ötelemelerin yanlış işaretlenmesini engeller.
    """
    orb = _orb(max_features)
    kp_a, des_a = orb.detectAndCompute(previous_gray, None)
    kp_b, des_b = orb.detectAndCompute(current_gray, None)
    if des_a is None or des_b is None or len(kp_a) < 8 or len(kp_b) < 8:
        return MotionEstimate(0, 0, 0.0, None, None, None, False)

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    good: list[Any] = []
    for pair in matcher.knnMatch(des_a, des_b, k=2):
        if len(pair) < 2:
            continue
        first, second = pair[0], pair[1]
        if first.distance < ratio_test * second.distance:
            good.append(first)
    if len(good) < 6:
        return MotionEstimate(len(good), 0, 0.0, None, None, None, False)

    points_a = np.array([kp_a[m.queryIdx].pt for m in good], dtype=np.float32)
    points_b = np.array([kp_b[m.trainIdx].pt for m in good], dtype=np.float32)
    raw_displacements = np.linalg.norm(points_b - points_a, axis=1)

    homography, mask = cv2.findHomography(points_a, points_b, cv2.RANSAC, ransac_px)
    if homography is None or mask is None:
        return MotionEstimate(
            len(good), 0, 0.0, float(np.median(raw_displacements)), None, None, False
        )

    inliers = mask.ravel().astype(bool)
    n_inliers = int(inliers.sum())
    if n_inliers < 6:
        return MotionEstimate(
            len(good), n_inliers, n_inliers / len(good), float(np.median(raw_displacements)), None, None, False
        )

    in_a = points_a[inliers]
    in_b = points_b[inliers]
    projected = cv2.perspectiveTransform(in_a.reshape(-1, 1, 2), homography).reshape(-1, 2)
    homography_px = float(np.median(np.linalg.norm(projected - in_b, axis=1)))
    motion_px = float(np.median(np.linalg.norm(in_b - in_a, axis=1)))
    inlier_ratio = n_inliers / len(good)

    low_parallax = (
        n_inliers >= rotation_min_inliers
        and inlier_ratio >= rotation_min_inlier_ratio
        and homography_px <= rotation_max_homography_px
        and motion_px >= rotation_min_px
    )
    rotation_px: float | None = None
    rotation_like = False
    if low_parallax:
        rotation_px = _pure_rotation_residual(in_a, in_b, homography, current_gray.shape, focal_ratio)
        if rotation_px is not None:
            rotation_like = rotation_px <= min(rotation_max_px, rotation_rel * motion_px)

    return MotionEstimate(
        matches=len(good),
        inliers=n_inliers,
        inlier_ratio=inlier_ratio,
        motion_px=motion_px,
        homography_px=homography_px,
        rotation_px=rotation_px,
        rotation_like=rotation_like,
        low_parallax=low_parallax,
    )


# --------------------------------------------------------------------------- #
# Kaynaklar (video / görüntü klasörü)
# --------------------------------------------------------------------------- #
@dataclass
class SourceInfo:
    """Bir girdi kaynağının ölçülen özeti (meta.json ``sources``)."""

    path: str
    kind: str
    native_fps: float | None = None
    frame_count: int | None = None
    duration: float | None = None
    width: int | None = None
    height: int | None = None
    images: int | None = None
    windows: int = 0
    skipped: int = 0
    t_basis: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {key: value for key, value in self.__dict__.items()}


@dataclass
class _Draft:
    """Bir pencerenin seçilmiş aday karesi (henüz karar verilmemiş)."""

    src: str
    t: float | None
    t_basis: str
    width: int
    height: int
    jpeg: bytes
    gray: np.ndarray
    sharpness: float


def _encode_draft(
    frame: np.ndarray,
    *,
    src: str,
    t: float | None,
    t_basis: str,
    max_side: int | None,
    quality: int,
) -> _Draft:
    """Kareyi (gerekirse küçültüp) JPEG'e çevir; ölçümleri yazılacak kare üzerinde yap."""
    out = _resize_long_side(frame, max_side)
    height, width = int(out.shape[0]), int(out.shape[1])
    ok, buffer = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise FrameSelectionError(f"Kare JPEG'e çevrilemedi: {src} t={t}")
    gray = working_gray(out)
    return _Draft(
        src=src,
        t=t,
        t_basis=t_basis,
        width=width,
        height=height,
        jpeg=buffer.tobytes(),
        gray=gray,
        sharpness=laplace_sharpness(gray),
    )


def _iter_video_drafts(
    path: Path,
    *,
    sample_fps: float,
    max_side: int | None,
    quality: int,
    info: SourceInfo,
) -> Iterator[_Draft]:
    """Videoyu sırayla çöz; her ``1/sample_fps`` penceresinde en keskin kareyi ver."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FrameSelectionError(f"Video açılamadı: {path}")
    try:
        native_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(native_fps) or native_fps <= 1e-6:
            raise FrameSelectionError(f"Videonun kare hızı okunamadı: {path}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        info.native_fps = native_fps
        info.frame_count = frame_count or None
        info.duration = (frame_count / native_fps) if frame_count > 0 else None
        info.t_basis = "video_fps"

        best: tuple[float, float, np.ndarray] | None = None  # (sharpness, t, frame)
        best_window: int | None = None
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            t = index / native_fps
            window = int(math.floor(t * sample_fps))
            gray = working_gray(frame)
            sharpness = laplace_sharpness(gray)
            if best is None or window != best_window:
                if best is not None:
                    info.windows += 1
                    yield _encode_draft(
                        best[2],
                        src=str(path),
                        t=best[1],
                        t_basis="video_fps",
                        max_side=max_side,
                        quality=quality,
                    )
                best = (sharpness, t, frame)
                best_window = window
            elif sharpness > best[0]:
                best = (sharpness, t, frame)
            if info.width is None:
                info.width = int(frame.shape[1])
                info.height = int(frame.shape[0])
            index += 1

        if best is not None:
            info.windows += 1
            yield _encode_draft(
                best[2],
                src=str(path),
                t=best[1],
                t_basis="video_fps",
                max_side=max_side,
                quality=quality,
            )
        info.frame_count = index or info.frame_count
        if info.frame_count and info.native_fps:
            info.duration = info.frame_count / info.native_fps
    finally:
        capture.release()


def _natural_key(path: Path) -> tuple[Any, ...]:
    """Sıralamada sayıları sayı gibi ele al (000002 < 000010, IMG_9 < IMG_10)."""
    parts = re.split(r"(\d+)", path.name.lower())
    return tuple((0, int(part)) if part.isdigit() else (1, part) for part in parts)


def _read_image(path: Path) -> np.ndarray | None:
    """Unicode/boşluk içeren yollarda da çalışan görüntü okuma."""
    try:
        buffer = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _folder_times(folder: Path, files: Sequence[Path]) -> tuple[list[float | None], str]:
    """Klasördeki görüntüler için zaman damgaları ve bunun dayanağı.

    1) ``frames.json`` (bu paketin veya tarayıcının çıktısı) içindeki ``t``,
    2) ``meta.json`` içindeki ``fps`` ile ``index / fps``,
    3) hiçbiri yoksa ``None`` (uydurma zaman yazılmaz).
    """
    unknown: list[float | None] = [None] * len(files)
    by_name: dict[str, float] = {}
    for base in (folder, folder.parent):
        frames_json = base / "frames.json"
        if frames_json.is_file():
            payload = _load_json(frames_json)
            if isinstance(payload, list):
                for item in payload:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("name")
                    t_value = item.get("t")
                    if isinstance(name, str) and isinstance(t_value, (int, float)):
                        by_name[name] = float(t_value)
        if by_name:
            break
    if by_name:
        times = [by_name.get(path.name) for path in files]
        if any(value is not None for value in times):
            return times, "frames_json"

    for base in (folder, folder.parent):
        meta = _load_json(base / "meta.json")
        if isinstance(meta, dict):
            fps = meta.get("fps")
            if isinstance(fps, (int, float)) and float(fps) > 0:
                rate = float(fps)
                return [index / rate for index in range(len(files))], "meta_fps"
    return unknown, "none"


def _iter_image_drafts(
    folder: Path,
    *,
    sample_fps: float,
    max_side: int | None,
    quality: int,
    info: SourceInfo,
    warn: Any,
    files: Sequence[Path] | None = None,
) -> Iterator[_Draft]:
    """Görüntü klasörünü tara; zamanı biliniyorsa pencerelere böl, en keskinini ver."""
    if files is None:
        files = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=_natural_key,
        )
    else:
        files = list(files)
    if not files:
        raise FrameSelectionError(f"Klasörde görüntü bulunamadı: {folder}")
    info.images = len(files)
    times, basis = _folder_times(folder, files)
    info.t_basis = basis

    best: _Draft | None = None
    best_window: int | None = None
    for position, (path, t_value) in enumerate(zip(files, times)):
        image = _read_image(path)
        if image is None:
            info.skipped += 1
            warn(f"UYARI: görüntü okunamadı, atlandı: {path}")
            continue
        # Zamanı bilinmeyen görüntü kendi penceresine düşer; negatif indeks, zaman
        # tabanlı pencere indeksleriyle (0, 1, 2 ...) çakışmasın diye kullanılır.
        window = -(position + 1) if t_value is None else int(math.floor(t_value * sample_fps))
        draft = _encode_draft(
            image,
            src=str(path),
            t=t_value,
            t_basis=basis,
            max_side=max_side,
            quality=quality,
        )
        if info.width is None:
            info.width, info.height = draft.width, draft.height
        if best is None or window != best_window:
            if best is not None:
                info.windows += 1
                yield best
            best = draft
            best_window = window
        elif draft.sharpness > best.sharpness:
            best = draft
    if best is not None:
        info.windows += 1
        yield best


def _classify_input(path: Path) -> str:
    if path.is_dir():
        return "images"
    if path.suffix.lower() in VIDEO_EXTENSIONS:
        return "video"
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        return "single_image"
    raise FrameSelectionError(f"Desteklenmeyen girdi türü: {path}")


# --------------------------------------------------------------------------- #
# Karar
# --------------------------------------------------------------------------- #
@dataclass
class SelectionParams:
    """Seçim eşikleri (CLI bayraklarıyla birebir)."""

    fps: float = 2.0
    max_side: int | None = None
    quality: int = 95
    blur_ratio: float = 0.55
    blur_window: int = 9
    min_sharpness: float = 0.0
    dup_px: float = 2.0
    rotation_min_px: float = 3.0
    focal_ratio: float = 0.8
    # Dönme işaretlemesinin iki şartı (CLI'da bayrak yok, kodla ayarlanır).
    rotation_max_px: float = 0.75
    rotation_rel: float = 0.05

    def as_dict(self) -> dict[str, Any]:
        return {key: value for key, value in self.__dict__.items()}


def _local_sharpness_reference(
    history: Sequence[float],
    current: float,
    upcoming: Sequence[float],
    window: int,
) -> float:
    """Karar verilecek karenin komşuluğundaki keskinlik medyanı.

    Pencere, karenin kendisi + önceki ``window // 2`` + sonraki ``window - 1 - window // 2``
    adaydan oluşur; akışın başında/sonunda eldeki kadar kullanılır. Böylece kamera
    keskin bir cepheden bulanık bir yürüyüşe geçtiğinde eşik yerelle kayar.
    """
    window = max(1, int(window))
    half = window // 2
    previous = list(history)[-half:] if half > 0 else []
    following = list(upcoming)[: max(0, window - 1 - len(previous))]
    values = [value for value in previous if value > 0]
    if current > 0:
        values.append(current)
    values.extend(value for value in following if value > 0)
    if not values:
        return 0.0
    return float(np.median(values))


def _decide_frame(
    index: int,
    draft: _Draft,
    *,
    reference: float,
    params: SelectionParams,
    previous_gray: np.ndarray | None,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Bir aday için kayıt sözlüğü ve (tutulduysa) sonraki karşılaştırma grisi."""
    name = f"{index:06d}.jpg"
    ratio = (draft.sharpness / reference) if reference > 0 else None

    motion: MotionEstimate | None = None
    reason = REASON_OK
    if params.blur_ratio > 0 and reference > 0 and draft.sharpness < params.blur_ratio * reference:
        reason = REASON_BLURRY
    elif params.min_sharpness > 0 and draft.sharpness < params.min_sharpness:
        reason = REASON_BLURRY
    else:
        if previous_gray is not None:
            motion = match_motion(
                previous_gray,
                draft.gray,
                focal_ratio=params.focal_ratio,
                rotation_min_px=params.rotation_min_px,
                rotation_max_px=params.rotation_max_px,
                rotation_rel=params.rotation_rel,
            )
        if motion is not None and motion.motion_px is not None and motion.motion_px < params.dup_px:
            reason = REASON_DUPLICATE
        elif motion is not None and motion.rotation_like:
            reason = REASON_ROTATION

    kept = reason in (REASON_OK, REASON_ROTATION)
    record: dict[str, Any] = {
        "name": name,
        "t": None if draft.t is None else round(float(draft.t), 4),
        "src": draft.src,
        "sharpness": round(float(draft.sharpness), 3),
        "kept": kept,
        "reason": reason,
        "width": int(draft.width),
        "height": int(draft.height),
        "index": index,
        "path": f"frames/{name}" if kept else None,
        "t_basis": draft.t_basis,
        "blur_reference": round(float(reference), 3) if reference > 0 else None,
        "sharpness_ratio": None if ratio is None else round(float(ratio), 4),
        "motion_px": None if motion is None or motion.motion_px is None else round(motion.motion_px, 3),
        "motion_matches": None if motion is None else int(motion.matches),
        "motion_inlier_ratio": None if motion is None else round(float(motion.inlier_ratio), 4),
        "homography_px": None if motion is None or motion.homography_px is None else round(motion.homography_px, 3),
        "rotation_px": None if motion is None or motion.rotation_px is None else round(motion.rotation_px, 3),
        "rotation": bool(motion.rotation_like) if motion is not None else False,
        "low_parallax": bool(motion.low_parallax) if motion is not None else False,
    }
    return record, (draft.gray if kept else None)


# --------------------------------------------------------------------------- #
# Ana akış
# --------------------------------------------------------------------------- #
def select_frames(
    inputs: Sequence[str | Path],
    work: str | Path,
    *,
    params: SelectionParams | None = None,
    clear_existing: bool = True,
    warn: Any = None,
) -> dict[str, Any]:
    """Girdileri işle, ``frames/``, ``frames.json`` ve ``meta.json`` yaz.

    Returns:
        ``{"frames": [frames.json içeriği], "meta": {meta.json içeriği}}``.
    """
    params = params or SelectionParams()
    warn = warn or (lambda message: print(message, file=sys.stderr))
    source_inputs = [Path(item) for item in inputs]
    if not source_inputs:
        raise FrameSelectionError("En az bir girdi (video veya görüntü klasörü) gerekli.")
    if params.fps <= 0:
        raise FrameSelectionError("--fps 0'dan büyük olmalı.")
    if params.blur_window < 1:
        raise FrameSelectionError("--blur-window en az 1 olmalı.")

    for item in source_inputs:
        if not item.exists():
            raise FrameSelectionError(f"Girdi bulunamadı: {item}")

    work_path = Path(work)
    frames_dir = work_path / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    stale = [p for p in frames_dir.iterdir() if p.is_file() and FRAME_NAME_RE.match(p.name)]
    if stale and not clear_existing:
        raise FrameSelectionError(
            f"{frames_dir} içinde {len(stale)} eski kare var; --keep-existing ile durduruldu."
        )
    cleared = 0
    for path in stale:
        path.unlink()
        cleared += 1

    previous_meta = _load_json(work_path / "meta.json")

    sources: list[SourceInfo] = []
    records: list[dict[str, Any]] = []
    history: deque[float] = deque()
    buffer: deque[tuple[int, _Draft]] = deque()
    previous_gray: np.ndarray | None = None
    index = 0
    kept = 0
    blur_rejected = 0
    duplicate_rejected = 0
    rotation_flagged = 0

    def _commit(record: dict[str, Any], draft: _Draft, new_gray: np.ndarray | None) -> None:
        nonlocal previous_gray, kept, blur_rejected, duplicate_rejected, rotation_flagged
        reason = record["reason"]
        if reason in (REASON_OK, REASON_ROTATION):
            (frames_dir / record["name"]).write_bytes(draft.jpeg)
            previous_gray = new_gray
            kept += 1
            if reason == REASON_ROTATION:
                rotation_flagged += 1
        elif reason == REASON_BLURRY:
            blur_rejected += 1
        else:
            duplicate_rejected += 1
        records.append(record)
        history.append(float(draft.sharpness))

    for source_path in source_inputs:
        kind = _classify_input(source_path)
        if kind == "video":
            info = SourceInfo(path=str(source_path), kind="video")
            sources.append(info)
            drafts: Iterable[_Draft] = _iter_video_drafts(
                source_path,
                sample_fps=params.fps,
                max_side=params.max_side,
                quality=params.quality,
                info=info,
            )
        else:
            info = SourceInfo(path=str(source_path), kind="images")
            sources.append(info)
            if kind == "single_image":
                info.images = 1
                drafts = _iter_image_drafts(
                    source_path.parent,
                    sample_fps=params.fps,
                    max_side=params.max_side,
                    quality=params.quality,
                    info=info,
                    warn=warn,
                    files=[source_path],
                )
            else:
                drafts = _iter_image_drafts(
                    source_path,
                    sample_fps=params.fps,
                    max_side=params.max_side,
                    quality=params.quality,
                    info=info,
                    warn=warn,
                )

        for draft in drafts:
            index += 1
            buffer.append((index, draft))
            if len(buffer) > max(1, params.blur_window):
                pending_index, pending = buffer.popleft()
                reference = _local_sharpness_reference(
                    history,
                    pending.sharpness,
                    [queued.sharpness for _, queued in buffer],
                    params.blur_window,
                )
                record, new_gray = _decide_frame(
                    pending_index,
                    pending,
                    reference=reference,
                    params=params,
                    previous_gray=previous_gray,
                )
                _commit(record, pending, new_gray)

    # Akışın sonunda kalan adaylar (pencere kısalmış olarak) karara bağlanır.
    while buffer:
        pending_index, pending = buffer.popleft()
        reference = _local_sharpness_reference(
            history,
            pending.sharpness,
            [queued.sharpness for _, queued in buffer],
            params.blur_window,
        )
        record, new_gray = _decide_frame(
            pending_index,
            pending,
            reference=reference,
            params=params,
            previous_gray=previous_gray,
        )
        _commit(record, pending, new_gray)

    kinds = {source.kind for source in sources}
    source_kind = "video" if kinds == {"video"} else "frames" if kinds == {"images"} else "mixed"

    durations = [source.duration for source in sources]
    known = all(value is not None for value in durations)
    duration = round(float(sum(value for value in durations if value is not None)), 4) if known else None
    native_fps = next((source.native_fps for source in sources if source.native_fps), None)
    t_bases = {record["t_basis"] for record in records}
    t_basis = t_bases.pop() if len(t_bases) == 1 else "mixed"

    gps = None
    webxr = (work_path / "webxr.json").is_file()
    if isinstance(previous_meta, dict):
        if isinstance(previous_meta.get("gps"), list):
            gps = previous_meta["gps"]
        if previous_meta.get("webxr"):
            webxr = True
    for source in sources:
        folder = Path(source.path).parent if source.kind != "video" else None
        if folder is None:
            continue
        candidate_meta = _load_json(folder / "meta.json")
        if isinstance(candidate_meta, dict):
            if gps is None and isinstance(candidate_meta.get("gps"), list):
                gps = candidate_meta["gps"]
            if candidate_meta.get("webxr"):
                webxr = True

    meta: dict[str, Any] = {
        "fps": float(params.fps),
        "duration": None if duration is None else round(duration, 4),
        "source": source_kind,
        "webxr": bool(webxr),
        "gps": gps,
        "native_fps": None if native_fps is None else round(float(native_fps), 6),
        "frames": kept,
        "candidates": len(records),
        "t_basis": t_basis,
        "sources": [source.as_dict() for source in sources],
        "selection": {
            "kept": kept,
            "blur_rejected": blur_rejected,
            "duplicate_rejected": duplicate_rejected,
            "rotation_flagged": rotation_flagged,
            "cleared_previous_frames": cleared,
            "params": params.as_dict(),
        },
        "tool": TOOL_TAG,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if isinstance(previous_meta, dict) and previous_meta.get("tool") != TOOL_TAG:
        meta["input_meta"] = previous_meta

    (work_path / "frames.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (work_path / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return {"frames": records, "meta": meta}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m recon.frames",
        description=(
            "Videolardan/görüntü klasörlerinden COLMAP'e hazır kare seti seçer: "
            "pencerede en keskin kare, bulanık ve neredeyse aynı kareleri eler, "
            "yerinde dönmeyi işaretler (atmaz)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        "-i",
        dest="inputs",
        action="append",
        required=True,
        metavar="YOL",
        help="Video dosyası veya görüntü klasörü (birden çok kez verilebilir).",
    )
    parser.add_argument("--work", "-w", required=True, metavar="KLASÖR", help="Çalışma klasörü.")
    parser.add_argument(
        "--fps",
        type=float,
        default=2.0,
        metavar="N",
        help="Hedef örnekleme hızı (kare/sn). Her 1/N saniyelik pencerede en keskin kare seçilir.",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=None,
        metavar="PX",
        help="Yazılan karelerin uzun kenarı en fazla bu kadar olur (varsayılan: orijinal).",
    )
    parser.add_argument("--quality", type=int, default=95, metavar="Q", help="JPEG kalitesi (1-100).")
    parser.add_argument(
        "--blur-ratio",
        type=float,
        default=0.55,
        metavar="R",
        help="Keskinlik, komşu medyanın bu katından düşükse kare bulanık sayılır (0 = kapalı).",
    )
    parser.add_argument(
        "--blur-window",
        type=int,
        default=9,
        metavar="N",
        help="Bulanıklık medyanının hesaplandığı komşu aday sayısı (tek sayı önerilir).",
    )
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=0.0,
        metavar="S",
        help="Mutlak keskinlik tabanı; altındaki kare bulanık sayılır (0 = kapalı).",
    )
    parser.add_argument(
        "--dup-px",
        type=float,
        default=2.0,
        metavar="PX",
        help="Ortalama yer değiştirme bundan küçükse kare neredeyse aynı sayılır (kamera durmuş).",
    )
    parser.add_argument(
        "--rotation-min-px",
        type=float,
        default=3.0,
        metavar="PX",
        help="Yerinde dönme işaretlemesi için gereken en küçük yer değiştirme.",
    )
    parser.add_argument(
        "--focal-ratio",
        type=float,
        default=0.8,
        metavar="R",
        help="Saf dönme modeli için odak uzaklığı tahmini (odak = R * uzun kenar).",
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="frames/ içinde eski kareler varsa dur (varsayılan: yalnız NNNNNN.jpg dosyalarını siler).",
    )
    parser.add_argument("--json", action="store_true", help="Özeti JSON olarak da yazdır.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    params = SelectionParams(
        fps=args.fps,
        max_side=args.max_side,
        quality=args.quality,
        blur_ratio=args.blur_ratio,
        blur_window=args.blur_window,
        min_sharpness=args.min_sharpness,
        dup_px=args.dup_px,
        rotation_min_px=args.rotation_min_px,
        focal_ratio=args.focal_ratio,
    )
    try:
        result = select_frames(
            args.inputs,
            args.work,
            params=params,
            clear_existing=not args.keep_existing,
        )
    except FrameSelectionError as error:
        print(f"HATA: {error}", file=sys.stderr)
        return 2

    meta = result["meta"]
    selection = meta["selection"]
    print(
        f"Kare seçimi bitti: {selection['kept']}/{meta['candidates']} aday tutuldu "
        f"(bulanık {selection['blur_rejected']}, aynı {selection['duplicate_rejected']}, "
        f"dönme işaretli {selection['rotation_flagged']})."
    )
    print(f"Çıktı: {Path(args.work) / 'frames'} · frames.json · meta.json")
    if args.json:
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
