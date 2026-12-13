#!/usr/bin/env python3
"""COLMAP masks for the videoFEM reconstruction pipeline (PLAN.md §5/A2).

The module turns a work folder of extracted frames into two mask sets that follow
the folder contract of ``recon/PLAN.md`` §4:

``masks/<frame>.png``
    COLMAP mask. ``0`` = ignore, ``255`` = use. Sky and the moving / unstable
    classes (people, vehicles, animals, vegetation, water) are set to ``0``;
    everything else - ground, pavement, facades, neighbouring static scene - is
    kept at ``255``. Keeping the static non-building scene is deliberate: those
    frames tie the camera chain together (PLAN.md §2).

``building_masks/<frame>.png``
    The building only. ``255`` = building (ADE20K ``building``/``house``/``wall``/
    ``skyscraper``). Used later to cut the output model down to the building.

Class sources
-------------
* ``ultralytics`` YOLOv8/YOLO11 segmentation (COCO-80) for the moving objects.
  Instance masks are compact and reliable for people, cars, bikes and animals.
* ``transformers`` SegFormer-B0 fine-tuned on ADE20K-150 for the stuff classes
  (sky, tree, plant, water ...) and for the building mask. Runs on CPU in about
  0.4 s per frame at 512x512 after warm-up.

Both models are optional in the sense that either can be switched off, but if a
configured model cannot be loaded the module raises :class:`ModelUnavailableError`
with an actionable message. It never invents a mask (PLAN.md §5/A2).

Design notes
------------
* The heavy imports (``torch``, ``transformers``, ``ultralytics``) happen inside
  the predictor classes, so the pure geometry/composition helpers - and therefore
  the fast test suite - work without them.
* Masks are produced at the segmentation model resolution (128x128 for a 512 px
  SegFormer input) and nearest-upsampled to the frame size. The mask is dilated
  afterwards anyway, so this does not lose usable information.
* ``np.isin``/``cv2`` only; no GPU required.

CLI
---
``python -m recon.masks --work <work> [--device cpu|cuda]``

See ``python -m recon.masks --help`` for every option.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Final, Iterable, Mapping, Sequence

import numpy as np

try:  # OpenCV is a hard requirement of this module (PNG I/O, resize, dilate).
    import cv2
except ModuleNotFoundError as _exc:  # pragma: no cover - environment guard
    raise ModuleNotFoundError(
        "recon.masks requires opencv (pip install opencv-python-headless)"
    ) from _exc

__all__ = [
    "ADE20K_BUILDING_CLASSES",
    "ADE20K_KILL_CLASSES",
    "ADE20K_REFLECTIVE_CLASSES",
    "COCO_DYNAMIC_CLASSES",
    "DEFAULT_SEGFORMER_MODEL",
    "DEFAULT_YOLO_MODEL",
    "FrameMasks",
    "MaskConfig",
    "MaskError",
    "ModelUnavailableError",
    "AdeSegformerPredictor",
    "UnknownClassError",
    "YoloInstancePredictor",
    "build_parser",
    "build_predictors",
    "config_from_args",
    "compose_masks",
    "dilate_binary",
    "frame_image_names",
    "id2label_from_model",
    "is_image_name",
    "main",
    "mask_filename",
    "normalize_class_name",
    "process_work",
    "read_mask",
    "resize_labels",
    "resolve_class_ids",
    "resolve_device",
    "resolve_models_dir",
    "write_mask",
    "write_overlay",
]

#: SegFormer checkpoint (ADE20K-150, 512x512 input). ~15 MB, CPU friendly.
DEFAULT_SEGFORMER_MODEL: Final = "nvidia/segformer-b0-finetuned-ade-512-512"
#: YOLO instance segmentation checkpoint (COCO-80). ~6.7 MB.
DEFAULT_YOLO_MODEL: Final = "yolov8n-seg.pt"

#: ADE20K classes that carry no stable 3D point: sky, vegetation, water/reflections
#: and everything that can move. ``grass`` is deliberately **not** in this list -
#: PLAN.md §5/A2 keeps ground vegetation that does not move ("çim sabittir").
ADE20K_KILL_CLASSES: Final[tuple[str, ...]] = (
    "sky",
    "tree",  # leaves move in the wind
    "plant",  # potted / hanging plants
    "palm",
    "water",  # specular water surfaces are the worst offenders
    "sea",
    "river",
    "lake",
    "waterfall",
    "swimming pool",
    "fountain",
    "person",
    "car",
    "bus",
    "truck",
    "van",
    "boat",
    "ship",
    "airplane",
    "bicycle",
    "minibike",
)

#: Reflection classes. Off by default (``--mask-windows`` turns them on): window
#: panes reflect a moving sky, but they are also a large part of a facade and
#: killing them removes useful tie points.
ADE20K_REFLECTIVE_CLASSES: Final[tuple[str, ...]] = ("windowpane", "mirror", "glass")

#: ADE20K classes that make up the building mask.
ADE20K_BUILDING_CLASSES: Final[tuple[str, ...]] = ("building", "house", "wall", "skyscraper")

#: COCO-80 classes treated as moving / unstable for the instance masks.
COCO_DYNAMIC_CLASSES: Final[tuple[str, ...]] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "potted plant",  # moves with the wind / gets relocated
)

_IMAGE_SUFFIXES: Final = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
_MASKS_REPORT_NAME: Final = "masks_report.json"


class MaskError(RuntimeError):
    """Base class for recon.masks failures."""


class ModelUnavailableError(MaskError):
    """A segmentation model could not be loaded. Never replaced by a fake mask."""


class UnknownClassError(MaskError, KeyError):
    """A requested class name does not exist in the model's label set."""

    def __str__(self) -> str:  # KeyError.__str__ would add quotes
        return str(self.args[0]) if self.args else "unknown class"


# --------------------------------------------------------------------------- #
# Naming helpers
# --------------------------------------------------------------------------- #
def normalize_class_name(name: Any) -> str:
    """Normalise a class label for matching (``"bed "`` -> ``"bed"``)."""
    return " ".join(str(name).strip().lower().replace("_", " ").split())


def mask_filename(image_name: str) -> str:
    """COLMAP mask file name for a frame: ``000001.jpg`` -> ``000001.jpg.png``."""
    if not str(image_name).strip():
        raise MaskError("image name is empty")
    return f"{image_name}.png"


def is_image_name(name: str) -> bool:
    """True when ``name`` looks like a frame image (suffix-based check)."""
    return Path(str(name)).suffix.lower() in _IMAGE_SUFFIXES


def frame_image_names(frames_dir: str | os.PathLike[str]) -> list[str]:
    """Sorted frame names in ``frames_dir`` (empty list if the dir is missing)."""
    path = Path(frames_dir)
    if not path.is_dir():
        return []
    return sorted(p.name for p in path.iterdir() if p.is_file() and is_image_name(p.name))


# --------------------------------------------------------------------------- #
# Class bookkeeping
# --------------------------------------------------------------------------- #
def id2label_from_model(model: Any) -> dict[int, str]:
    """Extract ``{id: label}`` from a transformers segmentation model config."""
    config = getattr(model, "config", None)
    mapping = getattr(config, "id2label", None)
    if not mapping:
        raise ModelUnavailableError(
            "the segmentation model has no id2label mapping; cannot map class names"
        )
    return {int(k): str(v) for k, v in mapping.items()}


def resolve_class_ids(
    id2label: Mapping[int, str],
    wanted: Iterable[str],
    *,
    allow_missing: bool = False,
) -> dict[str, int]:
    """Map class names to ids. Unknown names raise unless ``allow_missing``.

    Returns ``{requested_name: id}`` using the requested spelling as the key, so
    report output stays readable.
    """
    lookup: dict[str, int] = {}
    for cid, label in sorted(id2label.items()):
        lookup.setdefault(normalize_class_name(label), int(cid))
    resolved: dict[str, int] = {}
    missing: list[str] = []
    for name in wanted:
        key = normalize_class_name(name)
        if not key:
            continue
        if key in lookup:
            resolved[str(name)] = lookup[key]
        elif not allow_missing:
            missing.append(str(name))
    if missing:
        available = ", ".join(sorted(lookup))[:1500]
        raise UnknownClassError(
            "unknown class name(s) "
            + ", ".join(repr(m) for m in missing)
            + f" in the model label set. Available: {available}"
        )
    return resolved


# --------------------------------------------------------------------------- #
# Raster helpers
# --------------------------------------------------------------------------- #
def resize_labels(labels: np.ndarray, image_hw: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize of a label map to ``image_hw`` (h, w)."""
    arr = np.asarray(labels)
    if arr.ndim != 2:
        raise MaskError(f"label map must be 2-D, got shape {arr.shape}")
    height, width = int(image_hw[0]), int(image_hw[1])
    if (height, width) != arr.shape:
        arr = cv2.resize(
            arr.astype(np.int32), (width, height), interpolation=cv2.INTER_NEAREST
        )
    return arr.astype(np.int32, copy=False)


def _as_bool_mask(mask: Any, image_hw: tuple[int, int]) -> np.ndarray:
    """Coerce a mask (bool/uint8/float, any size) to a ``(h, w)`` bool array."""
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise MaskError(f"instance mask must be 2-D, got shape {arr.shape}")
    if arr.dtype == bool:
        out = arr
    else:
        out = arr.astype(np.float32, copy=False) > 0.5
    height, width = int(image_hw[0]), int(image_hw[1])
    if out.shape != (height, width):
        out = (
            cv2.resize(
                out.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
            )
            > 0
        )
    return out


def dilate_binary(mask: np.ndarray, px: int) -> np.ndarray:
    """Grow a boolean region by ``px`` pixels (elliptic kernel); ``px <= 0`` no-op."""
    arr = np.asarray(mask).astype(bool, copy=False)
    if px <= 0:
        return arr.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(px) + 1, 2 * int(px) + 1))
    grown = cv2.dilate(arr.astype(np.uint8), kernel, iterations=1)
    return grown > 0


def write_mask(path: str | os.PathLike[str], mask: np.ndarray) -> Path:
    """Write a COLMAP-style mask: single-channel PNG, values only 0 or 255."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        else:
            raise MaskError(f"mask must be single-channel, got shape {arr.shape}")
    if arr.ndim != 2:
        raise MaskError(f"mask must be 2-D, got shape {arr.shape}")
    if arr.dtype == bool:
        out = np.where(arr, 255, 0).astype(np.uint8)
    else:
        unique = np.unique(arr)
        if not np.all(np.isin(unique, (0, 1, 255))):
            raise MaskError(f"mask values must be 0/255 (bool), got {unique[:10].tolist()}")
        out = np.where(arr > 0, 255, 0).astype(np.uint8)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), out):
        raise MaskError(f"could not write mask image: {target}")
    # cv2.imwrite silently succeeds on some codecs; verify the file is readable
    # and has the expected shape so a broken mask can never reach COLMAP.
    back = cv2.imread(str(target), cv2.IMREAD_UNCHANGED)
    if back is None or back.shape[:2] != out.shape:
        raise MaskError(f"mask written but not readable or wrong size: {target}")
    return target


def read_mask(path: str | os.PathLike[str]) -> np.ndarray:
    """Read a mask PNG as a ``(h, w)`` uint8 array with values 0/255."""
    arr = cv2.imread(str(Path(path)), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise MaskError(f"could not read mask: {path}")
    if arr.ndim == 3:
        arr = arr[..., 0]
    return np.where(arr > 0, 255, 0).astype(np.uint8)


def write_overlay(
    path: str | os.PathLike[str],
    image_bgr: np.ndarray,
    keep: np.ndarray,
    building: np.ndarray | None = None,
) -> Path:
    """Write a QA overlay: killed pixels tinted red, building outline in green."""
    image = np.asarray(image_bgr)
    if image.ndim != 3 or image.shape[2] != 3:
        raise MaskError(f"overlay base image must be BGR 3-channel, got {image.shape}")
    height, width = image.shape[:2]
    out = image.astype(np.float32)
    kill = ~_as_bool_mask(keep, (height, width))
    red = np.array([0.0, 0.0, 255.0], dtype=np.float32)
    out[kill] = out[kill] * 0.35 + red * 0.65
    if building is not None:
        mask = _as_bool_mask(building, (height, width)).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (0, 255.0, 0.0), 2)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), np.clip(out, 0, 255).astype(np.uint8)):
        raise MaskError(f"could not write overlay image: {target}")
    return target


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MaskConfig:
    """Every knob of the masking stage. Frozen so it can be shared safely."""

    seg_model: str = DEFAULT_SEGFORMER_MODEL
    yolo_model: str = DEFAULT_YOLO_MODEL
    device: str = "cpu"
    models_dir: Path = field(default_factory=lambda: resolve_models_dir())
    dilate_px: int = 5
    building_dilate_px: int = 0
    conf: float = 0.25
    iou: float = 0.7
    imgsz: int = 640
    max_instance_pct: float = 0.25
    use_segformer: bool = True
    use_yolo: bool = True
    write_building: bool = True
    mask_windows: bool = False
    min_keep_pct: float = 0.02
    threads: int | None = None
    kill_classes: tuple[str, ...] = ADE20K_KILL_CLASSES
    building_classes: tuple[str, ...] = ADE20K_BUILDING_CLASSES
    dynamic_classes: tuple[str, ...] = COCO_DYNAMIC_CLASSES

    def merged_kill_classes(self) -> tuple[str, ...]:
        """Kill list including the optional reflective classes."""
        extra = ADE20K_REFLECTIVE_CLASSES if self.mask_windows else ()
        merged: list[str] = list(self.kill_classes)
        for name in extra:
            if normalize_class_name(name) not in {normalize_class_name(n) for n in merged}:
                merged.append(name)
        return tuple(merged)

    def as_report(self) -> dict[str, Any]:
        return {
            "seg_model": self.seg_model if self.use_segformer else None,
            "yolo_model": self.yolo_model if self.use_yolo else None,
            "device_requested": self.device,
            "models_dir": str(self.models_dir),
            "dilate_px": self.dilate_px,
            "building_dilate_px": self.building_dilate_px,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "max_instance_pct": self.max_instance_pct,
            "mask_windows": self.mask_windows,
            "min_keep_pct": self.min_keep_pct,
            "kill_classes": list(self.merged_kill_classes()),
            "building_classes": list(self.building_classes),
            "dynamic_classes": list(self.dynamic_classes),
        }


def resolve_models_dir(path: str | os.PathLike[str] | None = None) -> Path:
    """Where model weights live. Overridable by arg or ``VIDEOFEM_MODEL_DIR``."""
    if path is not None and str(path).strip():
        return Path(path).expanduser()
    env = os.environ.get("VIDEOFEM_MODEL_DIR")
    if env and env.strip():
        return Path(env).expanduser()
    return Path.home() / ".cache" / "videofem" / "recon-models"


# --------------------------------------------------------------------------- #
# Mask composition (pure - no model, no I/O)
# --------------------------------------------------------------------------- #
@dataclass
class FrameMasks:
    """Result of :func:`compose_masks` for one frame."""

    keep: np.ndarray  # uint8, 0 = ignore, 255 = use (COLMAP convention)
    building: np.ndarray | None  # uint8, 255 = building
    stats: dict[str, Any]

    @property
    def keep_pct(self) -> float:
        return float(self.stats.get("keep_pct", 0.0))

    @property
    def building_pct(self) -> float:
        return float(self.stats.get("building_pct", 0.0))


def _pct(mask: np.ndarray) -> float:
    total = int(np.asarray(mask).size)
    if total == 0:
        return 0.0
    return round(100.0 * float(np.count_nonzero(mask)) / total, 3)


def compose_masks(
    image_hw: tuple[int, int],
    seg_labels: np.ndarray | None,
    instances: Sequence[tuple[str, np.ndarray]] = (),
    *,
    ade_kill: Mapping[str, int] | None = None,
    ade_building: Mapping[str, int] | None = None,
    dynamic_names: Iterable[str] = COCO_DYNAMIC_CLASSES,
    dilate_px: int = 5,
    building_dilate_px: int = 0,
    write_building: bool = True,
    max_instance_pct: float = 0.25,
) -> FrameMasks:
    """Build the COLMAP mask and the building mask for one frame.

    Parameters
    ----------
    image_hw
        Frame size as ``(height, width)``.
    seg_labels
        ADE20K label map at any resolution (nearest-upsampled here) or ``None``
        when the semantic model is disabled.
    instances
        ``[(coco_class_name, mask[, confidence]), ...]`` from the instance
        segmenter. Instances whose normalised name is not in ``dynamic_names``
        are counted but kept.
    ade_kill, ade_building
        ``{class_name: id}`` maps produced by :func:`resolve_class_ids`.
    max_instance_pct
        Frame fraction (0..1) above which a single *dynamic* instance is ignored.
        YOLOv8n labels the Balçova transformer facade "train" (confidence 0.294)
        over 48.94 % of one frame; unmasked, that single detection erases 83 % of
        the building mask. Across 41 measured frames the split is clean: the
        largest genuine detection is 10.70 %, the false positive 48.94 %, so 25 %
        separates them with 2.3x margin on both sides and keeps the low-confidence
        real detections that a higher ``conf`` would throw away. Set to 1.0 to
        disable. Skipped instances are always reported.
    """
    height, width = int(image_hw[0]), int(image_hw[1])
    if height <= 0 or width <= 0:
        raise MaskError(f"invalid frame size {image_hw!r}")

    kill = np.zeros((height, width), dtype=bool)
    building: np.ndarray | None = None
    killed_by_class: dict[str, float] = {}

    if seg_labels is not None:
        labels = resize_labels(seg_labels, (height, width))
        for name, cid in (ade_kill or {}).items():
            class_kill = labels == int(cid)
            if class_kill.any():
                killed_by_class[normalize_class_name(name)] = _pct(class_kill)
                kill |= class_kill
        if write_building:
            ids = sorted({int(v) for v in (ade_building or {}).values()})
            if ids:
                building = np.isin(labels, ids)

    dynamic_set = {normalize_class_name(n) for n in dynamic_names}
    instance_counts: dict[str, int] = {}
    instance_conf: dict[str, list[float]] = {}
    skipped_large: list[dict[str, Any]] = []
    total_px = float(height * width)
    limit = float(max_instance_pct) if max_instance_pct else 0.0
    for item in instances:
        name, mask = item[0], item[1]
        key = normalize_class_name(name)
        instance_counts[key] = instance_counts.get(key, 0) + 1
        if len(item) > 2 and item[2] is not None:
            instance_conf.setdefault(key, []).append(round(float(item[2]), 3))
        if key not in dynamic_set:
            continue
        binary = _as_bool_mask(mask, (height, width))
        area = float(np.count_nonzero(binary)) / total_px
        if limit and area > limit:
            skipped_large.append({"class": key, "area_pct": round(100.0 * area, 2)})
            continue
        kill |= binary

    kill_dilated = dilate_binary(kill, dilate_px) if dilate_px > 0 else kill
    keep = ~kill_dilated
    keep_u8 = np.where(keep, 255, 0).astype(np.uint8)

    building_u8: np.ndarray | None = None
    if write_building and building is not None:
        if building_dilate_px > 0:
            building = dilate_binary(building, building_dilate_px)
        building_u8 = np.where(building, 255, 0).astype(np.uint8)

    stats: dict[str, Any] = {
        "width": width,
        "height": height,
        "keep_pct": _pct(keep),
        "kill_pct": round(100.0 - _pct(keep), 3),
        "killed_by_ade20k_pct": killed_by_class,
        "instances": instance_counts,
        "instance_conf": instance_conf,
        "skipped_large_instances": skipped_large,
        "dynamic_instances": sum(
            count for name, count in instance_counts.items() if name in dynamic_set
        ),
        "building_pct": _pct(building_u8) if building_u8 is not None else None,
        "building_px": int(np.count_nonzero(building_u8)) if building_u8 is not None else None,
        "dilate_px": int(dilate_px),
    }
    return FrameMasks(keep=keep_u8, building=building_u8, stats=stats)


# --------------------------------------------------------------------------- #
# Model predictors
# --------------------------------------------------------------------------- #
def _torch():
    """Import torch lazily with an actionable error."""
    try:
        import torch

        return torch
    except Exception as exc:  # pragma: no cover - environment guard
        raise ModelUnavailableError(
            "PyTorch is required for the segmentation models but could not be imported: "
            f"{exc}. Install it into the project venv (.venv/bin/python -m pip install torch)."
        ) from exc


def resolve_device(requested: str) -> tuple[str, str | None]:
    """Return ``(device_used, warning)``; never silently ignores a CUDA request."""
    want = (requested or "cpu").strip().lower()
    if want not in {"cpu", "cuda"}:
        raise MaskError(f"unsupported device {requested!r} (expected 'cpu' or 'cuda')")
    if want == "cpu":
        return "cpu", None
    torch = _torch()
    if torch.cuda.is_available():
        return "cuda", None
    return "cpu", "CUDA requested but not available; fell back to CPU"


def _is_cached_hf(model_id: str, models_dir: Path) -> bool:
    """Rough check whether a HF snapshot is already on disk."""
    slug = "models--" + model_id.replace("/", "--")
    return (models_dir / "hf" / slug).is_dir()


class AdeSegformerPredictor:
    """ADE20K-150 semantic segmentation with SegFormer-B0 on CPU/CUDA."""

    def __init__(
        self,
        model_id: str = DEFAULT_SEGFORMER_MODEL,
        *,
        models_dir: Path | None = None,
        device: str = "cpu",
        threads: int | None = None,
        offline: bool = False,
    ) -> None:
        self.model_id = model_id
        self.models_dir = Path(models_dir) if models_dir else resolve_models_dir()
        self.device, self.device_warning = resolve_device(device)
        self.offline = bool(offline)
        torch = _torch()
        if threads:
            torch.set_num_threads(int(threads))
        self._torch = torch
        self.processor, self.model = self._load()

    def _load(self) -> tuple[Any, Any]:
        try:
            from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        except Exception as exc:  # pragma: no cover - environment guard
            raise ModelUnavailableError(
                "the 'transformers' package is required for the ADE20K model: "
                f"{exc}. Install it into the project venv."
            ) from exc

        cache_dir = self.models_dir / "hf"
        cache_dir.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {
            "cache_dir": str(cache_dir),
            "local_files_only": self.offline,
        }
        if self.offline and not _is_cached_hf(self.model_id, self.models_dir):
            raise ModelUnavailableError(
                f"--offline was requested but {self.model_id!r} is not cached under "
                f"{cache_dir}. Run once with network access, or pre-populate the cache."
            )
        try:
            processor = SegformerImageProcessor.from_pretrained(self.model_id, **kwargs)
            model = SegformerForSemanticSegmentation.from_pretrained(self.model_id, **kwargs)
        except Exception as exc:
            raise ModelUnavailableError(
                f"could not load the ADE20K segmentation model {self.model_id!r}: "
                f"{type(exc).__name__}: {exc}\n"
                f"  cache: {cache_dir}\n"
                "  check the network / Hugging Face reachability; "
                "an already downloaded model works with --offline.\n"
                "  If the error mentions xet or 'I/O error: File exists', retry once with "
                "HF_HUB_DISABLE_XET=1 in the environment.\n"
                "  No mask is produced from a missing model (PLAN.md §5/A2)."
            ) from exc
        if getattr(processor, "do_reduce_labels", False):
            # Only affects ground-truth label preparation, never the prediction
            # argmax, but record it so the report is not misleading.
            print(
                "recon.masks: processor has do_reduce_labels=True (prediction argmax "
                "still maps to config.id2label)",
                file=sys.stderr,
            )
        model.to(self.device).eval()
        self.id2label = id2label_from_model(model)
        return processor, model

    def __call__(self, image_rgb: np.ndarray) -> np.ndarray:
        """Predict an ADE20K label map ``(h/4, w/4)`` for an RGB frame."""
        torch = self._torch
        with torch.inference_mode():
            inputs = self.processor(images=image_rgb, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            logits = self.model(**inputs).logits
            labels = logits.argmax(dim=1)[0].to("cpu").numpy().astype(np.uint8)
        return labels


class YoloInstancePredictor:
    """COCO-80 instance segmentation with a YOLO segmentation checkpoint."""

    def __init__(
        self,
        weights: str = DEFAULT_YOLO_MODEL,
        *,
        models_dir: Path | None = None,
        device: str = "cpu",
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 640,
        offline: bool = False,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir else resolve_models_dir()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.device, self.device_warning = resolve_device(device)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.weights = self._resolve_weights(weights)
        if offline and not Path(self.weights).is_file():
            raise ModelUnavailableError(
                f"--offline was requested but the YOLO checkpoint {self.weights!r} is missing. "
                "Copy it there or run once with network access."
            )
        # Keep ultralytics settings inside the model cache, not in ~/.config.
        os.environ.setdefault("YOLO_CONFIG_DIR", str(self.models_dir / "ultralytics"))
        try:
            from ultralytics import YOLO
        except Exception as exc:  # pragma: no cover - environment guard
            raise ModelUnavailableError(
                f"the 'ultralytics' package is required for instance masks: {exc}. "
                "Install it into the project venv."
            ) from exc
        try:
            self.model = YOLO(str(self.weights))
        except Exception as exc:
            raise ModelUnavailableError(
                f"could not load the YOLO checkpoint {self.weights!r}: "
                f"{type(exc).__name__}: {exc}\n"
                "  check the network reachability of the weights download."
            ) from exc
        self.names: dict[int, str] = {
            int(k): normalize_class_name(v) for k, v in (self.model.names or {}).items()
        }

    def _resolve_weights(self, weights: str) -> Path:
        """Keep bare checkpoint names inside ``models_dir``."""
        path = Path(weights).expanduser()
        if path.is_absolute() or path.parent != Path("."):
            return path
        return self.models_dir / path.name

    def __call__(self, image_bgr: np.ndarray) -> list[tuple[str, np.ndarray, float | None]]:
        """Return ``[(coco_class_name, full_res_bool_mask, confidence), ...]`` above ``conf``."""
        results = self.model.predict(
            image_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            retina_masks=True,
            verbose=False,
        )
        out: list[tuple[str, np.ndarray]] = []
        if not results:
            return out
        result = results[0]
        masks = getattr(result, "masks", None)
        if masks is None or masks.data is None or len(masks.data) == 0:
            return out
        classes = result.boxes.cls.tolist() if result.boxes is not None else []
        confidences = result.boxes.conf.tolist() if result.boxes is not None else []
        data = masks.data.to("cpu").numpy()
        for index, mask in enumerate(data):
            class_id = int(classes[index]) if index < len(classes) else -1
            name = self.names.get(class_id, str(class_id))
            confidence = float(confidences[index]) if index < len(confidences) else None
            out.append((name, np.asarray(mask, dtype=np.float32) > 0.5, confidence))
        return out


# --------------------------------------------------------------------------- #
# Work-folder driver
# --------------------------------------------------------------------------- #
def _default_log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def build_predictors(
    config: MaskConfig, *, offline: bool = False
) -> tuple[Any | None, Any | None, dict[str, Any]]:
    """Create the semantic and instance predictors for ``config``."""
    info: dict[str, Any] = {"warnings": [], "device_used": "cpu"}
    seg = None
    inst = None
    if config.use_segformer:
        seg = AdeSegformerPredictor(
            config.seg_model,
            models_dir=config.models_dir,
            device=config.device,
            threads=config.threads,
            offline=offline,
        )
        info["device_used"] = seg.device
        if seg.device_warning:
            info["warnings"].append(seg.device_warning)
        info["id2label_count"] = len(seg.id2label)
        info["ade_kill"] = resolve_class_ids(
            seg.id2label, config.merged_kill_classes(), allow_missing=True
        )
        info["ade_building"] = resolve_class_ids(
            seg.id2label, config.building_classes, allow_missing=True
        )
        missing_kill = [
            name
            for name in config.merged_kill_classes()
            if normalize_class_name(name) not in {normalize_class_name(k) for k in info["ade_kill"]}
        ]
        if missing_kill:
            info["warnings"].append(
                "ADE20K classes not present in the model label set: " + ", ".join(missing_kill)
            )
    if config.use_yolo:
        inst = YoloInstancePredictor(
            config.yolo_model,
            models_dir=config.models_dir,
            device=config.device,
            conf=config.conf,
            iou=config.iou,
            imgsz=config.imgsz,
            offline=offline,
        )
        if inst.device_warning:
            info["warnings"].append(inst.device_warning)
        info["coco_classes"] = len(inst.names)
    return seg, inst, info


def process_work(
    work: str | os.PathLike[str],
    config: MaskConfig | None = None,
    *,
    frames_subdir: str = "frames",
    masks_subdir: str = "masks",
    building_subdir: str = "building_masks",
    overlay_subdir: str | None = None,
    report_path: str | os.PathLike[str] | None = None,
    limit: int | None = None,
    device: str | None = None,
    offline: bool = False,
    seg_predictor: Callable[[np.ndarray], np.ndarray] | None = None,
    inst_predictor: Callable[[np.ndarray], Sequence[tuple[str, np.ndarray]]] | None = None,
    ade_kill_ids: Mapping[str, int] | None = None,
    ade_building_ids: Mapping[str, int] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the masking stage over ``<work>/frames``.

    ``seg_predictor``/``inst_predictor`` inject stub predictors and
    ``ade_kill_ids``/``ade_building_ids`` the matching ``{class_name: id}`` maps;
    the fast test suite uses that to exercise the whole work-folder flow without
    downloading a model. When omitted, the real models are loaded from ``config``.
    Returns the report dict that is also written to ``masks_report.json``.
    """
    emit = log or _default_log
    cfg = replace(config, device=device) if device else (config or MaskConfig())
    work_path = Path(work).expanduser().resolve()
    frames_dir = work_path / frames_subdir
    masks_dir = work_path / masks_subdir
    building_dir = work_path / building_subdir
    overlay_dir = work_path / overlay_subdir if overlay_subdir else None
    report_target = Path(report_path) if report_path else work_path / _MASKS_REPORT_NAME

    names = frame_image_names(frames_dir)
    if not frames_dir.is_dir():
        raise MaskError(f"frames directory does not exist: {frames_dir}")
    if not names:
        raise MaskError(f"no frame images found in {frames_dir}")
    if limit is not None and int(limit) > 0:
        names = names[: int(limit)]

    masks_dir.mkdir(parents=True, exist_ok=True)
    if cfg.write_building:
        building_dir.mkdir(parents=True, exist_ok=True)
    if overlay_dir is not None:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    info: dict[str, Any] = {"warnings": [], "device_used": "cpu"}
    if seg_predictor is None or (inst_predictor is None and cfg.use_yolo):
        need_seg = seg_predictor is None and cfg.use_segformer
        need_inst = inst_predictor is None and cfg.use_yolo
        real_seg = real_inst = None
        real_info: dict[str, Any] = {}
        if need_seg or need_inst:
            real_seg, real_inst, real_info = build_predictors(
                replace(cfg, use_segformer=need_seg, use_yolo=need_inst), offline=offline
            )
            info.update(real_info)
        seg_predictor = seg_predictor or real_seg
        inst_predictor = inst_predictor or real_inst
    if seg_predictor is not None and ade_kill_ids is None and "ade_kill" not in info:
        raise MaskError(
            "a semantic predictor was injected but no ADE20K class ids were given; "
            "pass ade_kill_ids/ade_building_ids or use the real models"
        )
    if ade_kill_ids is not None:
        info["ade_kill"] = {str(k): int(v) for k, v in ade_kill_ids.items()}
    if ade_building_ids is not None:
        info["ade_building"] = {str(k): int(v) for k, v in ade_building_ids.items()}
    ade_kill: Mapping[str, int] = info.get("ade_kill", {}) or {}
    ade_building: Mapping[str, int] = info.get("ade_building", {}) or {}
    if cfg.use_segformer and seg_predictor is not None and not ade_kill:
        info.setdefault("warnings", []).append(
            "no ADE20K kill class resolved; the COLMAP mask keeps the whole frame"
        )

    per_frame: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    wrote_masks = 0
    wrote_building = 0
    for index, name in enumerate(names, start=1):
        frame_path = frames_dir / name
        frame_started = time.time()
        image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if image is None:
            errors.append({"name": name, "error": "unreadable image"})
            emit(f"[masks] {index}/{len(names)} {name}: ERROR unreadable")
            continue
        height, width = image.shape[:2]
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        try:
            seg_labels = seg_predictor(image_rgb) if seg_predictor is not None else None
            instances = inst_predictor(image) if inst_predictor is not None else []
            frame_masks = compose_masks(
                (height, width),
                seg_labels,
                instances,
                ade_kill=ade_kill,
                ade_building=ade_building,
                dynamic_names=cfg.dynamic_classes,
                dilate_px=cfg.dilate_px,
                building_dilate_px=cfg.building_dilate_px,
                write_building=cfg.write_building,
                max_instance_pct=cfg.max_instance_pct,
            )
            mask_path = masks_dir / mask_filename(name)
            write_mask(mask_path, frame_masks.keep)
            wrote_masks += 1
            building_path = None
            if frame_masks.building is not None:
                building_path = building_dir / mask_filename(name)
                write_mask(building_path, frame_masks.building)
                wrote_building += 1
            if overlay_dir is not None:
                write_overlay(overlay_dir / f"{name}.png", image, frame_masks.keep, frame_masks.building)
        except MaskError as exc:
            errors.append({"name": name, "error": str(exc)})
            emit(f"[masks] {index}/{len(names)} {name}: ERROR {exc}")
            continue

        stats = dict(frame_masks.stats)
        stats["name"] = name
        stats["mask"] = mask_filename(name)
        stats["building_mask"] = mask_filename(name) if frame_masks.building is not None else None
        stats["elapsed_s"] = round(time.time() - frame_started, 3)
        flags: list[str] = []
        if stats["keep_pct"] < 100.0 * cfg.min_keep_pct:
            flags.append("low_keep")
        if cfg.write_building and not stats.get("building_px"):
            flags.append("no_building")
        if stats.get("skipped_large_instances"):
            flags.append("large_instance_skipped")
        stats["flags"] = flags
        per_frame.append(stats)
        emit(
            f"[masks] {index}/{len(names)} {name}: keep {stats['keep_pct']:.1f}%"
            + (f", building {stats['building_pct']:.1f}%" if stats.get("building_pct") is not None else "")
            + (f" [{','.join(flags)}]" if flags else "")
        )

    elapsed = time.time() - started
    keep_values = [f["keep_pct"] for f in per_frame]
    building_values = [f["building_pct"] for f in per_frame if f.get("building_pct") is not None]
    report: dict[str, Any] = {
        "work": str(work_path),
        "frames_dir": str(frames_dir),
        "masks_dir": str(masks_dir),
        "building_masks_dir": str(building_dir) if cfg.write_building else None,
        "overlay_dir": str(overlay_dir) if overlay_dir else None,
        "config": cfg.as_report(),
        "device_used": info.get("device_used", "cpu"),
        "warnings": list(dict.fromkeys(info.get("warnings") or [])),
        "ade_kill_ids": {str(k): int(v) for k, v in ade_kill.items()},
        "ade_building_ids": {str(k): int(v) for k, v in ade_building.items()},
        "requested": len(names),
        "written_masks": wrote_masks,
        "written_building_masks": wrote_building,
        "failed": len(errors),
        "errors": errors,
        "elapsed_s": round(elapsed, 2),
        "per_frame": per_frame,
        "totals": {
            "keep_pct_mean": round(float(np.mean(keep_values)), 3) if keep_values else None,
            "keep_pct_min": round(float(np.min(keep_values)), 3) if keep_values else None,
            "keep_pct_max": round(float(np.max(keep_values)), 3) if keep_values else None,
            "building_pct_mean": round(float(np.mean(building_values)), 3) if building_values else None,
            "frames_with_building": len(building_values),
            "frames_without_building": sum(1 for f in per_frame if f.get("building_px") == 0),
            "frames_low_keep": sum(1 for f in per_frame if "low_keep" in f.get("flags", [])),
            "frame_elapsed_s_mean": round(float(np.mean([f["elapsed_s"] for f in per_frame])), 3)
            if per_frame
            else None,
        },
    }
    report_target.parent.mkdir(parents=True, exist_ok=True)
    report_target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(
        f"[masks] {wrote_masks}/{len(names)} masks, {wrote_building} building masks, "
        f"{len(errors)} errors, {elapsed:.1f}s -> {report_target}"
    )
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in str(value).split(",") if part.strip())


def _as_tuple(value: Any) -> tuple[str, ...]:
    """Accept an already-parsed sequence or a raw comma list."""
    if value is None:
        return ()
    if isinstance(value, str):
        return _csv(value)
    return tuple(str(item).strip() for item in value if str(item).strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m recon.masks",
        description=(
            "videoFEM masking stage: writes COLMAP masks (masks/) and building masks "
            "(building_masks/) for every frame of a work folder (PLAN.md §5/A2)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--work", required=False, help="work folder (PLAN.md §4 contract)")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--dilate", type=int, default=5, help="mask dilation in pixels")
    parser.add_argument("--building-dilate", type=int, default=0)
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="YOLO confidence threshold (kept low for recall; the size guard below "
        "removes the measured false positive)",
    )
    parser.add_argument(
        "--max-instance-pct",
        type=float,
        default=25.0,
        help="ignore a single dynamic instance larger than this frame percentage "
        "(measured: false positive 48.9%%, largest genuine detection 10.7%%; 100 disables)",
    )
    parser.add_argument("--iou", type=float, default=0.7, help="YOLO NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference size")
    parser.add_argument("--seg-model", default=DEFAULT_SEGFORMER_MODEL)
    parser.add_argument("--yolo-model", default=DEFAULT_YOLO_MODEL)
    parser.add_argument("--models-dir", default=None, help="model cache (default ~/.cache/videofem/recon-models)")
    parser.add_argument("--no-segformer", action="store_true", help="disable the ADE20K model")
    parser.add_argument("--no-yolo", action="store_true", help="disable instance segmentation")
    parser.add_argument("--no-building", action="store_true", help="skip building_masks/")
    parser.add_argument("--mask-windows", action="store_true", help="also mask windowpane/mirror/glass")
    parser.add_argument("--kill-extra", type=_csv, default=(), help="extra ADE20K classes to set to 0")
    parser.add_argument("--kill-replace", type=_csv, default=(), help="replace the default ADE20K kill list")
    parser.add_argument("--building-classes", type=_csv, default=(), help="override building classes")
    parser.add_argument("--dynamic-classes", type=_csv, default=(), help="override COCO dynamic classes")
    parser.add_argument("--frames-dir", default="frames")
    parser.add_argument("--masks-dir", default="masks")
    parser.add_argument("--building-dir", default="building_masks")
    parser.add_argument("--overlay-dir", default=None, help="write QA overlays here (relative to work)")
    parser.add_argument("--report", default=None, help="report path (default <work>/masks_report.json)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N frames")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads (default 8)")
    parser.add_argument("--min-keep-pct", type=float, default=2.0, help="flag frames kept below this percent")
    parser.add_argument("--offline", action="store_true", help="never download; require cached weights")
    parser.add_argument("--dry-run", action="store_true", help="validate inputs, load no model")
    parser.add_argument(
        "--list-classes",
        action="store_true",
        help="print the kill/building/dynamic class lists and exit (no model needed)",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> MaskConfig:
    """Translate parsed CLI arguments into a :class:`MaskConfig`."""
    kill_replace = _as_tuple(args.kill_replace)
    kill = kill_replace if kill_replace else tuple(ADE20K_KILL_CLASSES)
    kill = kill + _as_tuple(args.kill_extra)
    building = _as_tuple(args.building_classes) or tuple(ADE20K_BUILDING_CLASSES)
    dynamic = _as_tuple(args.dynamic_classes) or tuple(COCO_DYNAMIC_CLASSES)
    threads = args.threads if args.threads is not None else min(8, os.cpu_count() or 1)
    return MaskConfig(
        seg_model=args.seg_model,
        yolo_model=args.yolo_model,
        device=args.device,
        models_dir=resolve_models_dir(args.models_dir),
        dilate_px=int(args.dilate),
        building_dilate_px=int(args.building_dilate),
        conf=float(args.conf),
        iou=float(args.iou),
        imgsz=int(args.imgsz),
        max_instance_pct=float(args.max_instance_pct) / 100.0,
        use_segformer=not args.no_segformer,
        use_yolo=not args.no_yolo,
        write_building=not args.no_building,
        mask_windows=bool(args.mask_windows),
        min_keep_pct=float(args.min_keep_pct) / 100.0,
        threads=int(threads) if threads else None,
        kill_classes=kill,
        building_classes=building,
        dynamic_classes=dynamic,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success, 1 when frames failed."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_classes:
        print(json.dumps(
            {
                "ade20k_kill": list(ADE20K_KILL_CLASSES),
                "ade20k_reflective_optional": list(ADE20K_REFLECTIVE_CLASSES),
                "ade20k_building": list(ADE20K_BUILDING_CLASSES),
                "coco_dynamic": list(COCO_DYNAMIC_CLASSES),
                "segformer_model": DEFAULT_SEGFORMER_MODEL,
                "yolo_model": DEFAULT_YOLO_MODEL,
            },
            ensure_ascii=False,
            indent=2,
        ))
        return 0

    if not args.work:
        parser.error("--work is required (or use --list-classes)")

    config = config_from_args(args)
    work_path = Path(args.work).expanduser().resolve()
    frames_dir = work_path / args.frames_dir
    names = frame_image_names(frames_dir)
    if not args.dry_run:
        try:
            report = process_work(
                work_path,
                config,
                frames_subdir=args.frames_dir,
                masks_subdir=args.masks_dir,
                building_subdir=args.building_dir,
                overlay_subdir=args.overlay_dir,
                report_path=args.report,
                limit=args.limit,
                offline=args.offline,
            )
        except MaskError as exc:
            print(f"recon.masks: {exc}", file=sys.stderr)
            return 2
        return 1 if report.get("failed") else 0

    # --dry-run: report what would happen without touching a model.
    plan = {
        "work": str(work_path),
        "frames_dir": str(frames_dir),
        "frames_dir_exists": frames_dir.is_dir(),
        "frames_found": len(names),
        "frames_used": len(names[: int(args.limit)]) if args.limit else len(names),
        "sample": names[:5],
        "would_write": {
            "masks": str(work_path / args.masks_dir),
            "building_masks": None if args.no_building else str(work_path / args.building_dir),
            "report": str(Path(args.report) if args.report else work_path / _MASKS_REPORT_NAME),
        },
        "config": config.as_report(),
        "cached_models": {
            "segformer": _is_cached_hf(config.seg_model, config.models_dir),
            "yolo": (config.models_dir / Path(config.yolo_model).name).is_file(),
        },
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0 if names else 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
