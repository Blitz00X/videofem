"""Automatic AI/GPU video-to-measurement-graph pipeline for VideoFEM.

Extracts video frames via ``ffmpeg``, runs multi-frame object detection &
tracking (YOLOv8 + ByteTrack), estimates relative metric depth per bounding box
(Depth Anything V2), builds depth-corrected pairwise size ratios, selects a
conservative known-object prior anchor if no custom anchor is supplied, and
solves the global Temporal Measurement Graph via
``scale.measurement_graph.solve_measurement_graph_payload``.

Public API:
  - ``check_pipeline_capabilities()``
  - ``extract_frames(video_path, out_dir, fps=2.0, max_frames=40)``
  - ``YoloByteTrackDetector``
  - ``DepthAnythingEstimator``
  - ``build_observations_from_frame_tracks(frame_records, max_pairs_per_frame=12)``
  - ``detect_known_anchors(nodes)``
  - ``analyze_video(video_path, ...)``
"""

from __future__ import annotations

import argparse
import importlib
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from scale.measurement_graph import (
    compute_depth_corrected_ratio,
    solve_measurement_graph_payload,
)

COCO_TR_LABELS: dict[str, str] = {
    "cell phone": "Cep Telefonu",
    "bottle": "Şişe",
    "chair": "Sandalye",
    "dining table": "Masa",
    "laptop": "Dizüstü Bilgisayar",
    "book": "Kitap",
    "cup": "Bardak",
    "tv": "Ekran",
    "keyboard": "Klavye",
    "backpack": "Çanta",
    "door": "Kapı",
    "window": "Pencere",
    "person": "Kişi",
    "couch": "Koltuk",
    "bed": "Yatak",
    "potted plant": "Saksı Bitkisi",
    "clock": "Saat",
    "vase": "Vazo",
    "mouse": "Fare",
    "remote": "Kumanda",
    "suitcase": "Bavul",
    "handbag": "El Çantası",
    "bench": "Bank",
    "refrigerator": "Buzdolabı",
    "microwave": "Mikrodalga",
    "oven": "Fırın",
    "sink": "Lavabo",
    "bowl": "Kase",
    "bicycle": "Bisiklet",
    "car": "Araba",
    "bus": "Otobüs",
    "truck": "Kamyon",
    "traffic light": "Trafik Lambası",
    "fire hydrant": "Yangın Musluğu",
    "stop sign": "Dur Levhası",
    "umbrella": "Şemsiye",
    "tie": "Kravat",
    "skateboard": "Kaykay",
    "surfboard": "Sörf Tahtası",
    "wine glass": "Kadeh",
    "fork": "Çatal",
    "knife": "Bıçak",
    "spoon": "Kaşık",
    "toilet": "Tuvalet",
    "toaster": "Tost Makinesi",
    "hair drier": "Saç Kurutma Makinesi",
    "toothbrush": "Diş Fırçası",
    "scissors": "Makas",
}

KNOWN_ANCHOR_PRIORS: dict[str, dict[str, float]] = {
    "cell phone": {"length_cm": 15.0, "uncertainty_pct": 8.0},
    "keyboard": {"length_cm": 43.0, "uncertainty_pct": 10.0},
    "laptop": {"length_cm": 33.0, "uncertainty_pct": 12.0},
    "bottle": {"length_cm": 22.0, "uncertainty_pct": 15.0},
    "book": {"length_cm": 21.0, "uncertainty_pct": 15.0},
    "chair": {"length_cm": 46.0, "uncertainty_pct": 15.0},
}

_PIP_PACKAGE_NAMES: dict[str, str] = {
    "torch": "torch",
    "ultralytics": "ultralytics",
    "transformers": "transformers",
    "pil": "pillow",
    "numpy": "numpy",
}


def translate_label_tr(class_name: str) -> str:
    """Translate a COCO class name to a clean Turkish display label."""
    key = (class_name or "").strip().lower()
    if not key:
        return "Nesne"
    if key in COCO_TR_LABELS:
        return COCO_TR_LABELS[key]
    return key.replace("_", " ").title()


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return slug or "obj"


def _probe_module(module_name: str) -> tuple[bool, Any | None, str | None]:
    try:
        mod = importlib.import_module(module_name)
        version = getattr(mod, "__version__", None)
        return True, mod, str(version) if version is not None else None
    except Exception:
        return False, None, None


def _build_install_hint(missing: list[str]) -> str:
    if not missing:
        return ""
    parts: list[str] = []
    pip_pkgs = [_PIP_PACKAGE_NAMES[m] for m in missing if m in _PIP_PACKAGE_NAMES]
    if pip_pkgs:
        parts.append(f"pip install {' '.join(pip_pkgs)}")
    if "ffmpeg" in missing:
        parts.append("sudo apt-get install -y ffmpeg")
    return " && ".join(parts)


def check_pipeline_capabilities() -> dict[str, Any]:
    """Check availability of ffmpeg, PyTorch/CUDA, Ultralytics, Transformers, PIL, and NumPy."""
    ffmpeg_path = shutil.which("ffmpeg")
    has_ffmpeg = ffmpeg_path is not None

    has_torch, torch_mod, torch_ver = _probe_module("torch")
    cuda_available = False
    gpu_name: str | None = None
    if has_torch and torch_mod is not None:
        try:
            cuda_available = bool(torch_mod.cuda.is_available())
            if cuda_available:
                gpu_name = str(torch_mod.cuda.get_device_name(0))
        except Exception:
            cuda_available = False
            gpu_name = None

    has_ultralytics, _, ultra_ver = _probe_module("ultralytics")
    has_transformers, _, trans_ver = _probe_module("transformers")
    has_pil, _, pil_ver = _probe_module("PIL")
    has_numpy, _, numpy_ver = _probe_module("numpy")

    components: dict[str, dict[str, Any]] = {
        "ffmpeg": {
            "available": has_ffmpeg,
            "path": ffmpeg_path,
        },
        "torch": {
            "available": has_torch,
            "version": torch_ver,
            "cuda_available": cuda_available,
            "gpu_name": gpu_name,
        },
        "ultralytics": {
            "available": has_ultralytics,
            "version": ultra_ver,
        },
        "transformers": {
            "available": has_transformers,
            "version": trans_ver,
        },
        "pil": {
            "available": has_pil,
            "version": pil_ver,
        },
        "numpy": {
            "available": has_numpy,
            "version": numpy_ver,
        },
    }

    missing: list[str] = [
        name for name, info in components.items() if not info["available"]
    ]
    device = "cuda" if cuda_available else "cpu"
    ready = len(missing) == 0
    install_hint = _build_install_hint(missing)

    return {
        "ready": ready,
        "device": device,
        "gpu_name": gpu_name,
        "components": components,
        "missing": missing,
        "install_hint": install_hint,
    }


def _read_image_size(path: Path) -> tuple[int, int]:
    """Read (width, height) of an image using PIL, with minimal JPEG fallback."""
    try:
        from PIL import Image

        with Image.open(path) as img:
            w, h = img.size
            return int(w), int(h)
    except Exception:
        pass

    # Minimal JPEG SOF0/SOF2 parser fallback when PIL is unavailable
    data = path.read_bytes()
    if len(data) >= 4 and data[:2] == b"\xff\xd8":
        i = 2
        n = len(data)
        while i + 4 < n:
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                if i + 9 < n:
                    height = int.from_bytes(data[i + 5 : i + 7], "big")
                    width = int.from_bytes(data[i + 7 : i + 9], "big")
                    return width, height
                break
            if marker == 0xD9:
                break
            if i + 3 >= n:
                break
            seg_len = int.from_bytes(data[i + 2 : i + 4], "big")
            if seg_len < 2:
                break
            i += 2 + seg_len
    return 0, 0


def extract_frames(
    video_path: str,
    out_dir: str,
    fps: float = 2.0,
    max_frames: int = 40,
) -> list[dict[str, Any]]:
    """Extract scaled JPEG frames from a video using ``ffmpeg`` without OpenCV."""
    if not video_path or not isinstance(video_path, str):
        raise ValueError("Geçerli bir 'video_path' verilmelidir.")
    src = Path(video_path)
    if not src.is_file():
        raise FileNotFoundError(f"Video dosyası bulunamadı: {video_path}")
    if fps <= 0:
        raise ValueError("'fps' değeri 0'dan büyük olmalıdır.")
    if max_frames < 1:
        raise ValueError("'max_frames' değeri en az 1 olmalıdır.")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "Video karelerini çıkarmak için 'ffmpeg' gerekli ancak sistemde bulunamadı. "
            "Kurulum: sudo apt-get install -y ffmpeg"
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pattern = str(out_path / "frame_%04d.jpg")

    vf_filter = f"fps={fps},scale='min(960,iw)':-2"
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vf",
        vf_filter,
        "-frames:v",
        str(int(max_frames)),
        "-q:v",
        "2",
        pattern,
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"ffmpeg kare çıkarma başarısız oldu: {err_msg}")

    frame_files = sorted(out_path.glob("frame_*.jpg"))
    frames: list[dict[str, Any]] = []
    for idx, fpath in enumerate(frame_files):
        width, height = _read_image_size(fpath)
        frames.append(
            {
                "frame_index": idx,
                "timestamp_s": round(idx / float(fps), 4),
                "path": str(fpath.resolve()),
                "width": width,
                "height": height,
            }
        )
    return frames


class YoloByteTrackDetector:
    """Lazy-loaded YOLOv8 + ByteTrack multi-frame object detector/tracker."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        device: str | None = None,
        conf_threshold: float = 0.25,
        tracker: str = "bytetrack.yaml",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.conf_threshold = float(conf_threshold)
        self.tracker = tracker
        self._model: Any | None = None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model

        has_ultralytics, ultra_mod, _ = _probe_module("ultralytics")
        has_torch, torch_mod, _ = _probe_module("torch")
        missing: list[str] = []
        if not has_torch:
            missing.append("torch")
        if not has_ultralytics:
            missing.append("ultralytics")
        if missing:
            raise RuntimeError(
                f"Nesne tespiti için eksik paketler: {', '.join(missing)}. "
                f"Kurulum komutu: {_build_install_hint(missing)}"
            )

        if self.device is None and torch_mod is not None:
            self.device = "cuda" if torch_mod.cuda.is_available() else "cpu"

        self._model = ultra_mod.YOLO(self.model_name)
        return self._model

    def detect_frame(self, frame_path: str) -> list[dict[str, Any]]:
        """Run YOLO + ByteTrack on one frame and return normalized detection dicts."""
        model = self._ensure_loaded()
        results = model.track(
            frame_path,
            persist=True,
            tracker=self.tracker,
            verbose=False,
            device=self.device or "cpu",
            conf=self.conf_threshold,
        )
        if not results:
            return []

        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        names = getattr(res, "names", None) or getattr(model, "names", {}) or {}
        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        ids_tensor = getattr(boxes, "id", None)
        id_list = ids_tensor.int().cpu().tolist() if ids_tensor is not None else [None] * len(xyxy_list)

        detections: list[dict[str, Any]] = []
        for idx, (coords, conf, cls_idx, raw_id) in enumerate(
            zip(xyxy_list, conf_list, cls_list, id_list)
        ):
            x1, y1, x2, y2 = [float(c) for c in coords]
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            pixel_size = max(w, h)
            if pixel_size <= 1.0:
                continue

            cls_int = int(cls_idx)
            if isinstance(names, dict):
                class_name = str(names.get(cls_int, f"class_{cls_int}"))
            elif isinstance(names, (list, tuple)) and 0 <= cls_int < len(names):
                class_name = str(names[cls_int])
            else:
                class_name = f"class_{cls_int}"

            slug = _slugify(class_name)
            track_id = f"{slug}_{raw_id}" if raw_id is not None else f"{slug}_u{idx}"

            detections.append(
                {
                    "track_id": track_id,
                    "class_name": class_name,
                    "label_tr": translate_label_tr(class_name),
                    "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "pixel_size": round(pixel_size, 3),
                    "confidence": round(max(0.0, min(1.0, float(conf))), 4),
                }
            )

        return detections

    track_frame = detect_frame


def disparity_to_relative_depth(
    disparity_value: float,
    frame_scale: float = 1.0,
) -> float:
    """Convert a non-negative inverse-depth/disparity value to positive relative distance."""
    scale = max(1e-6, float(frame_scale))
    norm_disp = max(0.0, float(disparity_value)) / scale
    eps = 0.05
    return 1.0 / (norm_disp + eps)


class DepthAnythingEstimator:
    """Lazy-loaded Depth Anything V2 relative depth estimator."""

    def __init__(
        self,
        model_name: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._pipe: Any | None = None

    def _ensure_loaded(self) -> Any:
        if self._pipe is not None:
            return self._pipe

        has_torch, torch_mod, _ = _probe_module("torch")
        has_transformers, trans_mod, _ = _probe_module("transformers")
        has_pil, _, _ = _probe_module("PIL")
        has_numpy, _, _ = _probe_module("numpy")

        missing: list[str] = []
        if not has_torch:
            missing.append("torch")
        if not has_transformers:
            missing.append("transformers")
        if not has_pil:
            missing.append("pil")
        if not has_numpy:
            missing.append("numpy")

        if missing:
            raise RuntimeError(
                f"Derinlik tahmini için eksik paketler: {', '.join(missing)}. "
                f"Kurulum komutu: {_build_install_hint(missing)}"
            )

        if self.device is None and torch_mod is not None:
            self.device = "cuda" if torch_mod.cuda.is_available() else "cpu"

        pipe_device = 0 if self.device == "cuda" else -1
        self._pipe = trans_mod.pipeline(
            "depth-estimation",
            model=self.model_name,
            device=pipe_device,
        )
        return self._pipe

    def estimate_box_depths(
        self,
        frame_path: str,
        detections: list[dict[str, Any]],
    ) -> list[float]:
        """Return positive relative depth ``d > 0`` for each detection's inner 50% bbox."""
        if not detections:
            return []

        pipe = self._ensure_loaded()
        import numpy as np
        from PIL import Image

        with Image.open(frame_path) as img:
            rgb = img.convert("RGB")
            img_w, img_h = rgb.size
            output = pipe(rgb)

        raw = output.get("predicted_depth")
        if raw is not None:
            if hasattr(raw, "detach"):
                disp_map = raw.detach().cpu().numpy().astype(np.float32)
            else:
                disp_map = np.asarray(raw, dtype=np.float32)
        else:
            disp_map = np.asarray(output["depth"], dtype=np.float32)

        if disp_map.ndim == 3:
            disp_map = disp_map[0]

        finite_mask = np.isfinite(disp_map)
        if not np.any(finite_mask):
            return [1.0 for _ in detections]

        min_val = float(np.min(disp_map[finite_mask]))
        if min_val < 0.0:
            disp_map = disp_map - min_val

        positive_vals = disp_map[finite_mask]
        frame_scale = float(np.median(positive_vals))
        if not math.isfinite(frame_scale) or frame_scale <= 1e-6:
            frame_scale = float(np.max(positive_vals))
        if not math.isfinite(frame_scale) or frame_scale <= 1e-6:
            frame_scale = 1.0

        map_h, map_w = disp_map.shape[:2]
        scale_x = map_w / float(max(1, img_w))
        scale_y = map_h / float(max(1, img_h))

        depths: list[float] = []
        for det in detections:
            bbox = det.get("bbox")
            if not bbox or len(bbox) != 4:
                depths.append(1.0)
                continue

            x1, y1, x2, y2 = [float(v) for v in bbox]
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)

            # Inner 50% crop of bounding box
            ix1 = int(math.floor((cx - 0.25 * bw) * scale_x))
            ix2 = int(math.ceil((cx + 0.25 * bw) * scale_x))
            iy1 = int(math.floor((cy - 0.25 * bh) * scale_y))
            iy2 = int(math.ceil((cy + 0.25 * bh) * scale_y))

            ix1 = max(0, min(map_w - 1, ix1))
            ix2 = max(ix1 + 1, min(map_w, ix2))
            iy1 = max(0, min(map_h - 1, iy1))
            iy2 = max(iy1 + 1, min(map_h, iy2))

            crop = disp_map[iy1:iy2, ix1:ix2]
            crop_finite = crop[np.isfinite(crop)]
            if crop_finite.size == 0:
                depths.append(1.0)
                continue

            median_disp = float(np.median(crop_finite))
            rel_depth = disparity_to_relative_depth(median_disp, frame_scale=frame_scale)
            depths.append(round(rel_depth, 6))

        return depths


def build_observations_from_frame_tracks(
    frame_records: list[dict[str, Any]],
    max_pairs_per_frame: int = 12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build unique tracked nodes and depth-corrected pairwise observations from frame tracks."""
    if max_pairs_per_frame < 1:
        raise ValueError("'max_pairs_per_frame' en az 1 olmalıdır.")

    node_order: list[str] = []
    node_stats: dict[str, dict[str, Any]] = {}
    observations: list[dict[str, Any]] = []

    for record in frame_records:
        frame_idx = int(record.get("frame_index", 0))
        raw_dets = record.get("detections") or []

        # Deduplicate per track_id within the same frame (keep highest confidence)
        best_by_id: dict[str, dict[str, Any]] = {}
        for det in raw_dets:
            tid = str(det.get("track_id") or "").strip()
            if not tid:
                continue
            px = float(det.get("pixel_size", 0.0))
            depth = float(det.get("depth", 0.0))
            conf = float(det.get("confidence", 0.8))
            if not (math.isfinite(px) and px > 0.0 and math.isfinite(depth) and depth > 0.0):
                continue
            conf = max(0.05, min(1.0, conf if math.isfinite(conf) else 0.8))

            prev = best_by_id.get(tid)
            if prev is None or conf > prev["confidence"]:
                class_name = str(det.get("class_name") or "").strip()
                label_tr = (
                    str(det.get("label_tr") or "").strip()
                    or str(det.get("label") or "").strip()
                    or (translate_label_tr(class_name) if class_name else tid)
                )
                best_by_id[tid] = {
                    "track_id": tid,
                    "class_name": class_name,
                    "label_tr": label_tr,
                    "pixel_size": px,
                    "depth": depth,
                    "confidence": conf,
                }

        frame_dets = list(best_by_id.values())
        for det in frame_dets:
            tid = det["track_id"]
            if tid not in node_stats:
                node_order.append(tid)
                node_stats[tid] = {
                    "id": tid,
                    "label": det["label_tr"],
                    "class_name": det["class_name"],
                    "appearances": 0,
                    "_conf_sum": 0.0,
                }
            st = node_stats[tid]
            st["appearances"] += 1
            st["_conf_sum"] += det["confidence"]
            if not st["class_name"] and det["class_name"]:
                st["class_name"] = det["class_name"]

        if len(frame_dets) < 2:
            continue

        # Sort detections by confidence descending so top pairs are prioritized
        frame_dets.sort(key=lambda d: (-d["confidence"], d["track_id"]))
        candidate_pairs: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
        for det_a, det_b in itertools.combinations(frame_dets, 2):
            comb_conf = min(0.98, det_a["confidence"] * det_b["confidence"])
            candidate_pairs.append((comb_conf, det_a, det_b))

        candidate_pairs.sort(
            key=lambda item: (-item[0], item[1]["track_id"], item[2]["track_id"])
        )

        for comb_conf, det_a, det_b in candidate_pairs[:max_pairs_per_frame]:
            ratio = compute_depth_corrected_ratio(
                px_a=det_a["pixel_size"],
                depth_a=det_a["depth"],
                px_b=det_b["pixel_size"],
                depth_b=det_b["depth"],
            )
            observations.append(
                {
                    "object_a": det_a["track_id"],
                    "object_b": det_b["track_id"],
                    "size_ratio": round(ratio, 6),
                    "px_a": round(det_a["pixel_size"], 3),
                    "depth_a": round(det_a["depth"], 6),
                    "px_b": round(det_b["pixel_size"], 3),
                    "depth_b": round(det_b["depth"], 6),
                    "confidence": round(comb_conf, 4),
                    "frame": frame_idx,
                }
            )

    nodes: list[dict[str, Any]] = []
    for tid in node_order:
        st = node_stats[tid]
        apps = max(1, st["appearances"])
        nodes.append(
            {
                "id": st["id"],
                "label": st["label"],
                "class_name": st["class_name"],
                "appearances": st["appearances"],
                "avg_confidence": round(st["_conf_sum"] / apps, 4),
            }
        )

    return nodes, observations


def detect_known_anchors(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the single best conservative reference prior anchor from detected nodes."""
    candidates: list[tuple[tuple[float, float, int, str], dict[str, Any]]] = []

    for node in nodes:
        class_name = str(node.get("class_name") or "").strip().lower()
        if class_name not in KNOWN_ANCHOR_PRIORS:
            continue
        prior = KNOWN_ANCHOR_PRIORS[class_name]
        avg_conf = float(node.get("avg_confidence", 0.8))
        appearances = int(node.get("appearances", 1))
        nid = str(node["id"])

        # Lowest uncertainty first, then highest confidence, then most appearances
        rank_key = (
            prior["uncertainty_pct"],
            -avg_conf,
            -appearances,
            nid,
        )
        candidates.append(
            (
                rank_key,
                {
                    "id": nid,
                    "label": str(node.get("label") or nid),
                    "class_name": class_name,
                    "length_cm": prior["length_cm"],
                    "uncertainty_pct": prior["uncertainty_pct"],
                    "source": "auto_prior",
                },
            )
        )

    if not candidates:
        return []

    candidates.sort(key=lambda item: item[0])
    return [candidates[0][1]]


def _call_detector(detector: Any, frame_path: str) -> list[dict[str, Any]]:
    if hasattr(detector, "detect_frame"):
        return detector.detect_frame(frame_path)
    if hasattr(detector, "track_frame"):
        return detector.track_frame(frame_path)
    if callable(detector):
        return detector(frame_path)
    raise TypeError("detector nesnesi 'detect_frame' metoduna sahip veya çağrılabilir olmalıdır.")


def _call_depth_estimator(
    depth_estimator: Any,
    frame_path: str,
    detections: list[dict[str, Any]],
) -> list[float]:
    if hasattr(depth_estimator, "estimate_box_depths"):
        return depth_estimator.estimate_box_depths(frame_path, detections)
    if callable(depth_estimator):
        return depth_estimator(frame_path, detections)
    raise TypeError(
        "depth_estimator nesnesi 'estimate_box_depths' metoduna sahip veya çağrılabilir olmalıdır."
    )


def analyze_video(
    video_path: str,
    *,
    fps: float = 2.0,
    max_frames: int = 40,
    custom_anchors: list[dict[str, Any]] | None = None,
    detector: Any | None = None,
    depth_estimator: Any | None = None,
) -> dict[str, Any]:
    """Run the full automatic video-to-measurement-graph pipeline."""
    t_total_start = time.perf_counter()

    caps = check_pipeline_capabilities()
    device = caps["device"]

    # Validate required real-model dependencies when not dependency-injected
    if detector is None or depth_estimator is None:
        needed: list[str] = []
        if detector is None:
            needed.extend(["torch", "ultralytics"])
        if depth_estimator is None:
            needed.extend(["torch", "transformers", "pil", "numpy"])
        missing_for_run = [
            pkg
            for pkg in dict.fromkeys(needed)
            if not caps["components"][pkg]["available"]
        ]
        if missing_for_run:
            hint = _build_install_hint(missing_for_run)
            raise RuntimeError(
                f"Otomatik video analiz hattı için eksik paketler var: "
                f"{', '.join(missing_for_run)}. "
                f"Kurmak için şu komutu çalıştırın: {hint}"
            )

    if detector is None:
        detector = YoloByteTrackDetector(device=device)
    if depth_estimator is None:
        depth_estimator = DepthAnythingEstimator(device=device)

    timings_ms: dict[str, float] = {}

    with tempfile.TemporaryDirectory(prefix="videofem_frames_") as tmp_dir:
        t0 = time.perf_counter()
        frames = extract_frames(
            video_path=video_path,
            out_dir=tmp_dir,
            fps=fps,
            max_frames=max_frames,
        )
        timings_ms["extract_frames"] = round((time.perf_counter() - t0) * 1000.0, 2)

        if not frames:
            raise ValueError("Videodan hiç kare çıkarılamadı.")

        frame_records: list[dict[str, Any]] = []
        det_ms = 0.0
        depth_ms = 0.0

        for frame in frames:
            fpath = frame["path"]

            td0 = time.perf_counter()
            raw_dets = _call_detector(detector, fpath)
            det_ms += (time.perf_counter() - td0) * 1000.0

            if raw_dets:
                tz0 = time.perf_counter()
                depths = _call_depth_estimator(depth_estimator, fpath, raw_dets)
                depth_ms += (time.perf_counter() - tz0) * 1000.0
            else:
                depths = []

            enriched_dets: list[dict[str, Any]] = []
            for det, depth_val in zip(raw_dets, depths):
                item = dict(det)
                item["depth"] = float(depth_val)
                enriched_dets.append(item)

            frame_records.append(
                {
                    "frame_index": frame["frame_index"],
                    "timestamp_s": frame["timestamp_s"],
                    "detections": enriched_dets,
                }
            )

        timings_ms["detection"] = round(det_ms, 2)
        timings_ms["depth_estimation"] = round(depth_ms, 2)

    t_build = time.perf_counter()
    nodes, observations = build_observations_from_frame_tracks(frame_records)
    timings_ms["graph_build"] = round((time.perf_counter() - t_build) * 1000.0, 2)

    if not observations:
        raise ValueError(
            "Videoda aynı karede birlikte görünen en az iki takip edilmiş nesne bulunamadı; "
            "ölçüm grafiği oluşturulamadı."
        )

    if custom_anchors is not None:
        anchors = list(custom_anchors)
        auto_anchors_used = False
    else:
        anchors = detect_known_anchors(nodes)
        auto_anchors_used = len(anchors) > 0

    t_solve = time.perf_counter()
    graph_result = solve_measurement_graph_payload(
        {
            "nodes": nodes,
            "observations": observations,
            "anchors": anchors,
        }
    )
    timings_ms["graph_solve"] = round((time.perf_counter() - t_solve) * 1000.0, 2)
    timings_ms["total"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)

    return {
        "status": "ok",
        "device": device,
        "timings_ms": timings_ms,
        "frames_processed": len(frames),
        "auto_anchors_used": auto_anchors_used,
        "graph": graph_result,
        "nodes": nodes,
        "observations": observations,
        "anchors": anchors,
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scale.video_pipeline",
        description="VideoFEM otomatik video -> ölçüm grafiği (TMG) hattı",
    )
    parser.add_argument(
        "video_path",
        nargs="?",
        help="Analiz edilecek video dosyasının yolu",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=2.0,
        help="Kare örnekleme hızı (varsayılan: 2.0)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=40,
        help="İşlenecek en fazla kare sayısı (varsayılan: 40)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="JSON sonucunun yazılacağı dosya yolu",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Sistem yeteneklerini (GPU, ffmpeg, ML paketleri) JSON olarak yazdır ve çık",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.check:
        payload = check_pipeline_capabilities()
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        print(text)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        return 0

    if not args.video_path:
        parser.error("Bir video yolu verin veya --check bayrağını kullanın.")

    result = analyze_video(
        args.video_path,
        fps=args.fps,
        max_frames=args.max_frames,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


__all__ = [
    "COCO_TR_LABELS",
    "KNOWN_ANCHOR_PRIORS",
    "translate_label_tr",
    "disparity_to_relative_depth",
    "check_pipeline_capabilities",
    "extract_frames",
    "YoloByteTrackDetector",
    "DepthAnythingEstimator",
    "build_observations_from_frame_tracks",
    "detect_known_anchors",
    "analyze_video",
]


if __name__ == "__main__":
    raise SystemExit(main())
