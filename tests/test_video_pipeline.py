"""Tests for the automatic AI/GPU video-to-measurement-graph pipeline."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scale.measurement_graph import compute_depth_corrected_ratio
from scale.video_pipeline import (
    analyze_video,
    build_observations_from_frame_tracks,
    check_pipeline_capabilities,
    detect_known_anchors,
    disparity_to_relative_depth,
    extract_frames,
    translate_label_tr,
)


def _make_synthetic_video(path: Path, duration_s: float = 1.0, size: str = "320x240") -> Path:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None, "ffmpeg test ortamında kurulu olmalıdır."
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=steelblue:s={size}:d={duration_s}:r=10",
        "-c:v",
        "mpeg4",
        "-q:v",
        "5",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Sentetik video üretilemedi: {proc.stderr}"
    return path


def test_check_pipeline_capabilities_structure() -> None:
    caps = check_pipeline_capabilities()

    assert set(caps.keys()) == {
        "ready",
        "device",
        "gpu_name",
        "components",
        "missing",
        "install_hint",
    }
    assert isinstance(caps["ready"], bool)
    assert caps["device"] in ("cuda", "cpu")
    assert caps["gpu_name"] is None or isinstance(caps["gpu_name"], str)
    assert isinstance(caps["missing"], list)
    assert isinstance(caps["install_hint"], str)

    expected_components = {"ffmpeg", "torch", "ultralytics", "transformers", "pil", "numpy"}
    assert expected_components.issubset(set(caps["components"].keys()))
    for name in expected_components:
        assert isinstance(caps["components"][name]["available"], bool)

    if caps["missing"]:
        assert caps["ready"] is False
        assert caps["install_hint"] != ""
    else:
        assert caps["ready"] is True


def test_cli_check_flag() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-m", "scale.video_pipeline", "--check"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert "ready" in data and "components" in data and "device" in data


def test_extract_frames_from_synthetic_video(tmp_path: Path) -> None:
    video_file = _make_synthetic_video(tmp_path / "sample.mp4", duration_s=1.0, size="320x240")
    out_dir = tmp_path / "frames"

    frames = extract_frames(str(video_file), str(out_dir), fps=5.0, max_frames=4)

    assert 1 <= len(frames) <= 4
    for idx, frame in enumerate(frames):
        assert frame["frame_index"] == idx
        assert frame["timestamp_s"] == pytest.approx(idx / 5.0, abs=1e-4)
        assert Path(frame["path"]).is_file()
        assert frame["width"] == 320
        assert frame["height"] == 240


def test_build_observations_from_frame_tracks_depth_corrected() -> None:
    # True lengths: phone=15 cm, laptop=33 cm, table=120 cm
    # Frame 0: phone (d=1.0 -> px=150), laptop (d=1.5 -> px=220)
    #   expected ratio phone/laptop = (150*1.0)/(220*1.5) = 150/330 = 15/33
    # Frame 1: laptop (d=1.2 -> px=275), table (d=2.4 -> px=500)
    #   expected ratio laptop/table = (275*1.2)/(500*2.4) = 330/1200 = 33/120
    frame_records = [
        {
            "frame_index": 0,
            "detections": [
                {
                    "track_id": "cell_phone_1",
                    "class_name": "cell phone",
                    "label_tr": "Cep Telefonu",
                    "pixel_size": 150.0,
                    "depth": 1.0,
                    "confidence": 0.95,
                },
                {
                    "track_id": "laptop_2",
                    "class_name": "laptop",
                    "label_tr": "Dizüstü Bilgisayar",
                    "pixel_size": 220.0,
                    "depth": 1.5,
                    "confidence": 0.90,
                },
            ],
        },
        {
            "frame_index": 1,
            "detections": [
                {
                    "track_id": "laptop_2",
                    "class_name": "laptop",
                    "label_tr": "Dizüstü Bilgisayar",
                    "pixel_size": 275.0,
                    "depth": 1.2,
                    "confidence": 0.99,
                },
                {
                    "track_id": "dining_table_3",
                    "class_name": "dining table",
                    "label_tr": "Masa",
                    "pixel_size": 500.0,
                    "depth": 2.4,
                    "confidence": 0.995,
                },
            ],
        },
    ]

    nodes, observations = build_observations_from_frame_tracks(frame_records)

    assert len(nodes) == 3
    nodes_by_id = {n["id"]: n for n in nodes}
    assert nodes_by_id["cell_phone_1"]["appearances"] == 1
    assert nodes_by_id["laptop_2"]["appearances"] == 2
    assert nodes_by_id["dining_table_3"]["appearances"] == 1

    assert len(observations) == 2

    obs0 = observations[0]
    expected_r0 = compute_depth_corrected_ratio(150.0, 1.0, 220.0, 1.5)
    assert obs0["size_ratio"] == pytest.approx(expected_r0, rel=1e-4)
    assert obs0["confidence"] == pytest.approx(0.95 * 0.90, abs=1e-4)
    assert obs0["frame"] == 0

    obs1 = observations[1]
    assert obs1["object_a"] == "dining_table_3"
    assert obs1["object_b"] == "laptop_2"
    expected_r1 = compute_depth_corrected_ratio(500.0, 2.4, 275.0, 1.2)
    assert obs1["size_ratio"] == pytest.approx(expected_r1, rel=1e-4)
    # Combined confidence is capped at 0.98
    assert obs1["confidence"] == pytest.approx(0.98, abs=1e-4)
    assert obs1["frame"] == 1


def test_detect_known_anchors_priority_selection() -> None:
    nodes = [
        {"id": "chair_1", "label": "Sandalye", "class_name": "chair", "appearances": 8, "avg_confidence": 0.95},
        {"id": "laptop_1", "label": "Dizüstü Bilgisayar", "class_name": "laptop", "appearances": 6, "avg_confidence": 0.92},
        {"id": "phone_1", "label": "Cep Telefonu", "class_name": "cell phone", "appearances": 4, "avg_confidence": 0.88},
        {"id": "table_1", "label": "Masa", "class_name": "dining table", "appearances": 10, "avg_confidence": 0.96},
    ]

    anchors = detect_known_anchors(nodes)
    assert len(anchors) == 1
    assert anchors[0]["id"] == "phone_1"
    assert anchors[0]["length_cm"] == 15.0
    assert anchors[0]["uncertainty_pct"] == 8.0
    assert anchors[0]["source"] == "auto_prior"

    # Without any known anchor classes -> empty list
    unknown_only = [
        {"id": "table_1", "label": "Masa", "class_name": "dining table", "appearances": 5, "avg_confidence": 0.9}
    ]
    assert detect_known_anchors(unknown_only) == []


def test_disparity_to_relative_depth_and_tr_labels() -> None:
    d_close = disparity_to_relative_depth(2.0, frame_scale=1.0)
    d_far = disparity_to_relative_depth(0.5, frame_scale=1.0)
    assert d_close > 0.0
    assert d_far > d_close
    assert translate_label_tr("cell phone") == "Cep Telefonu"
    assert translate_label_tr("dining table") == "Masa"


def test_analyze_video_end_to_end_with_stubs_and_noisy_frame(tmp_path: Path) -> None:
    # 1.2s synthetic video at 5 fps -> 6 frames
    video_file = _make_synthetic_video(tmp_path / "room_walk.mp4", duration_s=1.2, size="320x240")

    # Ground-truth physical sizes (cm)
    gt_cm = {
        "phone_1": 15.0,    # auto anchor (cell phone -> 15.0 cm)
        "laptop_2": 33.0,
        "chair_3": 46.0,
        "table_4": 120.0,
    }
    focal_k = 10.0  # pixel_size = focal_k * length_cm / depth

    # Per-frame (object_id, class_name, depth, noise_factor, conf)
    # Frame 3 injects a severe 2.2x outlier glitch on chair_3 to verify Huber IRLS robustness
    script: list[list[tuple[str, str, float, float, float]]] = [
        [("phone_1", "cell phone", 1.0, 1.0, 0.94), ("laptop_2", "laptop", 1.4, 1.01, 0.92), ("chair_3", "chair", 2.0, 0.99, 0.90)],
        [("phone_1", "cell phone", 1.1, 1.0, 0.93), ("laptop_2", "laptop", 1.3, 0.99, 0.91), ("table_4", "dining table", 2.5, 1.01, 0.89)],
        [("laptop_2", "laptop", 1.2, 1.0, 0.92), ("chair_3", "chair", 1.8, 1.01, 0.91), ("table_4", "dining table", 2.4, 0.99, 0.90)],
        # Noisy frame: chair_3 bbox explodes 2.2x
        [("laptop_2", "laptop", 1.3, 1.0, 0.88), ("chair_3", "chair", 1.9, 2.20, 0.72), ("table_4", "dining table", 2.6, 1.0, 0.89)],
        [("phone_1", "cell phone", 0.9, 1.0, 0.95), ("chair_3", "chair", 1.7, 1.0, 0.92), ("table_4", "dining table", 2.2, 1.0, 0.91)],
        [("phone_1", "cell phone", 1.05, 1.0, 0.94), ("laptop_2", "laptop", 1.5, 1.0, 0.93), ("chair_3", "chair", 2.1, 1.0, 0.91)],
    ]

    class StubDetector:
        def __init__(self) -> None:
            self.idx = 0

        def detect_frame(self, frame_path: str) -> list[dict[str, Any]]:
            assert Path(frame_path).is_file()
            entries = script[self.idx % len(script)]
            self.idx += 1
            dets: list[dict[str, Any]] = []
            for tid, cls_name, depth, noise, conf in entries:
                px = (focal_k * gt_cm[tid] / depth) * noise
                dets.append(
                    {
                        "track_id": tid,
                        "class_name": cls_name,
                        "label_tr": translate_label_tr(cls_name),
                        "bbox": [10.0, 10.0, 10.0 + px, 10.0 + px * 0.6],
                        "pixel_size": px,
                        "confidence": conf,
                        "_stub_depth": depth,
                    }
                )
            return dets

    class StubDepthEstimator:
        def estimate_box_depths(
            self,
            frame_path: str,
            detections: list[dict[str, Any]],
        ) -> list[float]:
            assert Path(frame_path).is_file()
            return [float(d["_stub_depth"]) for d in detections]

    result = analyze_video(
        str(video_file),
        fps=5.0,
        max_frames=6,
        detector=StubDetector(),
        depth_estimator=StubDepthEstimator(),
    )

    assert result["status"] == "ok"
    assert result["frames_processed"] == 6
    assert result["auto_anchors_used"] is True
    assert len(result["anchors"]) == 1
    assert result["anchors"][0]["id"] == "phone_1"
    assert result["anchors"][0]["source"] == "auto_prior"
    assert {"extract_frames", "detection", "depth_estimation", "graph_build", "graph_solve", "total"} <= set(
        result["timings_ms"].keys()
    )

    graph = result["graph"]
    assert graph["resolved_count"] == 4
    assert graph["total_nodes"] == 4
    assert graph["outlier_count"] >= 2  # noisy chair_3 pairs on frame 3 flagged as outliers

    resolved = {n["id"]: n for n in graph["nodes"]}
    for tid, expected_cm in gt_cm.items():
        assert resolved[tid]["resolved"] is True
        assert resolved[tid]["length_cm"] == pytest.approx(expected_cm, rel=0.04)


def test_analyze_video_custom_anchors_override(tmp_path: Path) -> None:
    video_file = _make_synthetic_video(tmp_path / "custom.mp4", duration_s=0.6, size="320x240")

    def stub_detector(_frame_path: str) -> list[dict[str, Any]]:
        return [
            {
                "track_id": "door_1",
                "class_name": "door",
                "label_tr": "Kapı",
                "bbox": [0.0, 0.0, 100.0, 210.0],
                "pixel_size": 210.0,
                "confidence": 0.95,
            },
            {
                "track_id": "table_1",
                "class_name": "dining table",
                "label_tr": "Masa",
                "bbox": [50.0, 50.0, 170.0, 120.0],
                "pixel_size": 120.0,
                "confidence": 0.90,
            },
        ]

    def stub_depth(_frame_path: str, dets: list[dict[str, Any]]) -> list[float]:
        return [2.0 for _ in dets]

    result = analyze_video(
        str(video_file),
        fps=2.0,
        max_frames=2,
        custom_anchors=[{"id": "door_1", "length_cm": 210.0, "uncertainty_pct": 1.0}],
        detector=stub_detector,
        depth_estimator=stub_depth,
    )

    assert result["auto_anchors_used"] is False
    resolved = {n["id"]: n for n in result["graph"]["nodes"]}
    assert resolved["door_1"]["length_cm"] == pytest.approx(210.0, rel=1e-3)
    assert resolved["table_1"]["length_cm"] == pytest.approx(120.0, rel=1e-3)


def test_analyze_video_missing_packages_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_file = _make_synthetic_video(tmp_path / "missing.mp4", duration_s=0.5, size="160x120")

    monkeypatch.setattr(
        "scale.video_pipeline.check_pipeline_capabilities",
        lambda: {
            "ready": False,
            "device": "cpu",
            "gpu_name": None,
            "components": {
                "ffmpeg": {"available": True, "path": "/usr/bin/ffmpeg"},
                "torch": {"available": False, "version": None, "cuda_available": False, "gpu_name": None},
                "ultralytics": {"available": False, "version": None},
                "transformers": {"available": False, "version": None},
                "pil": {"available": True, "version": "10.0"},
                "numpy": {"available": True, "version": "1.26"},
            },
            "missing": ["torch", "ultralytics", "transformers"],
            "install_hint": "pip install torch ultralytics transformers",
        },
    )

    with pytest.raises(RuntimeError) as exc_info:
        analyze_video(str(video_file))

    msg = str(exc_info.value)
    assert "pip install" in msg
    assert "torch" in msg
    assert "ultralytics" in msg
    assert "transformers" in msg
