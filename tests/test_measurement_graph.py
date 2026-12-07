"""Unit tests for the Temporal Measurement Graph (TMG) scale solver."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scale.measurement_graph import (
    MAX_ANGLE_DEG,
    MeasurementGraph,
    compute_depth_corrected_ratio,
    solve_measurement_graph_payload,
)


def _node_by_id(result: dict, node_id: str) -> dict:
    for node in result["nodes"]:
        if node["id"] == node_id:
            return node
    raise KeyError(f"Node not found: {node_id}")


class TestDepthCorrectedRatio:
    def test_same_physical_size_at_double_depth_returns_one(self) -> None:
        # Object A is twice as far away (depth 2.0 vs 1.0) so it spans half as many pixels (100 vs 200).
        ratio = compute_depth_corrected_ratio(
            px_a=100.0,
            depth_a=2.0,
            px_b=200.0,
            depth_b=1.0,
        )
        assert ratio == pytest.approx(1.0, rel=1e-9)

    def test_angle_foreshortening_correction(self) -> None:
        # Object A is rotated by 60 deg (cos(60) = 0.5), so its projected pixel length is halved.
        # At equal depth, px_a = 50 at 60 deg corresponds to the same physical length as px_b = 100 at 0 deg.
        ratio = compute_depth_corrected_ratio(
            px_a=50.0,
            depth_a=1.5,
            px_b=100.0,
            depth_b=1.5,
            angle_a_deg=60.0,
            angle_b_deg=0.0,
        )
        assert ratio == pytest.approx(1.0, rel=1e-9)

    def test_extreme_angles_are_clamped_safely(self) -> None:
        ratio_89 = compute_depth_corrected_ratio(
            px_a=100.0,
            depth_a=1.0,
            px_b=100.0,
            depth_b=1.0,
            angle_a_deg=89.5,
            angle_b_deg=0.0,
        )
        ratio_clamped = compute_depth_corrected_ratio(
            px_a=100.0,
            depth_a=1.0,
            px_b=100.0,
            depth_b=1.0,
            angle_a_deg=MAX_ANGLE_DEG,
            angle_b_deg=0.0,
        )
        assert ratio_89 == pytest.approx(ratio_clamped, rel=1e-9)
        assert math.isfinite(ratio_89)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"px_a": 0, "depth_a": 1.0, "px_b": 100, "depth_b": 1.0},
            {"px_a": 100, "depth_a": -1.0, "px_b": 100, "depth_b": 1.0},
            {"px_a": 100, "depth_a": 1.0, "px_b": float("nan"), "depth_b": 1.0},
            {"px_a": True, "depth_a": 1.0, "px_b": 100, "depth_b": 1.0},
            {"px_a": 100, "depth_a": 1.0, "px_b": 100, "depth_b": 1.0, "angle_a_deg": float("inf")},
        ],
    )
    def test_invalid_inputs_raise_value_error(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            compute_depth_corrected_ratio(**kwargs)


class TestChainPropagation:
    def test_five_node_chain_from_single_coin_anchor(self) -> None:
        # True lengths (cm):
        # coin = 2.615, chair = 41.84 (16x coin), table = 125.52 (3x chair),
        # door = 200.832 (1.6x table), wall = 401.664 (2x door)
        payload = {
            "nodes": [
                {"id": "coin", "label": "1 TL Bozuk Para"},
                {"id": "chair", "label": "Sandalye"},
                {"id": "table", "label": "Masa"},
                {"id": "door", "label": "Kapı"},
                # 'wall' intentionally omitted from nodes to verify auto-registration
            ],
            "observations": [
                {"frame": 10, "object_a": "chair", "object_b": "coin", "size_ratio": 16.0, "confidence": 0.95},
                {"frame": 25, "object_a": "table", "object_b": "chair", "size_ratio": 3.0, "confidence": 0.90},
                # Omit size_ratio on door-table to test depth-corrected fallback:
                # (160 * 2.0) / (200 * 1.0) = 320 / 200 = 1.6
                {
                    "frame": 40,
                    "object_a": "door",
                    "object_b": "table",
                    "px_a": 160.0,
                    "depth_a": 2.0,
                    "px_b": 200.0,
                    "depth_b": 1.0,
                    "confidence": 0.88,
                },
                {"frame": 60, "object_a": "wall", "object_b": "door", "size_ratio": 2.0, "confidence": 0.85},
            ],
            "anchors": [{"id": "coin", "length_cm": 2.615, "uncertainty_pct": 0.5}],
        }

        res = solve_measurement_graph_payload(payload)

        assert res["total_nodes"] == 5
        assert res["resolved_count"] == 5
        assert res["total_observations"] == 4
        assert res["outlier_count"] == 0
        assert res["consistency_score"] == 100.0
        assert "5 nesnenin tamamı" in res["summary"]

        coin = _node_by_id(res, "coin")
        chair = _node_by_id(res, "chair")
        table = _node_by_id(res, "table")
        door = _node_by_id(res, "door")
        wall = _node_by_id(res, "wall")

        assert coin["length_cm"] == pytest.approx(2.615, rel=1e-5)
        assert coin["length_m"] == pytest.approx(0.02615, rel=1e-5)
        assert coin["hop_distance"] == 0
        assert coin["is_anchor"] is True

        assert chair["length_cm"] == pytest.approx(2.615 * 16.0, rel=1e-4)
        assert table["length_cm"] == pytest.approx(2.615 * 16.0 * 3.0, rel=1e-4)
        assert door["length_cm"] == pytest.approx(2.615 * 16.0 * 3.0 * 1.6, rel=1e-4)
        assert wall["length_cm"] == pytest.approx(2.615 * 16.0 * 3.0 * 1.6 * 2.0, rel=1e-4)
        assert wall["length_m"] == pytest.approx(wall["length_cm"] / 100.0, rel=1e-4)
        assert wall["label"] == "wall"
        assert wall["hop_distance"] == 4

        # Uncertainty should grow along the hop chain
        assert coin["uncertainty_pct"] < chair["uncertainty_pct"] < wall["uncertainty_pct"]

        # Verify depth_corrected source was recorded on observation index 2
        assert res["observations"][2]["ratio_source"] == "depth_corrected"
        assert res["observations"][0]["ratio_source"] == "direct"

    def test_direct_size_ratio_takes_precedence_over_pixel_fields(self) -> None:
        payload = {
            "observations": [
                {
                    "frame": 1,
                    "object_a": "b",
                    "object_b": "a",
                    "size_ratio": 4.0,
                    "px_a": 10.0,
                    "depth_a": 1.0,
                    "px_b": 10.0,
                    "depth_b": 1.0,
                    "confidence": 0.9,
                }
            ],
            "anchors": [{"id": "a", "length_cm": 10.0}],
        }
        res = solve_measurement_graph_payload(payload)
        assert _node_by_id(res, "b")["length_cm"] == pytest.approx(40.0, rel=1e-5)
        assert res["observations"][0]["ratio_source"] == "direct"


class TestRedundantGraphAndOutlierSuppression:
    def test_cycle_consistency_and_huber_outlier_suppression(self) -> None:
        # True lengths: coin = 2.5 cm, chair = 50.0 cm (20x), table = 100.0 cm (2x chair, 40x coin)
        # Include noisy good frames across cycles PLUS 1 gross outlier frame (table/chair = 5.0 instead of 2.0).
        payload = {
            "observations": [
                {"frame": 1, "object_a": "chair", "object_b": "coin", "size_ratio": 20.2, "confidence": 0.92},
                {"frame": 2, "object_a": "chair", "object_b": "coin", "size_ratio": 19.8, "confidence": 0.90},
                {"frame": 3, "object_a": "table", "object_b": "chair", "size_ratio": 2.02, "confidence": 0.91},
                {"frame": 4, "object_a": "table", "object_b": "chair", "size_ratio": 1.98, "confidence": 0.89},
                # Gross outlier frame!
                {"frame": 5, "object_a": "table", "object_b": "chair", "size_ratio": 5.00, "confidence": 0.85},
                # Cycle-closing direct observations table <-> coin
                {"frame": 6, "object_a": "table", "object_b": "coin", "size_ratio": 40.4, "confidence": 0.90},
                {"frame": 7, "object_a": "coin", "object_b": "table", "size_ratio": 1.0 / 39.6, "confidence": 0.88},
            ],
            "anchors": [{"id": "coin", "length_cm": 2.5, "uncertainty_pct": 0.5}],
        }

        res = solve_measurement_graph_payload(payload)

        chair = _node_by_id(res, "chair")
        table = _node_by_id(res, "table")

        # Huber IRLS should keep estimates within ~5% of ground truth despite the 2.5x outlier
        assert chair["length_cm"] == pytest.approx(50.0, rel=0.05)
        assert table["length_cm"] == pytest.approx(100.0, rel=0.05)

        # Exactly the bad frame (index 4, frame 5) should be flagged as an outlier
        assert res["outlier_count"] == 1
        assert res["observations"][4]["is_outlier"] is True
        assert res["observations"][4]["frame"] == 5
        assert res["observations"][4]["relative_error_pct"] > 50.0
        for idx, diag in enumerate(res["observations"]):
            if idx != 4:
                assert diag["is_outlier"] is False

        # Outlier's effective IRLS weight should be strongly suppressed vs base confidence
        assert res["observations"][4]["effective_weight"] < 0.15

        # Consistency score should still be high since 6/7 observations agree tightly
        assert 70.0 <= res["consistency_score"] <= 98.0

        # Aggregated edges should combine reverse-direction observations (coin <-> table)
        edge_map = {(e["object_a"], e["object_b"]): e for e in res["edges"]}
        assert ("chair", "table") in edge_map
        assert edge_map[("chair", "table")]["count"] == 3
        assert edge_map[("chair", "table")]["outlier_count"] == 1
        assert edge_map[("chair", "table")]["spread_pct"] > 50.0

        assert ("coin", "table") in edge_map
        assert edge_map[("coin", "table")]["count"] == 2
        assert edge_map[("coin", "table")]["outlier_count"] == 0
        assert edge_map[("coin", "table")]["weighted_ratio"] == pytest.approx(1.0 / 40.0, rel=0.03)


class TestMultipleAnchors:
    def test_two_anchors_reconcile_scale_with_inverse_variance_weighting(self) -> None:
        # Anchor 1: coin = 2.5 cm (very tight: 0.5%)
        # Anchor 2: door = 210.0 cm (looser: 5.0%)
        # Observations imply door = 200.0 cm (chair = 50.0 cm, door = 4x chair = 200 cm).
        # With inverse-variance weighting, tight coin anchor stays ~2.5 cm,
        # door reconciles between 200 cm and 210 cm, and chair sits cleanly between them.
        payload = {
            "observations": [
                {"frame": 1, "object_a": "chair", "object_b": "coin", "size_ratio": 20.0, "confidence": 0.95},
                {"frame": 2, "object_a": "door", "object_b": "chair", "size_ratio": 4.0, "confidence": 0.95},
            ],
            "anchors": [
                {"id": "coin", "length_cm": 2.5, "uncertainty_pct": 0.5},
                {"id": "door", "length_cm": 210.0, "uncertainty_pct": 5.0},
            ],
        }

        res = solve_measurement_graph_payload(payload)
        coin = _node_by_id(res, "coin")
        chair = _node_by_id(res, "chair")
        door = _node_by_id(res, "door")

        assert res["resolved_count"] == 3
        assert coin["is_anchor"] is True
        assert door["is_anchor"] is True
        assert chair["is_anchor"] is False
        assert coin["hop_distance"] == 0
        assert door["hop_distance"] == 0
        assert chair["hop_distance"] == 1

        # Tight anchor barely moves; looser anchor moves closer to the observation-implied 200 cm
        assert coin["length_cm"] == pytest.approx(2.5, rel=0.01)
        assert 200.0 < door["length_cm"] < 210.0
        assert 50.0 < chair["length_cm"] < 52.5


class TestDisconnectedComponents:
    def test_anchored_and_unanchored_components_solved_independently(self) -> None:
        payload = {
            "nodes": [
                {"id": "coin", "label": "Bozuk Para"},
                {"id": "chair", "label": "Sandalye"},
                {"id": "lamp", "label": "Lamba"},
                {"id": "sofa", "label": "Koltuk"},
            ],
            "observations": [
                {"frame": 1, "object_a": "chair", "object_b": "coin", "size_ratio": 15.0, "confidence": 0.9},
                {"frame": 2, "object_a": "sofa", "object_b": "lamp", "size_ratio": 3.5, "confidence": 0.85},
            ],
            "anchors": [{"id": "coin", "length_cm": 2.6, "uncertainty_pct": 0.5}],
        }

        res = solve_measurement_graph_payload(payload)

        assert res["component_count"] == 2
        assert res["total_nodes"] == 4
        assert res["resolved_count"] == 2
        assert "çapasız bileşende kaldı" in res["summary"]

        coin = _node_by_id(res, "coin")
        chair = _node_by_id(res, "chair")
        lamp = _node_by_id(res, "lamp")
        sofa = _node_by_id(res, "sofa")

        assert coin["resolved"] is True
        assert chair["resolved"] is True
        assert coin["length_cm"] == pytest.approx(2.6, rel=1e-5)
        assert chair["length_cm"] == pytest.approx(39.0, rel=1e-5)

        # Unanchored component: resolved=False, length_cm=None, relative_scale normalized to first node = 1.0
        assert lamp["resolved"] is False
        assert sofa["resolved"] is False
        assert lamp["length_cm"] is None
        assert lamp["length_m"] is None
        assert sofa["length_cm"] is None
        assert sofa["length_m"] is None
        assert lamp["relative_scale"] == pytest.approx(1.0, rel=1e-6)
        assert sofa["relative_scale"] == pytest.approx(3.5, rel=1e-6)
        assert lamp["component_id"] == sofa["component_id"]
        assert lamp["component_id"] != coin["component_id"]


class TestValidationErrors:
    @pytest.mark.parametrize(
        "bad_payload",
        [
            "not-a-dict",
            {},
            {"observations": []},
            {"observations": "not-a-list"},
            {"observations": [{"object_a": "a", "object_b": "a", "size_ratio": 1.0}]},
            {"observations": [{"object_a": "a", "object_b": "b", "size_ratio": 0.0}]},
            {"observations": [{"object_a": "a", "object_b": "b", "size_ratio": -2.0}]},
            {"observations": [{"object_a": "a", "object_b": "b"}]},
            {"observations": [{"object_a": "a", "object_b": "b", "size_ratio": 2.0, "confidence": 1.5}]},
            {"observations": [{"object_a": "a", "object_b": "b", "size_ratio": 2.0, "confidence": -0.1}]},
            {
                "observations": [{"object_a": "a", "object_b": "b", "size_ratio": 2.0}],
                "anchors": [{"id": "a", "length_cm": -5.0}],
            },
            {
                "observations": [{"object_a": "a", "object_b": "b", "size_ratio": 2.0}],
                "anchors": [{"id": "a", "length_cm": 5.0, "uncertainty_pct": -1.0}],
            },
            {
                "observations": [{"object_a": "a", "object_b": "b", "size_ratio": 2.0}],
                "nodes": [{"label": "Missing ID"}],
            },
        ],
    )
    def test_invalid_payloads_raise_value_error(self, bad_payload: object) -> None:
        with pytest.raises(ValueError):
            solve_measurement_graph_payload(bad_payload)  # type: ignore[arg-type]

    def test_empty_graph_solve_raises_value_error(self) -> None:
        graph = MeasurementGraph()
        with pytest.raises(ValueError):
            graph.solve()
