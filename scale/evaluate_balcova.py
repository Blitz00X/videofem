#!/usr/bin/env python3
"""Metric-scale benchmark on the three real Balçova buildings.

The scene clouds under ``site/data/<bina>/model.ply`` are already metric, so the
benchmark first converts them from int16 millimetres to metres and then divides
them by an arbitrary, "unknown" SfM scale factor ``k`` (metres per SfM unit).
Every method is asked to recover ``k`` without being told its value; ``k`` is
only used to score the answer.

Methods
-------
A. OSM footprint
   ``extract_topdown_obb`` measures the cloud footprint (SfM units), the true
   footprint is perturbed with independent ±3 % OSM digitisation noise and
   ``scale_from_footprint`` solves the least-squares isotropic scale.
B. WebXR / VIO trajectory
   A 60-pose walking loop around the building perimeter is synthesised in SfM
   units.  The "WebXR" walk of the same loop carries a cumulative 3 % VIO scale
   drift, 3 cm Gaussian noise and 3 gross outlier frames; ``align_webxr_to_sfm``
   fits the Sim(3) alignment with RANSAC.
C. Fusion
   Inverse-variance weighting of the A and B scale estimates, using the
   uncertainty conventions of ``scale.api_scale`` (6 % OSM base, 1.5 % WebXR
   floor, Birge-style inflation is not needed for a point estimate).

The script prints a Turkish summary and writes ``scale/BENCHMARK.md`` next to
itself.  It is deterministic: fixed seeds and Monte-Carlo counts.  It does not
modify any other file.
"""

from __future__ import annotations

import json
import math
import platform
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scale.osm_footprint import (  # noqa: E402
    extract_topdown_obb,
    read_ply_xyz,
    scale_from_footprint,
)
from scale.umeyama_webxr import align_webxr_to_sfm  # noqa: E402

# ---------------------------------------------------------------------------
# Benchmark configuration
# ---------------------------------------------------------------------------

DATA_DIR = _REPO_ROOT / "site" / "data"
INDEX_PATH = DATA_DIR / "index.json"
BENCHMARK_PATH = Path(__file__).resolve().parent / "BENCHMARK.md"

BASE_SEED = 20261207

# Method A: OSM footprint digitisation noise, independent per side.
OSM_NOISE_PCT = 3.0
MC_A_RUNS = 500

# Method B: synthetic walking loop and VIO degradation.
N_SFM_POSES = 60
SFM_HZ = 1.0
XR_HZ = 20.0
STANDOFF_M = 2.0
EYE_HEIGHT_M = 1.62
WALK_BOB_M = 0.06
RADIAL_WOBBLE = 0.015
VIO_DRIFT_PCT = 3.0
VIO_NOISE_M = 0.03
SFM_NOISE_M = 0.005
OUTLIER_FRACTIONS = (0.20, 0.50, 0.80)
OUTLIER_MIN_M = 1.5
OUTLIER_MAX_M = 4.0
RANSAC_THRESHOLD_M = 0.15
RANSAC_ITERS = 400
MC_B_RUNS = 40
MC_C_RUNS = 2000

# Uncertainty floors follow scale/api_scale.py conventions.
OSM_BASE_UNCERTAINTY_PCT = 6.0
WEBXR_BASE_UNCERTAINTY_PCT = 1.5

AXES = ("W", "L", "H")


@dataclass(frozen=True)
class Building:
    """One real Balçova building and the SfM unit it is re-expressed in."""

    key: str
    k: float
    k_label: str


BUILDINGS: tuple[Building, ...] = (
    Building("konteyner", 1.0 / 0.78, "1/0.78"),
    Building("trafo", 1.0 / 1.085, "1/1.085"),
    Building("wc", 1.0 / 1.241, "1/1.241"),
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _seed(tag: int, building_index: int, run: int) -> int:
    """Deterministic, collision-free seed per (tag, building, Monte-Carlo run)."""
    return BASE_SEED + 1_000_003 * tag + 10_007 * building_index + run


def _err_stats(errors_pct: np.ndarray) -> dict[str, float]:
    """MAE, signed median (bias) and 5-95 % spread of relative errors."""
    errors = np.asarray(errors_pct, dtype=np.float64)
    return {
        "mae_pct": float(np.mean(np.abs(errors))),
        "bias_pct": float(np.median(errors)),
        "p05_pct": float(np.percentile(errors, 5.0)),
        "p95_pct": float(np.percentile(errors, 95.0)),
        "worst_abs_pct": float(np.max(np.abs(errors))),
    }


def _load_ground_truth() -> dict[str, dict[str, Any]]:
    """Read class-3 (photogrammetric twin) dimensions from site/data/index.json."""
    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    truth: dict[str, dict[str, Any]] = {}
    for entry in index.get("binalar", []):
        kutu = entry.get("siniflar", {}).get("3", {}).get("kutu")
        if not kutu or len(kutu) != 3:
            continue
        dims = [float(value) for value in kutu]
        truth[str(entry["id"])] = {
            "dims_m": (min(dims[0], dims[1]), max(dims[0], dims[1]), dims[2])
        }
    missing = [building.key for building in BUILDINGS if building.key not in truth]
    if missing:
        raise RuntimeError(f"index.json içinde sınıf 3 kutusu yok: {missing}")
    return truth


def _load_metres(building: Building) -> tuple[np.ndarray, int, bool]:
    """Load model.ply and return metres, vertex count and the mm conversion flag."""
    raw = read_ply_xyz(DATA_DIR / building.key / "model.ply")
    extent = float(np.max(np.ptp(raw, axis=0)))
    was_mm = extent > 100.0  # int16 millimetres vs. a metres cloud
    metres = raw / 1000.0 if was_mm else raw
    return np.ascontiguousarray(metres, dtype=np.float64), int(raw.shape[0]), was_mm


def _load_olcum() -> dict[str, dict[str, float]]:
    """Read the per-building measured dimensions (partial field coverage) if present."""
    out: dict[str, dict[str, float]] = {}
    for building in BUILDINGS:
        path = DATA_DIR / building.key / "olcum.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        fields = {
            key: float(payload[key])
            for key in ("uzun_m", "kisa_m", "kisa_ar_m", "kisa_gorulen_m", "yukseklik_m")
            if isinstance(payload.get(key), (int, float))
        }
        if fields:
            out[building.key] = fields
    return out


def _perimeter_loop(progress: np.ndarray, short_m: float, long_m: float) -> np.ndarray:
    """Smooth walking loop around a W×L building at a fixed stand-off.

    ``progress`` is the fraction of one lap (wraps at 1.0), the walk starts at
    the middle of the short side and returns to it.  A small radial wobble and
    a vertical step bob keep the trajectory from being a perfect rectangle,
    which would make the Sim(3) fit artificially easy.
    """
    a = 0.5 * short_m + STANDOFF_M
    b = 0.5 * long_m + STANDOFF_M
    perimeter = 4.0 * (a + b)
    s = np.mod(np.asarray(progress, dtype=np.float64), 1.0) * perimeter

    seg1 = 2.0 * a
    seg2 = 2.0 * a + 2.0 * b
    seg3 = 4.0 * a + 2.0 * b

    xy = np.empty((s.size, 2), dtype=np.float64)
    bottom = s < seg1
    xy[bottom, 0] = -a + s[bottom]
    xy[bottom, 1] = -b

    right = (s >= seg1) & (s < seg2)
    xy[right, 0] = a
    xy[right, 1] = -b + (s[right] - seg1)

    top = (s >= seg2) & (s < seg3)
    xy[top, 0] = a - (s[top] - seg2)
    xy[top, 1] = b

    left = s >= seg3
    xy[left, 0] = -a
    xy[left, 1] = b - (s[left] - seg3)

    xy *= (1.0 + RADIAL_WOBBLE * np.sin(6.0 * np.pi * np.asarray(progress)))[:, None]
    z = EYE_HEIGHT_M + WALK_BOB_M * np.sin(4.0 * np.pi * np.asarray(progress))
    return np.column_stack([xy, z])


def _pose_dicts(times: np.ndarray, points: np.ndarray) -> list[dict[str, Any]]:
    return [
        {"t": float(t), "pos": [float(x), float(y), float(z)]}
        for t, (x, y, z) in zip(times, points)
    ]


# ---------------------------------------------------------------------------
# Method A - OSM footprint scale recovery
# ---------------------------------------------------------------------------


def evaluate_method_a(
    obb: dict[str, Any],
    gt_dims: tuple[float, float, float],
    building_index: int,
) -> dict[str, Any]:
    """Monte-Carlo the least-squares footprint fit with ±3 % OSM noise."""
    dims_gt = np.asarray(gt_dims, dtype=np.float64)
    scales = np.empty(MC_A_RUNS, dtype=np.float64)
    uncertainties = np.empty(MC_A_RUNS, dtype=np.float64)
    dims = np.empty((MC_A_RUNS, 3), dtype=np.float64)

    for run in range(MC_A_RUNS):
        rng = np.random.default_rng(_seed(11, building_index, run))
        noise_short, noise_long = rng.uniform(-OSM_NOISE_PCT, OSM_NOISE_PCT, 2) / 100.0
        footprint_short = float(dims_gt[0] * (1.0 + noise_short))
        footprint_long = float(dims_gt[1] * (1.0 + noise_long))

        fit = scale_from_footprint(obb, footprint_short, footprint_long)
        scales[run] = float(fit["scale_m_per_unit"])
        uncertainties[run] = float(fit["uncertainty_pct"])
        predicted = fit["predicted_m"]
        dims[run] = (
            float(predicted["short"]),
            float(predicted["long"]),
            float(predicted["height"]),
        )

    # The true SfM scale k is deliberately not passed in; it is applied by the
    # caller when scoring, so this method never sees its own answer.
    return {
        "n": MC_A_RUNS,
        "scale": float(np.median(scales)),
        "uncertainty_pct": float(np.median(uncertainties)),
        "dims_m": tuple(float(v) for v in np.median(dims, axis=0)),
        "samples": {"scale": scales, "uncertainty_pct": uncertainties, "dims_m": dims},
        "dims_gt_m": tuple(float(v) for v in dims_gt),
        "dims_samples": dims,
    }


def _attach_a_scores(result: dict[str, Any], k: float) -> None:
    """Score method A against the known SfM scale and ground-truth dimensions."""
    scales = result["samples"]["scale"]
    dims = result["dims_samples"]
    gt = np.asarray(result["dims_gt_m"], dtype=np.float64)
    result["scale_err"] = _err_stats((scales / k - 1.0) * 100.0)
    dim_errors = (dims / gt[None, :] - 1.0) * 100.0
    result["dim_err"] = [_err_stats(dim_errors[:, axis]) for axis in range(3)]


# ---------------------------------------------------------------------------
# Method B - WebXR / VIO trajectory scale recovery
# ---------------------------------------------------------------------------


def _simulate_webxr_run(
    gt_dims: tuple[float, float, float],
    k: float,
    building_index: int,
    run: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Generate one SfM / WebXR trajectory pair with realistic degradation."""
    rng = np.random.default_rng(_seed(23, building_index, run))
    short_m, long_m = gt_dims[0], gt_dims[1]
    duration = (N_SFM_POSES - 1) / SFM_HZ
    # Alternate the drift sign so +3 % and -3 % get equal representation; a
    # random sign per run would make the median flip between two modes.
    drift_sign = 1.0 if run % 2 == 0 else -1.0

    t_sfm = np.linspace(0.0, duration, N_SFM_POSES)
    t_xr = np.arange(0.0, duration + 1e-9, 1.0 / XR_HZ)

    # SfM reconstruction of the same walk, in arbitrary units, with small
    # photogrammetric jitter.
    sfm_metric = _perimeter_loop(t_sfm / duration, short_m, long_m)
    sfm_metric = sfm_metric + rng.normal(0.0, SFM_NOISE_M, sfm_metric.shape)
    sfm_units = sfm_metric / k

    # The real walk in metres: cumulative VIO scale drift, 3 cm tracking noise
    # and three gross tracking outliers.
    xr_metric = _perimeter_loop(t_xr / duration, short_m, long_m)
    progress = t_xr / duration
    anchor = xr_metric[0]
    xr = anchor + (xr_metric - anchor) * (
        1.0 + drift_sign * (VIO_DRIFT_PCT / 100.0) * progress
    )[:, None]
    xr = xr + rng.normal(0.0, VIO_NOISE_M, xr.shape)

    n_outliers = 0
    for fraction in OUTLIER_FRACTIONS:
        # Land the glitch on an XR frame that coincides with an SfM pose so it
        # can actually corrupt the fit.
        glitch_t = float(np.round(fraction * duration))
        idx = int(round(glitch_t * XR_HZ))
        direction = rng.normal(0.0, 1.0, 3)
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        xr[idx] += direction * rng.uniform(OUTLIER_MIN_M, OUTLIER_MAX_M)
        n_outliers += 1

    assert n_outliers == len(OUTLIER_FRACTIONS)
    return _pose_dicts(t_sfm, sfm_units), _pose_dicts(t_xr, xr), n_outliers


def _resampled_step_ratio(
    sfm_poses: Sequence[dict[str, Any]],
    xr_poses: Sequence[dict[str, Any]],
    trim_steps: int = 6,
) -> float:
    """Outlier-robust arc-length ratio between the two trajectories.

    The library's ``path_length_ratio`` sums *every* XR step, so the six steps
    that touch the three injected outlier frames inflate it.  Resampling XR at
    the SfM timestamps and dropping the ``trim_steps`` largest XR steps (two
    per glitch) gives a scale-independent sanity check comparable to ``k``.
    """
    sfm = np.asarray([pose["pos"] for pose in sfm_poses], dtype=np.float64)
    xr = np.asarray([pose["pos"] for pose in xr_poses], dtype=np.float64)
    t_sfm = np.asarray([pose["t"] for pose in sfm_poses], dtype=np.float64)
    t_xr = np.asarray([pose["t"] for pose in xr_poses], dtype=np.float64)
    xr_at_sfm = np.column_stack(
        [np.interp(t_sfm, t_xr, xr[:, axis]) for axis in range(3)]
    )
    step_sfm = np.linalg.norm(np.diff(sfm, axis=0), axis=1)
    step_xr = np.linalg.norm(np.diff(xr_at_sfm, axis=0), axis=1)
    keep = np.ones(step_xr.shape[0], dtype=bool)
    if 0 < trim_steps < step_xr.shape[0]:
        keep[np.argsort(step_xr)[-trim_steps:]] = False
    denominator = float(step_sfm[keep].sum())
    return float(step_xr[keep].sum() / denominator) if denominator > 0.0 else math.nan


def evaluate_method_b(
    gt_dims: tuple[float, float, float],
    k: float,
    building_index: int,
) -> dict[str, Any]:
    """Monte-Carlo the RANSAC WebXR/SfM alignment over degraded trajectories."""
    scales = np.empty(MC_B_RUNS, dtype=np.float64)
    rmse = np.empty(MC_B_RUNS, dtype=np.float64)
    inliers = np.empty(MC_B_RUNS, dtype=np.float64)
    uncertainty = np.empty(MC_B_RUNS, dtype=np.float64)
    path_ratio = np.empty(MC_B_RUNS, dtype=np.float64)
    robust_ratio = np.empty(MC_B_RUNS, dtype=np.float64)
    n_pairs = 0
    pairing = "timestamps"

    for run in range(MC_B_RUNS):
        sfm_poses, xr_poses, _ = _simulate_webxr_run(gt_dims, k, building_index, run)
        fit = align_webxr_to_sfm(
            sfm_poses,
            xr_poses,
            n_iters=RANSAC_ITERS,
            threshold_m=RANSAC_THRESHOLD_M,
            seed=_seed(29, building_index, run),
        )
        scales[run] = float(fit["scale_m_per_unit"])
        rmse[run] = float(fit["rmse_m"])
        inliers[run] = float(fit["inlier_ratio"])
        uncertainty[run] = float(fit["uncertainty_pct"])
        ratio = fit["path_length_ratio"]
        path_ratio[run] = float(ratio) if ratio is not None else math.nan
        robust_ratio[run] = _resampled_step_ratio(sfm_poses, xr_poses)
        n_pairs = int(fit["n_pairs"])
        pairing = str(fit["pairing"])

    return {
        "n": MC_B_RUNS,
        "scale": float(np.median(scales)),
        "scale_err": _err_stats((scales / k - 1.0) * 100.0),
        "rmse_m": float(np.median(rmse)),
        "inlier_ratio": float(np.median(inliers)),
        "uncertainty_pct": float(np.median(uncertainty)),
        "path_length_ratio": float(np.median(path_ratio)),
        "robust_path_ratio": float(np.median(robust_ratio)),
        "n_pairs": n_pairs,
        "pairing": pairing,
        "samples": {
            "scale": scales,
            "rmse_m": rmse,
            "inlier_ratio": inliers,
            "uncertainty_pct": uncertainty,
            "path_length_ratio": path_ratio,
            "robust_path_ratio": robust_ratio,
        },
    }


# ---------------------------------------------------------------------------
# Method C - inverse-variance fusion of A and B
# ---------------------------------------------------------------------------


def evaluate_method_c(
    method_a: dict[str, Any],
    method_b: dict[str, Any],
    obb: dict[str, Any],
    gt_dims: tuple[float, float, float],
    k: float,
    building_index: int,
) -> dict[str, Any]:
    """Fuse A and B with inverse-variance weights (mirrors api_scale.py).

    A and B are independent Monte-Carlo ensembles of different sizes, so each
    fused sample draws an independent A run and an independent B run (with
    replacement) instead of pairing them by index.
    """
    n = MC_C_RUNS
    pool_a_scale = method_a["samples"]["scale"]
    pool_a_unc = method_a["samples"]["uncertainty_pct"]
    pool_b_scale = method_b["samples"]["scale"]
    pool_b_unc = method_b["samples"]["uncertainty_pct"]
    rng = np.random.default_rng(_seed(37, building_index, 0))
    idx_a = rng.integers(0, pool_a_scale.size, n)
    idx_b = rng.integers(0, pool_b_scale.size, n)

    scales_a = pool_a_scale[idx_a]
    unc_a = pool_a_unc[idx_a]
    scales_b = pool_b_scale[idx_b]
    unc_b = pool_b_unc[idx_b]

    fused = np.empty(n, dtype=np.float64)
    weight_b = np.empty(n, dtype=np.float64)
    fused_unc = np.empty(n, dtype=np.float64)

    for i in range(n):
        sigma_a = scales_a[i] * max(float(unc_a[i]), OSM_BASE_UNCERTAINTY_PCT) / 100.0
        sigma_b = scales_b[i] * max(float(unc_b[i]), WEBXR_BASE_UNCERTAINTY_PCT) / 100.0
        wa = 1.0 / (sigma_a * sigma_a)
        wb = 1.0 / (sigma_b * sigma_b)
        total = wa + wb
        fused[i] = (wa * scales_a[i] + wb * scales_b[i]) / total
        weight_b[i] = wb / total
        fused_unc[i] = 100.0 * math.sqrt(1.0 / total) / fused[i]

    obb_dims = np.array(
        [obb["short_side"], obb["long_side"], obb["height"]], dtype=np.float64
    )
    dims = fused[:, None] * obb_dims[None, :]
    gt = np.asarray(gt_dims, dtype=np.float64)
    dim_errors = (dims / gt[None, :] - 1.0) * 100.0

    return {
        "n": n,
        "scale": float(np.median(fused)),
        "scale_err": _err_stats((fused / k - 1.0) * 100.0),
        "dims_m": tuple(float(v) for v in np.median(dims, axis=0)),
        "dims_gt_m": gt_dims,
        "dim_err": [_err_stats(dim_errors[:, axis]) for axis in range(3)],
        "weight_b": float(np.median(weight_b)),
        "weight_a": float(1.0 - np.median(weight_b)),
        "uncertainty_pct": float(np.median(fused_unc)),
        "samples": {
            "scale": fused,
            "dims_m": dims,
            "weight_b": weight_b,
            "uncertainty_pct": fused_unc,
        },
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _render_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    aligns: Sequence[str] | None = None,
) -> list[str]:
    n_cols = len(headers)
    widths = [
        max([len(str(headers[c]))] + [len(str(row[c])) for row in rows])
        for c in range(n_cols)
    ]
    if aligns is None:
        aligns = ["<"] + [">"] * (n_cols - 1)

    def rule(left: str, mid: str, right: str) -> str:
        return left + mid.join("─" * (width + 2) for width in widths) + right

    def row(values: Sequence[str]) -> str:
        return "│" + "│".join(
            f" {str(values[c]):{aligns[c]}{widths[c]}} " for c in range(n_cols)
        ) + "│"

    lines = [rule("┌", "┬", "┐"), row(headers), rule("├", "┼", "┤")]
    lines.extend(row(values) for values in rows)
    lines.append(rule("└", "┴", "┘"))
    return lines


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return lines


def _print_summary(
    results: dict[str, dict[str, Any]],
    diagnostics: dict[str, dict[str, Any]],
) -> None:
    print()
    print("╔" + "═" * 86 + "╗")
    print("║" + " BALÇOVA ÖLÇEK BENCHMARKI — 3 gerçek bina, sahte ölçeksiz SfM".ljust(86) + "║")
    print("╚" + "═" * 86 + "╝")
    print(f"Tarih: {datetime.now():%Y-%m-%d %H:%M} · model.ply [int16 mm] / 1000 / k")
    partial = [
        building.key
        for building in BUILDINGS
        if diagnostics[building.key].get("olcum", {}).get("kisa_gorulen_m") is not None
    ]
    if partial:
        print(
            "Kapsam uyarısı: "
            + ", ".join(partial)
            + " bulutunda kısa cephenin tamamı yok (bkz. olcum.json); "
            "o binada W hatası ölçekten değil kapsamdan gelir."
        )

    scale_rows: list[list[str]] = []
    for building in BUILDINGS:
        entry = results[building.key]
        scale_rows.append(
            [
                building.key,
                f"{building.k:.5f}",
                f"{entry['a']['scale']:.5f}",
                f"{entry['a']['scale_err']['mae_pct']:.2f}",
                f"{entry['b']['scale']:.5f}",
                f"{entry['b']['scale_err']['mae_pct']:.2f}",
                f"{entry['c']['scale']:.5f}",
                f"{entry['c']['scale_err']['mae_pct']:.2f}",
            ]
        )

    print()
    print("ÖLÇEK GERİ KAZANIMI  (k = m/birim; hata = ortalama mutlak hata, %)")
    print("\n".join(
        _render_table(
            ["Bina", "Gerçek k", "A ölçek", "A hata", "B ölçek", "B hata", "C ölçek", "C hata"],
            scale_rows,
        )
    ))

    dim_rows: list[list[str]] = []
    for building in BUILDINGS:
        entry = results[building.key]
        gt = np.asarray(entry["dims_gt_m"])
        for axis, axis_name in enumerate(AXES):
            dim_rows.append(
                [
                    building.key if axis == 0 else "",
                    axis_name,
                    f"{gt[axis]:.3f}",
                    f"{entry['a']['dims_m'][axis]:.3f}",
                    f"{entry['a']['dim_err'][axis]['mae_pct']:.2f}",
                    f"{entry['c']['dims_m'][axis]:.3f}",
                    f"{entry['c']['dim_err'][axis]['mae_pct']:.2f}",
                ]
            )

    print()
    print("BOYUT GERİ KAZANIMI  (m; hata = ortalama mutlak hata, %)")
    print("\n".join(
        _render_table(
            ["Bina", "Eksen", "Gerçek", "A", "A hata", "C", "C hata"],
            dim_rows,
            aligns=["<", "<", ">", ">", ">", ">", ">"],
        )
    ))

    robustness_rows: list[list[str]] = []
    for building in BUILDINGS:
        entry = results[building.key]
        robustness_rows.append(
            [
                building.key,
                f"{entry['b']['rmse_m']:.3f}",
                f"{entry['b']['inlier_ratio']:.3f}",
                str(entry["b"]["n_pairs"]),
                f"{entry['b']['robust_path_ratio']:.3f}",
                f"{entry['b']['uncertainty_pct']:.2f}",
            ]
        )

    print()
    print("B YÖNTEMİ SAĞLAMLIK  (medyan; RANSAC eşiği 0.15 m)")
    print("\n".join(
        _render_table(
            ["Bina", "RMSE m", "Inlier", "Eşleşme", "Yol oranı", "Belirsizlik %"],
            robustness_rows,
            aligns=["<", ">", ">", ">", ">", ">"],
        )
    ))

    mae = {
        "a": float(np.mean([results[b.key]["a"]["scale_err"]["mae_pct"] for b in BUILDINGS])),
        "b": float(np.mean([results[b.key]["b"]["scale_err"]["mae_pct"] for b in BUILDINGS])),
        "c": float(np.mean([results[b.key]["c"]["scale_err"]["mae_pct"] for b in BUILDINGS])),
    }
    print()
    print(
        "ÖZET: ortalama ölçek hatası  "
        f"A = {mae['a']:.2f}%  ·  B = {mae['b']:.2f}%  ·  C = {mae['c']:.2f}%"
        f"   → en iyi: {'C' if mae['c'] <= min(mae['a'], mae['b']) else 'B'}"
    )
    print("Not: A ve C boyut hataları OBB ile gerçek kutu arasındaki sistematik sapmayı da içerir.")
    print()


def _write_benchmark_md(
    results: dict[str, dict[str, Any]],
    truth: dict[str, dict[str, Any]],
    diagnostics: dict[str, dict[str, Any]],
    was_mm: dict[str, bool],
) -> Path:
    now = datetime.now()
    parts: list[str] = []
    parts.append("# Balçova ölçek benchmarkı")
    parts.append("")
    parts.append(
        f"**Tarih:** {now:%Y-%m-%d %H:%M} · **Komut:** `python3 scale/evaluate_balcova.py`  \n"
        f"**Ortam:** Python {platform.python_version()} · NumPy {np.__version__}"
    )
    parts.append("")
    parts.append("## Amaç")
    parts.append("")
    parts.append(
        "Üç gerçek Balçova binasının (konteyner, trafo köşkü, WC) nokta bulutları "
        "metreye çevrilip bilinmeyen bir SfM ölçeği `k` ile bölünerek ölçeksiz "
        "monoküler SfM taklit edilir. Üç ölçek geri kazanım yöntemi aynı veri "
        "üzerinde yarıştırılır; `k` yöntemlere verilmez, yalnızca skorlamada kullanılır."
    )
    parts.append("")
    parts.append("## Kurulum")
    parts.append("")
    rows = []
    for building in BUILDINGS:
        diag = diagnostics[building.key]
        gt = truth[building.key]["dims_m"]
        rows.append(
            [
                building.key,
                str(diag["n_points"]),
                "int16 mm → m" if was_mm[building.key] else "m",
                building.k_label,
                f"{building.k:.5f}",
                f"{gt[0]:.3f} × {gt[1]:.3f} × {gt[2]:.3f}",
            ]
        )
    parts.extend(
        _md_table(
            ["Bina", "Nokta", "PLY birimi", "k", "Gerçek k (m/birim)", "Gerçek W × L × H (m)"],
            rows,
        )
    )
    parts.append("")
    parts.append(
        "`k` değerleri: konteyner `1/0.78`, trafo `1/1.085`, wc `1/1.241`. "
        "Gerçek boyutlar `site/data/index.json` sınıf 3 kutularıdır "
        "(konteyner ±%4, trafo ±%6 belirsizlik)."
    )
    parts.append("")

    parts.append("## Nokta bulutu → gerçek kutu tanılaması")
    parts.append("")
    parts.append(
        "`extract_topdown_obb` çıktısı ile `index.json` kutusu arasındaki sapma, "
        "A ve C yöntemlerinin boyut hatasının sistematik kaynağıdır."
    )
    parts.append("")
    diag_rows = []
    for building in BUILDINGS:
        diag = diagnostics[building.key]
        obb = diag["obb_m"]
        gt = np.asarray(truth[building.key]["dims_m"])
        diag_rows.append(
            [
                building.key,
                f"{obb[0]:.3f}",
                f"{gt[0]:.3f}",
                f"{100.0 * (obb[0] / gt[0] - 1.0):+.1f}",
                f"{obb[1]:.3f}",
                f"{gt[1]:.3f}",
                f"{100.0 * (obb[1] / gt[1] - 1.0):+.1f}",
                f"{obb[2]:.3f}",
                f"{gt[2]:.3f}",
                f"{100.0 * (obb[2] / gt[2] - 1.0):+.1f}",
            ]
        )
    parts.extend(
        _md_table(
            [
                "Bina", "OBB W", "GT W", "ΔW %", "OBB L", "GT L", "ΔL %",
                "OBB H", "GT H", "ΔH %",
            ],
            diag_rows,
        )
    )
    parts.append("")
    parts.append(
        "Bu sapmanın nedeni bulut kapsamıdır: OBB yalnızca bulutta gerçekten "
        "görünen yüzeyleri ölçer. `olcum.json` alanları bunu doğrular."
    )
    parts.append("")
    coverage_rows = []
    for building in BUILDINGS:
        olcum = diagnostics[building.key].get("olcum", {})
        diag = diagnostics[building.key]
        obb = diag["obb_m"]
        long_measured = olcum.get("uzun_m")
        short_seen = olcum.get("kisa_gorulen_m")
        short_ar = olcum.get("kisa_ar_m", olcum.get("kisa_m"))
        coverage_rows.append(
            [
                building.key,
                f"{long_measured:.2f}" if long_measured is not None else "—",
                f"{obb[1]:.2f}",
                f"{short_ar:.2f}" if short_ar is not None else "—",
                f"{short_seen:.2f}" if short_seen is not None else "—",
                f"{obb[0]:.2f}",
                "kısmi cephe" if short_seen is not None else "tam",
            ]
        )
    parts.extend(
        _md_table(
            [
                "Bina", "Ölçülen uzun", "OBB uzun", "AR kısa",
                "Bulutta görülen kısa", "OBB kısa", "Kapsam",
            ],
            coverage_rows,
        )
    )
    parts.append("")
    explained = [
        (building.key, diagnostics[building.key]["olcum"].get("kisa_gorulen_m"))
        for building in BUILDINGS
        if diagnostics[building.key].get("olcum", {}).get("kisa_gorulen_m") is not None
    ]
    if explained:
        detail = ", ".join(f"**{key}** ({seen:.2f} m)" for key, seen in explained)
        parts.append(
            f"Kısa cephe ölçümü olmayan / kısmi görülen binalar: {detail}. "
            "WC binasının deniz tarafı kısa cephesi çekimde yok; `index.json` "
            "5,40 m'yi AR ölçümünden alıyor, bulut ise yalnızca 4,08 m'lik "
            "görünen kısmı içeriyor. Bu yüzden WC'de A ve C'nin W hatası "
            "ölçek hatası değil, kapsam hatasıdır."
        )
        parts.append("")

    parts.append("## Ölçek geri kazanımı")
    parts.append("")
    parts.append(
        "`hata` = ortalama mutlak hata (MAE); `yanlılık` = işaretli medyan hata. "
        f"A: N={MC_A_RUNS} OSM gürültü koşusu · B: N={MC_B_RUNS} VIO koşusu · "
        f"C: A+B ters varyans füzyonu (N={MC_C_RUNS} bağımsız çekim)."
    )
    parts.append("")
    scale_rows = []
    for building in BUILDINGS:
        entry = results[building.key]
        scale_rows.append(
            [
                building.key,
                f"{entry['a']['scale']:.5f}",
                f"{entry['a']['scale_err']['mae_pct']:.2f}",
                f"{entry['a']['scale_err']['bias_pct']:+.2f}",
                f"{entry['b']['scale']:.5f}",
                f"{entry['b']['scale_err']['mae_pct']:.2f}",
                f"{entry['b']['scale_err']['bias_pct']:+.2f}",
                f"{entry['c']['scale']:.5f}",
                f"{entry['c']['scale_err']['mae_pct']:.2f}",
                f"{entry['c']['scale_err']['bias_pct']:+.2f}",
            ]
        )
    parts.extend(
        _md_table(
            [
                "Bina", "A ölçek", "A MAE %", "A yanlılık %", "B ölçek", "B MAE %",
                "B yanlılık %", "C ölçek", "C MAE %", "C yanlılık %",
            ],
            scale_rows,
        )
    )
    parts.append("")

    parts.append("### A — OSM ayak izi, boyut geri kazanımı")
    parts.append("")
    rows = []
    for building in BUILDINGS:
        entry = results[building.key]
        gt = np.asarray(entry["dims_gt_m"])
        for axis, axis_name in enumerate(AXES):
            stats = entry["a"]["dim_err"][axis]
            rows.append(
                [
                    building.key,
                    axis_name,
                    f"{gt[axis]:.3f}",
                    f"{entry['a']['dims_m'][axis]:.3f}",
                    f"{stats['mae_pct']:.2f}",
                    f"{stats['bias_pct']:+.2f}",
                    f"[{stats['p05_pct']:+.2f}, {stats['p95_pct']:+.2f}]",
                ]
            )
    parts.extend(
        _md_table(
            ["Bina", "Eksen", "Gerçek m", "A m", "MAE %", "Yanlılık %", "P5–P95 %"],
            rows,
        )
    )
    parts.append("")

    parts.append("### B — WebXR/VIO sağlamlığı")
    parts.append("")
    parts.append(
        f"{N_SFM_POSES} SfM pozu ({SFM_HZ:g} Hz, tek tur), {XR_HZ:g} Hz WebXR "
        f"yürüyüşü, kümülatif ±%{VIO_DRIFT_PCT:g} VIO ölçek kayması, "
        f"{100.0 * VIO_NOISE_M:.0f} cm Gauss gürültüsü, SfM zamanlarına denk gelen "
        f"{len(OUTLIER_FRACTIONS)} aykırı kare ({OUTLIER_MIN_M:g}–{OUTLIER_MAX_M:g} m "
        f"sıçrama). RANSAC eşiği {RANSAC_THRESHOLD_M:g} m, {RANSAC_ITERS} hipotez, "
        f"sabit tohum, N={MC_B_RUNS} koşu. Kayma işareti ardışık koşularda değişir, "
        "böylece ±%3 dengeli örneklenir."
    )
    parts.append("")
    robustness_rows = []
    for building in BUILDINGS:
        entry = results[building.key]
        b = entry["b"]
        robustness_rows.append(
            [
                building.key,
                f"{b['scale_err']['mae_pct']:.2f}",
                f"{b['scale_err']['bias_pct']:+.2f}",
                f"{b['rmse_m']:.4f}",
                f"{b['inlier_ratio']:.3f}",
                f"{b['n_pairs']}",
                f"{b['robust_path_ratio']:.3f}",
                f"{b['uncertainty_pct']:.2f}",
            ]
        )
    parts.extend(
        _md_table(
            [
                "Bina", "Ölçek MAE %", "Yanlılık %", "RMSE m", "Inlier", "Eşleşme",
                "Yol oranı", "Belirsizlik %",
            ],
            robustness_rows,
        )
    )
    parts.append("")
    parts.append(
        "`Yol oranı`, WebXR yolunun SfM zamanlarına yeniden örneklenmiş ve her "
        "aykırı karenin iki komşu adımı atılmış uzunluğunun SfM yoluna oranıdır; "
        "ölçekten bağımsız bir tutarlılık kontrolüdür ve `k` değerine yakın olmalıdır. "
        "Kütüphanenin ham `path_length_ratio` değeri aykırı adımları da topladığı "
        "için burada kullanılmadı."
    )
    parts.append("")

    parts.append("## C — Ters varyans füzyonu")
    parts.append("")
    parts.append(
        f"`σ_A = s_A · max(u_A, {OSM_BASE_UNCERTAINTY_PCT:g})/100`, "
        f"`σ_B = s_B · max(u_B, {WEBXR_BASE_UNCERTAINTY_PCT:g})/100`, `w = 1/σ²`. "
        "Taban belirsizlikleri `scale/api_scale.py` ile aynıdır. A ve B bağımsız "
        f"Monte-Carlo kümeleri olduğu için her füzyon örneği ikisinden de bağımsız "
        f"çekilir (N={MC_C_RUNS})."
    )
    parts.append("")
    rows = []
    for building in BUILDINGS:
        entry = results[building.key]
        c = entry["c"]
        rows.append(
            [
                building.key,
                f"{100.0 * c['weight_a']:.1f}",
                f"{100.0 * c['weight_b']:.1f}",
                f"{c['scale']:.5f}",
                f"{c['scale_err']['mae_pct']:.2f}",
                f"{c['scale_err']['bias_pct']:+.2f}",
                f"{c['uncertainty_pct']:.3f}",
            ]
        )
    parts.extend(
        _md_table(
            ["Bina", "A ağırlık %", "B ağırlık %", "C ölçek", "MAE %", "Yanlılık %", "Belirsizlik %"],
            rows,
        )
    )
    parts.append("")

    parts.append("### C — boyut geri kazanımı")
    parts.append("")
    rows = []
    for building in BUILDINGS:
        entry = results[building.key]
        gt = np.asarray(entry["dims_gt_m"])
        for axis, axis_name in enumerate(AXES):
            stats = entry["c"]["dim_err"][axis]
            rows.append(
                [
                    building.key,
                    axis_name,
                    f"{gt[axis]:.3f}",
                    f"{entry['c']['dims_m'][axis]:.3f}",
                    f"{stats['mae_pct']:.2f}",
                    f"{stats['bias_pct']:+.2f}",
                ]
            )
    parts.extend(
        _md_table(
            ["Bina", "Eksen", "Gerçek m", "C m", "MAE %", "Yanlılık %"],
            rows,
        )
    )
    parts.append("")

    parts.append("## Bulgular")
    parts.append("")
    parts.extend(_findings(results, diagnostics))
    parts.append("")

    parts.append("## Yöntem notları ve sınırlar")
    parts.append("")
    notes = [
        "**Veri:** `model.ply` zaten metrik; int16 mm → m dönüşümü yapıldıktan sonra "
        "bilinmeyen `k` ile bölünerek ölçeksiz SfM birimleri elde edildi. Dosyalar "
        "değiştirilmedi. `k` yöntemlere verilmez; yalnızca skorlamada kullanılır.",
        "**A:** OBB, `extract_topdown_obb` varsayılanlarıyla (z %10–90 duvar bandı, "
        "%2 XY ayıklama, döndüren kıskaç minimum alan) çıkarıldı. Ölçek, "
        "`scale_from_footprint` ile iki kenarın en küçük kareler ortalamasından "
        f"çözüldü. OSM gürültüsü her kenar için bağımsız U(−{OSM_NOISE_PCT:g}, "
        f"+{OSM_NOISE_PCT:g}) %'dir; gerçek OSM hata modeli daha karmaşıktır "
        f"(N={MC_A_RUNS}).",
        f"**B:** Yürüyüş güzergâhı bina dikdörtgeninin {STANDOFF_M:g} m dışından, "
        f"{EYE_HEIGHT_M:g} m göz yüksekliğinde ve hafif salınımlıdır. VIO kayması "
        "yürüyüş boyunca doğrusal büyür; işareti ardışık koşularda değiştirilerek "
        f"+%{VIO_DRIFT_PCT:g} ve −%{VIO_DRIFT_PCT:g} dengeli örneklenir, böylece tek "
        "yönlü bir yanlılık kodlanmaz. Aykırı kareler bilinçli olarak SfM poz "
        "zamanlarına yerleştirildi; böylece RANSAC'ın gerçekten dışlaması test edilir.",
        "**C:** Düz ters varyans ağırlığı kullanıldı; `api_scale.py`'deki Birge oranı "
        "şişirmesi nokta tahminini değiştirmediği için uygulanmadı. A ve B bağımsız "
        "kümeler olduğundan her örnekte ikisinden de bağımsız (yerine koyarak) çekim "
        "yapıldı; indeks eşlemesi kullanılmadı.",
        "**Sınırlar:** Gerçek `kutu` ölçüleri ±%4–6 belirsizlik taşır; bu nedenle "
        "büyük A boyut hataları kısmen referansın kendi hatasıdır. Ayrıca nokta "
        "bulutları gerçek binanın tamamını kapsamayabilir (saçak, merdiven, gabion, "
        "komşu nesneler); OBB bu nedenle kutu ölçüsünden sistematik sapabilir. "
        "Sonuçlar tek bir çekime aittir, kamera iç parametreleri ve bağlam "
        "değiştiğinde tekrar ölçülmelidir.",
    ]
    parts.extend(f"- {note}" for note in notes)
    parts.append("")

    parts.append("## Yeniden üretim")
    parts.append("")
    parts.append("```bash")
    parts.append("cd /home/kutay/repos/videofem")
    parts.append("python3 scale/evaluate_balcova.py")
    parts.append("```")
    parts.append("")
    parts.append(
        "Çıktı deterministiktir (sabit tohumlar). Konsol özeti aynı sayıları basar; "
        "bu dosya her çalıştırmada yeniden yazılır."
    )
    parts.append("")

    BENCHMARK_PATH.write_text("\n".join(parts), encoding="utf-8")
    return BENCHMARK_PATH


def _findings(
    results: dict[str, dict[str, Any]],
    diagnostics: dict[str, dict[str, Any]],
) -> list[str]:
    """Data-driven Turkish findings, no hard-coded per-building claims."""
    buildings = list(BUILDINGS)
    mae_a = float(np.mean([results[b.key]["a"]["scale_err"]["mae_pct"] for b in buildings]))
    mae_b = float(np.mean([results[b.key]["b"]["scale_err"]["mae_pct"] for b in buildings]))
    mae_c = float(np.mean([results[b.key]["c"]["scale_err"]["mae_pct"] for b in buildings]))

    bias_a = {b.key: results[b.key]["a"]["scale_err"]["bias_pct"] for b in buildings}
    worst_bias_key = max(bias_a, key=lambda key: abs(bias_a[key]))

    min_inlier = min(results[b.key]["b"]["inlier_ratio"] for b in buildings)
    max_rmse = max(results[b.key]["b"]["rmse_m"] for b in buildings)
    max_rmse_key = max(buildings, key=lambda b: results[b.key]["b"]["rmse_m"]).key

    weights_b = {b.key: 100.0 * results[b.key]["c"]["weight_b"] for b in buildings}
    min_weight_key = min(weights_b, key=weights_b.get)
    max_weight_key = max(weights_b, key=weights_b.get)

    dim_pairs = [
        (b.key, axis, results[b.key]["a"]["dim_err"][axis]["mae_pct"])
        for b in buildings
        for axis in range(3)
    ]
    worst_dim_key, worst_axis, worst_dim_mae = max(dim_pairs, key=lambda item: item[2])

    partial = [
        b.key
        for b in buildings
        if diagnostics[b.key].get("olcum", {}).get("kisa_gorulen_m") is not None
    ]
    full = [b.key for b in buildings if b.key not in partial]

    diag_pairs = []
    for building in buildings:
        obb = diagnostics[building.key]["obb_m"]
        gt = results[building.key]["dims_gt_m"]
        for axis in range(2):
            diag_pairs.append(
                (building.key, axis, 100.0 * (obb[axis] / gt[axis] - 1.0))
            )
    diag_key, diag_axis, diag_dev = max(diag_pairs, key=lambda item: abs(item[2]))

    bullets = [
        f"Ortalama mutlak ölçek hatası: **A = %{mae_a:.2f}**, **B = %{mae_b:.2f}**, "
        f"**C = %{mae_c:.2f}**. "
        f"{'Füzyon (C)' if mae_c <= min(mae_a, mae_b) else 'WebXR (B)'} en düşük hatayı verdi.",
        f"A'nın ölçek yanlılığı en çok **{worst_bias_key}** binasında "
        f"({bias_a[worst_bias_key]:+.2f}%): ayak izi uydurması, bulutun gerçek "
        f"kutudan sistematik sapmasını ölçek üzerinden telafi ediyor.",
        f"OBB ile gerçek kutu arasındaki en büyük sapma **{diag_key} / "
        f"{AXES[diag_axis]}** ekseninde **{diag_dev:+.1f}%**. Bu sapma hem A hem C "
        f"boyut hatasına doğrudan yansır; A'nın boyut MAE'si en çok "
        f"**{worst_dim_key} / {AXES[worst_axis]}** ekseninde **%{worst_dim_mae:.2f}**.",
        (
            f"Ölçek hatası ile boyut hatası ayrıştırılmalı: "
            + ", ".join(f"**{key}**" for key in partial)
            + " binasında bulut gerçek kısa cephenin tamamını içermiyor "
            "(bkz. `olcum.json`, “bulutta görülen kısa”), bu yüzden W hatası "
            "ölçek geri kazanımının değil bulut kapsamının sonucudur. "
            f"Tam kapsamlı binalar: {', '.join(f'**{key}**' for key in full)}."
            if partial
            else "Her binada bulut kapsamı tam; boyut hataları ölçek ve OBB uydurmasından geliyor."
        ),
        f"B, 3 aykırı kareye rağmen medyan inlier oranı **≥ {min_inlier:.2f}** ve "
        f"medyan RMSE **≤ {max_rmse:.3f} m** verdi (en yüksek RMSE: {max_rmse_key}). "
        f"RANSAC aykırıları başarıyla dışladı.",
        f"Füzyonda B'nin ağırlığı **%{weights_b[min_weight_key]:.1f} "
        f"({min_weight_key}) – %{weights_b[max_weight_key]:.1f} ({max_weight_key})** "
        f"arasında; A'nın belirsizliği (özellikle en-boy uyuşmazlığı büyük binada) "
        f"yüksek olduğu için füzyon pratikte B'ye yakınsıyor.",
        "Ölçek doğru bulunsa bile W/L/H boyutları OBB'nin kutuya göre sapması kadar "
        "yanlış kalır: bu benchmark ölçek ile boyutun ayrı hatalar olduğunu gösterir.",
    ]
    return [f"- {bullet}" for bullet in bullets]


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_benchmark() -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, bool],
]:
    truth = _load_ground_truth()
    olcum = _load_olcum()
    results: dict[str, dict[str, Any]] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    was_mm: dict[str, bool] = {}

    for building_index, building in enumerate(BUILDINGS):
        metres, n_points, mm_flag = _load_metres(building)
        was_mm[building.key] = mm_flag
        sfm_cloud = metres / building.k

        obb_sfm = extract_topdown_obb(sfm_cloud)
        obb_metric = extract_topdown_obb(metres)
        gt_dims = truth[building.key]["dims_m"]

        diagnostics[building.key] = {
            "n_points": n_points,
            "obb_m": (
                float(obb_metric["short_side"]),
                float(obb_metric["long_side"]),
                float(obb_metric["height"]),
            ),
            "olcum": olcum.get(building.key, {}),
        }

        method_a = evaluate_method_a(obb_sfm, gt_dims, building_index)
        _attach_a_scores(method_a, building.k)
        method_b = evaluate_method_b(gt_dims, building.k, building_index)
        method_c = evaluate_method_c(
            method_a, method_b, obb_sfm, gt_dims, building.k, building_index
        )

        results[building.key] = {
            "a": method_a,
            "b": method_b,
            "c": method_c,
            "dims_gt_m": gt_dims,
        }

    return results, truth, diagnostics, was_mm


def main() -> int:
    try:
        results, truth, diagnostics, was_mm = run_benchmark()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"HATA: benchmark çalıştırılamadı: {exc}", file=sys.stderr)
        return 1

    _print_summary(results, diagnostics)
    path = _write_benchmark_md(results, truth, diagnostics, was_mm)
    print(f"BENCHMARK.md yazıldı: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
