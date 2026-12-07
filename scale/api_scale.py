"""Metric scale estimation and multi-source fusion for VideoFEM.

Pure Python + NumPy implementation providing ``estimate_scale_payload(payload)``.
Supports:
  1. WebXR + SfM trajectory similarity alignment (delegates to
     ``scale.umeyama_webxr.align_webxr_to_sfm`` when available, with a built-in
     Umeyama Sim(3) fallback).
  2. Model bounding box (``model_bbox_units = [W, L, H]``) matched against an
     OSM building footprint (``osm_footprint_m = [short, long]``).
  3. IMU pedestrian dead-reckoning / camera-height fallback
     (``imu_fallback = {step_distance_m, camera_height_m}``).

Available estimates are fused with inverse-variance weighting (with Birge-ratio
variance inflation when multiple sources disagree).
"""

from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np

FEM_READY_MAX_UNCERTAINTY_PCT = 5.0
WEBXR_BASE_UNCERTAINTY_PCT = 1.5
OSM_BASE_UNCERTAINTY_PCT = 6.0
IMU_STEP_UNCERTAINTY_PCT = 15.0
IMU_CAM_HEIGHT_UNCERTAINTY_PCT = 12.0
IMU_COARSE_SPAN_UNCERTAINTY_PCT = 25.0
MAX_UNCERTAINTY_PCT = 80.0


def _as_positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number.")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and greater than 0.")
    return val


def _normalize_pose_records(poses: Any, name: str) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Convert a sequence of poses into ``[{"pos": [x, y, z], ...}]`` and an (N, 3) array."""
    if not isinstance(poses, (list, tuple)) or len(poses) == 0:
        raise ValueError(f"{name} must be a non-empty list of 3D poses.")

    records: list[dict[str, Any]] = []
    pts: list[list[float]] = []
    for idx, item in enumerate(poses):
        xyz: Any = None
        timestamp: float | None = None
        if isinstance(item, dict):
            if "t" in item and isinstance(item["t"], (int, float)) and not isinstance(item["t"], bool):
                t_val = float(item["t"])
                if not math.isfinite(t_val):
                    raise ValueError(f"{name}[{idx}]['t'] must be finite.")
                timestamp = t_val
            if "pos" in item:
                xyz = item["pos"]
            elif "position" in item:
                xyz = item["position"]
            elif "xyz" in item:
                xyz = item["xyz"]
            elif all(k in item for k in ("x", "y", "z")):
                xyz = [item["x"], item["y"], item["z"]]
            elif "t" in item and isinstance(item["t"], (list, tuple)) and len(item["t"]) == 3:
                xyz = item["t"]
        elif isinstance(item, (list, tuple)):
            if len(item) == 3 and not isinstance(item[0], (list, tuple)):
                xyz = item
            elif len(item) == 4 and all(
                isinstance(row, (list, tuple)) and len(row) == 4 for row in item
            ):
                # 4x4 homogeneous transform matrix: translation in last column
                xyz = [item[0][3], item[1][3], item[2][3]]
            elif len(item) == 16 and not isinstance(item[0], (list, tuple)):
                # Flattened 4x4 row-major matrix
                xyz = [item[3], item[7], item[11]]

        if xyz is None or not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
            raise ValueError(f"{name}[{idx}] must contain 3D coordinates.")
        row: list[float] = []
        for coord in xyz:
            if isinstance(coord, bool) or not isinstance(coord, (int, float)):
                raise ValueError(f"{name}[{idx}] contains a non-numeric coordinate.")
            fval = float(coord)
            if not math.isfinite(fval):
                raise ValueError(f"{name}[{idx}] contains a non-finite coordinate.")
            row.append(fval)
        pts.append(row)
        rec: dict[str, Any] = {"pos": row}
        if timestamp is not None:
            rec["t"] = timestamp
        records.append(rec)

    return records, np.asarray(pts, dtype=np.float64)


def _extract_positions(poses: Any, name: str) -> np.ndarray:
    """Convert a sequence of poses into an (N, 3) finite float64 array."""
    _, arr = _normalize_pose_records(poses, name)
    return arr


def _path_length(pts: np.ndarray) -> float:
    if pts.shape[0] < 2:
        return 0.0
    diffs = np.diff(pts, axis=0)
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def _builtin_umeyama_align(xr_pts: np.ndarray, sfm_pts: np.ndarray) -> dict[str, Any]:
    """Compute Sim(3) alignment mapping sfm_pts (units) -> xr_pts (meters).

    Minimizes sum_i || xr_i - (s * R @ sfm_i + t) ||^2 with R in SO(3), s > 0.
    """
    n = xr_pts.shape[0]
    if n < 3:
        raise ValueError("At least 3 pose pairs are required for Umeyama alignment.")

    mu_sfm = np.mean(sfm_pts, axis=0)
    mu_xr = np.mean(xr_pts, axis=0)
    x_c = sfm_pts - mu_sfm
    y_c = xr_pts - mu_xr

    var_x = float(np.mean(np.sum(x_c * x_c, axis=1)))
    var_y = float(np.mean(np.sum(y_c * y_c, axis=1)))
    if var_x <= 1e-12 or var_y <= 1e-12:
        raise ValueError("Degenerate pose trajectory with near-zero spatial variance.")

    cov = (y_c.T @ x_c) / float(n)
    u, d, vt = np.linalg.svd(cov)
    sign = np.ones(3, dtype=np.float64)
    if float(np.linalg.det(u) * np.linalg.det(vt)) < 0.0:
        sign[2] = -1.0

    rot = u @ np.diag(sign) @ vt
    scale = float(np.dot(d, sign) / var_x)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("Umeyama alignment produced a non-positive scale.")

    trans = mu_xr - scale * (rot @ mu_sfm)
    aligned = (scale * (sfm_pts @ rot.T)) + trans
    residuals = np.linalg.norm(xr_pts - aligned, axis=1)
    rmse_m = float(np.sqrt(np.mean(residuals * residuals)))
    rms_radius_m = math.sqrt(var_y)
    rel_err_pct = 100.0 * rmse_m / max(rms_radius_m, 1e-6)
    uncertainty_pct = min(
        MAX_UNCERTAINTY_PCT,
        max(WEBXR_BASE_UNCERTAINTY_PCT, math.hypot(WEBXR_BASE_UNCERTAINTY_PCT, rel_err_pct)),
    )

    return {
        "scale_m_per_unit": scale,
        "uncertainty_pct": uncertainty_pct,
        "rmse_m": rmse_m,
        "n_poses": int(n),
        "source": "builtin_umeyama",
    }


def _estimate_webxr_sfm(xr_poses: Any, sfm_poses: Any) -> dict[str, Any]:
    xr_records, xr_pts = _normalize_pose_records(xr_poses, "xr_poses")
    sfm_records, sfm_pts = _normalize_pose_records(sfm_poses, "sfm_poses")
    if xr_pts.shape[0] < 3 or sfm_pts.shape[0] < 3:
        raise ValueError("At least 3 pose pairs are required for WebXR/SfM alignment.")

    # Delegate to scale.umeyama_webxr.align_webxr_to_sfm when present.
    align_fn = None
    try:
        mod = importlib.import_module("scale.umeyama_webxr")
        align_fn = getattr(mod, "align_webxr_to_sfm", None)
    except ImportError:
        align_fn = None

    if callable(align_fn):
        try:
            raw_res = align_fn(sfm_poses=sfm_records, xr_poses=xr_records)
        except TypeError:
            raw_res = align_fn(sfm_records, xr_records)

        def _get(obj: Any, *keys: str) -> Any:
            for k in keys:
                if isinstance(obj, dict) and k in obj:
                    return obj[k]
                if hasattr(obj, k):
                    return getattr(obj, k)
            return None

        scale_val = _get(raw_res, "scale_m_per_unit", "scale", "s")
        if scale_val is not None:
            scale = _as_positive_float(scale_val, "webxr scale")
            rmse_val = _get(raw_res, "rmse_m", "rmse", "residual_m")
            rmse_m = (
                float(rmse_val)
                if isinstance(rmse_val, (int, float)) and math.isfinite(rmse_val)
                else None
            )
            unc_val = _get(raw_res, "uncertainty_pct", "scale_uncertainty_pct")
            if isinstance(unc_val, (int, float)) and math.isfinite(unc_val) and unc_val > 0:
                uncertainty_pct = min(
                    MAX_UNCERTAINTY_PCT,
                    max(WEBXR_BASE_UNCERTAINTY_PCT, float(unc_val)),
                )
            elif rmse_m is not None:
                rms_radius_m = float(
                    np.sqrt(np.mean(np.sum((xr_pts - np.mean(xr_pts, axis=0)) ** 2, axis=1)))
                )
                rel_err_pct = 100.0 * rmse_m / max(rms_radius_m, 1e-6)
                uncertainty_pct = min(
                    MAX_UNCERTAINTY_PCT,
                    max(WEBXR_BASE_UNCERTAINTY_PCT, math.hypot(WEBXR_BASE_UNCERTAINTY_PCT, rel_err_pct)),
                )
            else:
                uncertainty_pct = 2.5

            out: dict[str, Any] = {
                "scale_m_per_unit": scale,
                "uncertainty_pct": uncertainty_pct,
                "n_poses": int(_get(raw_res, "n_pairs") or min(xr_pts.shape[0], sfm_pts.shape[0])),
                "source": "scale.umeyama_webxr",
            }
            if rmse_m is not None:
                out["rmse_m"] = rmse_m
            for extra in ("inlier_ratio", "n_inliers", "pairing", "path_length_ratio"):
                val = _get(raw_res, extra)
                if val is not None:
                    out[extra] = val
            return out

    if xr_pts.shape[0] != sfm_pts.shape[0]:
        raise ValueError(
            f"xr_poses ({xr_pts.shape[0]}) and sfm_poses ({sfm_pts.shape[0]}) must have equal length."
        )
    return _builtin_umeyama_align(xr_pts, sfm_pts)


def _parse_bbox_units(raw: Any) -> tuple[float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError("model_bbox_units must be a 3-element list [W, L, H].")
    return (
        _as_positive_float(raw[0], "model_bbox_units[0]"),
        _as_positive_float(raw[1], "model_bbox_units[1]"),
        _as_positive_float(raw[2], "model_bbox_units[2]"),
    )


def _estimate_osm_footprint(bbox_units: tuple[float, float, float], osm_footprint_m: Any) -> dict[str, Any]:
    if not isinstance(osm_footprint_m, (list, tuple)) or len(osm_footprint_m) != 2:
        raise ValueError("osm_footprint_m must be a 2-element list [short, long].")
    o0 = _as_positive_float(osm_footprint_m[0], "osm_footprint_m[0]")
    o1 = _as_positive_float(osm_footprint_m[1], "osm_footprint_m[1]")
    o_short, o_long = (o0, o1) if o0 <= o1 else (o1, o0)

    m0, m1 = bbox_units[0], bbox_units[1]
    m_short, m_long = (m0, m1) if m0 <= m1 else (m1, m0)

    s_short = o_short / m_short
    s_long = o_long / m_long
    scale = math.sqrt(s_short * s_long)
    aspect_mismatch_pct = 100.0 * abs(s_short - s_long) / (2.0 * scale)
    uncertainty_pct = min(
        MAX_UNCERTAINTY_PCT,
        math.hypot(OSM_BASE_UNCERTAINTY_PCT, aspect_mismatch_pct),
    )

    return {
        "scale_m_per_unit": scale,
        "uncertainty_pct": uncertainty_pct,
        "scale_short": s_short,
        "scale_long": s_long,
        "aspect_mismatch_pct": aspect_mismatch_pct,
    }


def _fuse_estimates(estimates: list[tuple[str, float, float]]) -> tuple[float, float, dict[str, float], float]:
    """Inverse-variance fusion of (name, scale, uncertainty_pct) tuples.

    Returns (fused_scale, fused_uncertainty_pct, normalized_weights, chi2_reduced).
    """
    if len(estimates) == 1:
        name, scale, unc = estimates[0]
        return scale, unc, {name: 1.0}, 0.0

    weights: list[float] = []
    for _, scale, unc_pct in estimates:
        sigma = max(scale * (unc_pct / 100.0), 1e-12)
        weights.append(1.0 / (sigma * sigma))

    w_sum = sum(weights)
    fused_scale = sum(w * est[1] for w, est in zip(weights, estimates)) / w_sum
    stat_var = 1.0 / w_sum

    chi2 = sum(w * ((est[1] - fused_scale) ** 2) for w, est in zip(weights, estimates))
    dof = len(estimates) - 1
    chi2_reduced = chi2 / float(dof)
    # Birge ratio inflation when independent sensors disagree beyond their stated sigmas.
    inflated_var = stat_var * max(1.0, chi2_reduced)
    fused_sigma = math.sqrt(inflated_var)
    fused_unc_pct = min(MAX_UNCERTAINTY_PCT, 100.0 * fused_sigma / max(fused_scale, 1e-12))
    norm_weights = {est[0]: w / w_sum for w, est in zip(weights, estimates)}
    return fused_scale, fused_unc_pct, norm_weights, chi2_reduced


def _estimate_imu_fallback(
    imu_fallback: Any,
    sfm_pts: np.ndarray | None,
    bbox_units: tuple[float, float, float] | None,
) -> dict[str, Any]:
    if not isinstance(imu_fallback, dict):
        raise ValueError("imu_fallback must be a JSON object.")

    sub_estimates: list[tuple[str, float, float]] = []
    details: dict[str, Any] = {}

    step_dist = imu_fallback.get("step_distance_m")
    cam_height = imu_fallback.get("camera_height_m")
    sfm_path_units_raw = imu_fallback.get("sfm_path_units")
    sfm_cam_h_units_raw = imu_fallback.get("sfm_camera_height_units")

    if step_dist is not None:
        step_m = _as_positive_float(step_dist, "imu_fallback.step_distance_m")
        path_units: float | None = None
        path_source: str | None = None
        if sfm_path_units_raw is not None:
            path_units = _as_positive_float(sfm_path_units_raw, "imu_fallback.sfm_path_units")
            path_source = "sfm_path_units"
        elif sfm_pts is not None:
            plen = _path_length(sfm_pts)
            if plen > 1e-9:
                path_units = plen
                path_source = "sfm_poses_path"
        elif bbox_units is not None:
            path_units = max(bbox_units[0], bbox_units[1])
            path_source = "coarse_bbox_span"

        if path_units is not None and path_source is not None:
            s_step = step_m / path_units
            u_step = (
                IMU_COARSE_SPAN_UNCERTAINTY_PCT
                if path_source == "coarse_bbox_span"
                else IMU_STEP_UNCERTAINTY_PCT
            )
            sub_estimates.append(("step_distance", s_step, u_step))
            details["step_distance"] = {
                "scale_m_per_unit": s_step,
                "uncertainty_pct": u_step,
                "path_units": path_units,
                "path_source": path_source,
            }

    if cam_height is not None:
        cam_m = _as_positive_float(cam_height, "imu_fallback.camera_height_m")
        if sfm_cam_h_units_raw is not None:
            cam_u = _as_positive_float(sfm_cam_h_units_raw, "imu_fallback.sfm_camera_height_units")
            s_cam = cam_m / cam_u
            sub_estimates.append(("camera_height", s_cam, IMU_CAM_HEIGHT_UNCERTAINTY_PCT))
            details["camera_height"] = {
                "scale_m_per_unit": s_cam,
                "uncertainty_pct": IMU_CAM_HEIGHT_UNCERTAINTY_PCT,
                "sfm_camera_height_units": cam_u,
            }
        else:
            details["camera_height_m"] = cam_m

    if not sub_estimates:
        raise ValueError(
            "imu_fallback requires step_distance_m (with sfm_poses, sfm_path_units, or model_bbox_units) "
            "or camera_height_m with sfm_camera_height_units."
        )

    scale, unc_pct, _, _ = _fuse_estimates(sub_estimates)
    return {
        "scale_m_per_unit": scale,
        "uncertainty_pct": unc_pct,
        "sub_estimates": details,
    }


def estimate_scale_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Estimate metric scale (meters per model unit) from available sensor cues.

    Parameters
    ----------
    payload : dict
        Supported optional keys:
          - ``xr_poses`` and ``sfm_poses``: paired 3D pose sequences.
          - ``model_bbox_units``: ``[W, L, H]`` in model units.
          - ``osm_footprint_m``: ``[short, long]`` building footprint in meters.
          - ``imu_fallback``: ``{"step_distance_m": float, "camera_height_m": float, ...}``.

    Returns
    -------
    dict
        ``{scale_m_per_unit, method, uncertainty_pct, fem_ready, dimensions_m, breakdown}``.
    """
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")

    bbox_units: tuple[float, float, float] | None = None
    if payload.get("model_bbox_units") is not None:
        bbox_units = _parse_bbox_units(payload["model_bbox_units"])

    sfm_pts: np.ndarray | None = None
    if payload.get("sfm_poses") is not None:
        sfm_pts = _extract_positions(payload["sfm_poses"], "sfm_poses")

    estimates: list[tuple[str, float, float]] = []
    breakdown: dict[str, Any] = {}

    has_xr = payload.get("xr_poses") is not None
    has_sfm = payload.get("sfm_poses") is not None
    if has_xr and has_sfm:
        xr_res = _estimate_webxr_sfm(payload["xr_poses"], payload["sfm_poses"])
        estimates.append(("webxr_umeyama", xr_res["scale_m_per_unit"], xr_res["uncertainty_pct"]))
        breakdown["webxr_umeyama"] = xr_res
    elif has_xr and not has_sfm:
        raise ValueError("xr_poses requires sfm_poses for WebXR/SfM alignment.")

    has_osm = payload.get("osm_footprint_m") is not None
    if has_osm:
        if bbox_units is None:
            raise ValueError("osm_footprint_m requires model_bbox_units ([W, L, H]).")
        osm_res = _estimate_osm_footprint(bbox_units, payload["osm_footprint_m"])
        estimates.append(("osm_footprint", osm_res["scale_m_per_unit"], osm_res["uncertainty_pct"]))
        breakdown["osm_footprint"] = osm_res

    if payload.get("imu_fallback") is not None:
        imu_res = _estimate_imu_fallback(payload["imu_fallback"], sfm_pts, bbox_units)
        estimates.append(("imu_fallback", imu_res["scale_m_per_unit"], imu_res["uncertainty_pct"]))
        breakdown["imu_fallback"] = imu_res

    if not estimates:
        raise ValueError(
            "No usable scale source provided. Supply xr_poses+sfm_poses, "
            "model_bbox_units+osm_footprint_m, or imu_fallback."
        )

    fused_scale, fused_unc_pct, norm_weights, chi2_reduced = _fuse_estimates(estimates)
    for name, weight in norm_weights.items():
        breakdown[name]["weight"] = round(float(weight), 6)

    method_names = [name for name, _, _ in estimates]
    method = method_names[0] if len(method_names) == 1 else "fused:" + "+".join(method_names)
    fem_ready = bool(fused_unc_pct <= FEM_READY_MAX_UNCERTAINTY_PCT)

    dimensions_m: dict[str, float] | None = None
    if bbox_units is not None:
        dimensions_m = {
            "width_m": round(float(bbox_units[0] * fused_scale), 4),
            "length_m": round(float(bbox_units[1] * fused_scale), 4),
            "height_m": round(float(bbox_units[2] * fused_scale), 4),
        }

    breakdown["fusion"] = {
        "n_sources": len(estimates),
        "chi2_reduced": round(float(chi2_reduced), 6),
        "fem_ready_threshold_pct": FEM_READY_MAX_UNCERTAINTY_PCT,
    }

    return {
        "scale_m_per_unit": round(float(fused_scale), 6),
        "method": method,
        "uncertainty_pct": round(float(fused_unc_pct), 4),
        "fem_ready": fem_ready,
        "dimensions_m": dimensions_m,
        "breakdown": breakdown,
    }
