"""Metric alignment of WebXR trajectories with SfM reconstructions.

Public API
----------
``umeyama_sim3``
    Closed-form least-squares 3-D similarity transform (Umeyama, 1991).
``ransac_umeyama_sim3``
    Deterministic RANSAC wrapper around :func:`umeyama_sim3`.
``align_webxr_to_sfm``
    Pair two pose trajectories and fit the SfM-to-WebXR metric similarity.

Conventions
-----------
* Points are right-handed 3-vectors with shape ``(N, 3)``.
* A fitted similarity maps source points ``x`` to target points ``y`` as
  ``y_hat = scale * R @ x + t`` with ``det(R) = +1`` (never a reflection).
* In :func:`align_webxr_to_sfm` the source is the SfM trajectory (arbitrary
  unit) and the target is the WebXR trajectory (metres).  The fitted scale is
  therefore metres per SfM unit and all residuals are metres.
* Dependencies: Python standard library + NumPy only.

Reference
---------
Umeyama, S. (1991). Least-squares estimation of transformation parameters
between two point patterns. *IEEE Transactions on Pattern Analysis and Machine
Intelligence*, 13(4), 376-380. https://doi.org/10.1109/34.88573
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np

__all__ = ["align_webxr_to_sfm", "ransac_umeyama_sim3", "umeyama_sim3"]

_MIN_POINTS: Final = 3
_REFINEMENTS: Final = 5
# Relative singular-value threshold used to detect rank-deficient covariance.
_RANK_RTOL: Final = 1e-12

PointsLike = Sequence[Sequence[float]] | np.ndarray
PoseList = Sequence[Mapping[str, Any]]
TrajectoryLike = PoseList | PointsLike


def umeyama_sim3(
    src_pts: PointsLike,
    dst_pts: PointsLike,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Estimate the exact least-squares 3-D similarity transform (Umeyama, 1991).

    The returned ``(scale, rotation, translation)`` minimise

    ``sum_i ||scale * rotation @ src_pts[i] + translation - dst_pts[i]||^2``

    over proper rotations (``det(rotation) == +1``), positive scales and
    translations.  The solution is closed form: with centred clouds and the
    cross-covariance ``Sigma = 1/N * sum_i (y_i - my)(x_i - mx)^T = U D V^T``,
    the rotation is ``R = U S V^T`` with ``S = diag(1, 1, det(U V^T))``, the
    scale is ``tr(D S) / var(x)`` and the translation is ``my - s R mx``.

    Args:
        src_pts: Source points, array-like of shape ``(N, 3)`` with ``N >= 3``.
        dst_pts: Target points, same shape as ``src_pts``.

    Returns:
        ``(scale, rotation, translation)`` where ``scale`` is a float,
        ``rotation`` is a ``(3, 3)`` array with ``det(rotation) == +1`` and
        ``translation`` is a ``(3,)`` array.

    Raises:
        ValueError: If the shapes differ, fewer than three points are given,
            values are non-finite, or the configuration is degenerate
            (coincident or collinear points make the transform unidentifiable).
    """
    src = _as_point_array(src_pts, "src_pts")
    dst = _as_point_array(dst_pts, "dst_pts")
    if src.shape != dst.shape:
        raise ValueError(
            "src_pts and dst_pts must contain the same number of points; "
            f"got {src.shape[0]} and {dst.shape[0]}."
        )

    n = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean

    src_var = float(np.mean(np.einsum("ij,ij->i", src_centered, src_centered)))
    if not math.isfinite(src_var) or src_var <= 0.0:
        raise ValueError(
            "src_pts are coincident or numerically unusable; "
            "the similarity is not identifiable."
        )

    covariance = (dst_centered.T @ src_centered) / n
    if not np.isfinite(covariance).all():
        raise ValueError("cross-covariance is non-finite; coordinates are too large.")

    try:
        u, singular, vh = np.linalg.svd(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("SVD of the cross-covariance failed; points are degenerate.") from exc

    if (
        not math.isfinite(float(singular[0]))
        or singular[0] <= 0.0
        or int(np.count_nonzero(singular > singular[0] * _RANK_RTOL)) < 2
    ):
        raise ValueError(
            "point configuration is degenerate (coincident or collinear); "
            "a unique proper rotation and scale cannot be recovered."
        )

    # Flip the last axis to forbid reflections, exactly as in Umeyama (1991).
    correction = np.ones(3, dtype=np.float64)
    if float(np.linalg.det(u) * np.linalg.det(vh)) < 0.0:
        correction[2] = -1.0

    scale = float(np.dot(singular, correction) / src_var)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            "estimated scale is not a positive finite number; input is degenerate."
        )

    rotation = u @ np.diag(correction) @ vh
    if float(np.linalg.det(rotation)) <= 0.0:
        # Guard against LAPACK corner cases; rank-checks above make this rare.
        raise ValueError("failed to recover a proper rotation (det(R) <= 0).")

    translation = dst_mean - scale * (rotation @ src_mean)
    return scale, rotation, translation


def ransac_umeyama_sim3(
    src_pts: PointsLike,
    dst_pts: PointsLike,
    n_iters: int = 300,
    threshold_m: float = 0.15,
    seed: int | None = 42,
) -> dict[str, Any]:
    """Robustly fit a 3-D similarity transform with RANSAC.

    Each iteration fits a minimal model from three random correspondences.  A
    correspondence is an inlier when its reprojection error is at most
    ``threshold_m``.  The best hypothesis (most inliers, then lowest inlier
    RMSE) is refined on its consensus set until the inlier set is stable, for
    at most five passes.  Sampling is deterministic for a given ``seed``.

    Args:
        src_pts: Source points, array-like of shape ``(N, 3)`` with ``N >= 3``.
        dst_pts: Target points, same shape as ``src_pts``.
        n_iters: Number of minimal-model hypotheses to evaluate.
        threshold_m: Inlier distance threshold in target units (metres by
            convention).
        seed: Seed for NumPy's PCG64 generator, or ``None`` for entropy.

    Returns:
        A dict with keys ``scale`` (float), ``R`` (``(3, 3)`` array),
        ``t`` (``(3,)`` array), ``rmse_m`` (RMS residual over inliers, in
        target units), ``inlier_ratio``, ``n_inliers`` and ``n_total``.

    Raises:
        ValueError: For malformed points or invalid parameters.
        RuntimeError: If no non-degenerate hypothesis with at least three
            inliers is found.
    """
    src = _as_point_array(src_pts, "src_pts")
    dst = _as_point_array(dst_pts, "dst_pts")
    if src.shape != dst.shape:
        raise ValueError(
            "src_pts and dst_pts must contain the same number of points; "
            f"got {src.shape[0]} and {dst.shape[0]}."
        )

    iterations = _positive_int(n_iters, "n_iters")
    threshold = _positive_float(threshold_m, "threshold_m")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))):
        raise ValueError("seed must be an integer or None.")
    rng = np.random.default_rng(None if seed is None else int(seed))

    n = src.shape[0]
    best_key: tuple[int, float] | None = None
    best_scale: float | None = None
    best_rotation: np.ndarray | None = None
    best_translation: np.ndarray | None = None
    best_mask: np.ndarray | None = None

    for _ in range(iterations):
        sample = rng.choice(n, size=_MIN_POINTS, replace=False)
        try:
            scale, rotation, translation = umeyama_sim3(src[sample], dst[sample])
        except ValueError:
            continue

        residuals = _residuals(src, dst, scale, rotation, translation)
        mask = residuals <= threshold
        n_inliers = int(np.count_nonzero(mask))
        if n_inliers < _MIN_POINTS:
            continue

        inlier_rmse = float(np.sqrt(np.mean(residuals[mask] ** 2)))
        key = (n_inliers, -inlier_rmse)
        if best_key is None or key > best_key:
            best_key = key
            best_scale = scale
            best_rotation = rotation
            best_translation = translation
            best_mask = mask

    if (
        best_mask is None
        or best_scale is None
        or best_rotation is None
        or best_translation is None
    ):
        raise RuntimeError(
            "RANSAC found no non-degenerate similarity with at least "
            f"{_MIN_POINTS} inliers; check the point correspondences."
        )

    scale = best_scale
    rotation = best_rotation
    translation = best_translation
    mask = best_mask

    # Local optimisation: refit on the consensus set while it does not shrink.
    for _ in range(_REFINEMENTS):
        n_current = int(np.count_nonzero(mask))
        if n_current < _MIN_POINTS:
            break
        try:
            candidate = umeyama_sim3(src[mask], dst[mask])
        except ValueError:
            break

        candidate_residuals = _residuals(src, dst, *candidate)
        candidate_mask = candidate_residuals <= threshold
        if int(np.count_nonzero(candidate_mask)) < n_current:
            break

        mask_changed = not np.array_equal(candidate_mask, mask)
        scale, rotation, translation = candidate
        mask = candidate_mask
        if not mask_changed:
            break

    residuals = _residuals(src, dst, scale, rotation, translation)
    mask = residuals <= threshold
    n_inliers = int(np.count_nonzero(mask))
    rmse = float(np.sqrt(np.mean(residuals[mask] ** 2)))

    return {
        "scale": float(scale),
        "R": rotation,
        "t": translation,
        "rmse_m": rmse,
        "inlier_ratio": float(n_inliers / n),
        "n_inliers": n_inliers,
        "n_total": int(n),
    }


def align_webxr_to_sfm(
    sfm_poses: TrajectoryLike,
    xr_poses: TrajectoryLike,
    *,
    n_iters: int = 300,
    threshold_m: float = 0.15,
    seed: int | None = 42,
) -> dict[str, Any]:
    """Fit the metric similarity between an SfM and a WebXR pose trajectory.

    When both lists carry a finite ``t`` for every pose, WebXR positions are
    linearly interpolated at the SfM timestamps and SfM samples outside the
    WebXR time span are dropped.  When timestamps are absent (or only one
    trajectory carries them), poses are paired by list index and the first
    ``min(len(sfm), len(xr))`` pairs are used.

    A RANSAC similarity is fitted from the SfM positions (source, arbitrary
    unit) to the WebXR positions (target, metres).  The returned transform
    therefore maps SfM coordinates into WebXR metres; its inverse maps WebXR
    metres into the SfM frame.  ``path_length_ratio`` is the arc-length ratio
    ``len(xr) / len(sfm)`` over the paired samples: an independent estimate of
    metres per SfM unit that should be close to ``scale_m_per_unit``.  Because
    independent per-sample noise inflates arc length, treat it as a coarse
    check; it can read a few percent above the fitted scale on noisy data.
    ``uncertainty_pct`` is a first-order one-sigma relative uncertainty of the
    scale implied by the inlier residuals, assuming isotropic target noise.

    Args:
        sfm_poses: Sequence of ``{"t": seconds, "pos": [x, y, z]}`` mappings in
            arbitrary SfM units, or an ``(N, 3)`` array-like of positions.
            Pose timestamps may be omitted or ``None``; array input is always
            treated as timestamp-free.
        xr_poses: Same forms as ``sfm_poses``, in WebXR metres.
        n_iters: RANSAC hypotheses; forwarded to :func:`ransac_umeyama_sim3`.
        threshold_m: RANSAC inlier threshold in metres.
        seed: RANSAC seed.

    Returns:
        JSON-serialisable dict with ``scale_m_per_unit``, ``rmse_m``,
        ``inlier_ratio``, ``uncertainty_pct``, ``path_length_ratio``,
        ``n_pairs``, ``n_inliers``, ``pairing`` (``"timestamps"`` or
        ``"index"``) and ``transform`` (scale, rotation, translation in metres,
        and ``maps: "sfm_to_webxr"``).  ``path_length_ratio`` is ``None`` only
        if the SfM path has zero length.

    Raises:
        ValueError: For malformed poses, fewer than three usable pairs, mixed
            timestamp availability within a trajectory, or degenerate
            (e.g. collinear) geometry.

    Note:
        Timestamps must share a clock; no clock-offset estimation is performed.
    """
    sfm_times, sfm_positions = _read_trajectory(sfm_poses, "sfm_poses")
    xr_times, xr_positions = _read_trajectory(xr_poses, "xr_poses")

    sfm_complete = all(t is not None for t in sfm_times)
    xr_complete = all(t is not None for t in xr_times)
    sfm_absent = all(t is None for t in sfm_times)
    xr_absent = all(t is None for t in xr_times)
    if not (sfm_complete or sfm_absent) or not (xr_complete or xr_absent):
        raise ValueError(
            "timestamps must be finite for every pose of a trajectory or "
            "missing for all of its poses."
        )

    if sfm_complete and xr_complete:
        sfm_paired, xr_paired = _pair_by_timestamp(
            np.asarray(sfm_times, dtype=np.float64),
            sfm_positions,
            np.asarray(xr_times, dtype=np.float64),
            xr_positions,
        )
        pairing = "timestamps"
    else:
        n_pairs = min(sfm_positions.shape[0], xr_positions.shape[0])
        sfm_paired = sfm_positions[:n_pairs]
        xr_paired = xr_positions[:n_pairs]
        pairing = "index"

    threshold = _positive_float(threshold_m, "threshold_m")
    fit = ransac_umeyama_sim3(
        sfm_paired,
        xr_paired,
        n_iters=n_iters,
        threshold_m=threshold,
        seed=seed,
    )
    scale: float = fit["scale"]
    rotation: np.ndarray = fit["R"]
    translation: np.ndarray = fit["t"]
    rmse: float = fit["rmse_m"]

    residuals = _residuals(sfm_paired, xr_paired, scale, rotation, translation)
    inliers = residuals <= threshold
    mapped = scale * (sfm_paired[inliers] @ rotation.T) + translation
    centered = mapped - mapped.mean(axis=0)
    spread_sq = float(np.sum(centered * centered))
    if spread_sq > 0.0:
        uncertainty_pct = 100.0 * rmse / math.sqrt(3.0 * spread_sq)
    else:
        uncertainty_pct = 100.0

    sfm_length = _path_length(sfm_paired)
    xr_length = _path_length(xr_paired)
    path_length_ratio = xr_length / sfm_length if sfm_length > 0.0 else None

    return {
        "scale_m_per_unit": float(scale),
        "rmse_m": float(rmse),
        "inlier_ratio": float(fit["inlier_ratio"]),
        "uncertainty_pct": float(uncertainty_pct),
        "path_length_ratio": (
            None if path_length_ratio is None else float(path_length_ratio)
        ),
        "n_pairs": int(sfm_paired.shape[0]),
        "n_inliers": int(fit["n_inliers"]),
        "pairing": pairing,
        "transform": {
            "maps": "sfm_to_webxr",
            "scale": float(scale),
            "rotation": rotation.tolist(),
            "translation_m": translation.tolist(),
        },
    }


def _as_point_array(points: PointsLike, name: str) -> np.ndarray:
    """Validate and convert a point cloud to a float64 ``(N, 3)`` array."""
    try:
        array = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an array-like of 3-D points.") from exc
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3); got {array.shape}.")
    if array.shape[0] < _MIN_POINTS:
        raise ValueError(
            f"{name} needs at least {_MIN_POINTS} points; got {array.shape[0]}."
        )
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite coordinates.")
    return np.ascontiguousarray(array, dtype=np.float64)


def _residuals(
    src: np.ndarray,
    dst: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    """Euclidean reprojection error for every correspondence."""
    return np.linalg.norm(scale * (src @ rotation.T) + translation - dst, axis=1)


def _read_trajectory(
    trajectory: TrajectoryLike,
    name: str,
) -> tuple[list[float | None], np.ndarray]:
    """Accept pose mappings or an ``(N, 3)`` point array (timestamp-free)."""
    try:
        items = list(trajectory)
    except TypeError as exc:
        raise ValueError(
            f"{name} must be a sequence of poses or an (N, 3) array of points."
        ) from exc
    if not items:
        raise ValueError(f"{name} needs at least {_MIN_POINTS} poses or points.")
    if all(isinstance(item, Mapping) for item in items):
        return _parse_poses(items, name)
    if any(isinstance(item, Mapping) for item in items):
        raise ValueError(f"{name} must not mix pose mappings and plain points.")
    return [None] * len(items), _as_point_array(items, name)


def _parse_poses(
    poses: PoseList,
    name: str,
) -> tuple[list[float | None], np.ndarray]:
    """Validate pose mappings and return their timestamps and positions."""
    try:
        items = list(poses)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence of pose mappings.") from exc
    if len(items) < _MIN_POINTS:
        raise ValueError(f"{name} needs at least {_MIN_POINTS} poses; got {len(items)}.")

    times: list[float | None] = []
    positions = np.empty((len(items), 3), dtype=np.float64)

    for index, pose in enumerate(items):
        if not isinstance(pose, Mapping):
            raise ValueError(f"{name}[{index}] must be a mapping with 'pos'.")
        try:
            position = np.asarray(pose.get("pos"), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name}[{index}]['pos'] must be three finite numbers."
            ) from exc
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError(f"{name}[{index}]['pos'] must be three finite numbers.")
        positions[index] = position

        raw_time = pose.get("t")
        if raw_time is None:
            times.append(None)
        elif (
            isinstance(raw_time, bool)
            or not isinstance(raw_time, numbers.Real)
            or not math.isfinite(float(raw_time))
        ):
            raise ValueError(
                f"{name}[{index}]['t'] must be a finite number of seconds when present."
            )
        else:
            times.append(float(raw_time))

    return times, positions


def _pair_by_timestamp(
    sfm_times: np.ndarray,
    sfm_positions: np.ndarray,
    xr_times: np.ndarray,
    xr_positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample the WebXR trajectory at SfM timestamps covered by both."""
    order = np.argsort(xr_times, kind="stable")
    xr_t = xr_times[order]
    xr_p = xr_positions[order]

    unique_t, inverse = np.unique(xr_t, return_inverse=True)
    inverse = inverse.reshape(-1)
    if unique_t.size < 2:
        raise ValueError(
            "xr_poses must contain at least two distinct timestamps for interpolation."
        )
    if unique_t.size != xr_t.size:
        sums = np.zeros((unique_t.size, 3), dtype=np.float64)
        np.add.at(sums, inverse, xr_p)
        counts = np.bincount(inverse, minlength=unique_t.size).astype(np.float64)
        xr_p = sums / counts[:, None]

    start = float(unique_t[0])
    end = float(unique_t[-1])
    inside = (sfm_times >= start) & (sfm_times <= end)
    if int(np.count_nonzero(inside)) < _MIN_POINTS:
        raise ValueError(
            "fewer than 3 SfM timestamps fall inside the WebXR time span; "
            "extend the WebXR recording or check the clock/timebase."
        )

    sfm_t = sfm_times[inside]
    sfm_p = sfm_positions[inside]
    sfm_order = np.argsort(sfm_t, kind="stable")
    sfm_t = sfm_t[sfm_order]
    sfm_p = sfm_p[sfm_order]

    # Centre time for interpolation precision; ratios are unaffected.
    grid = unique_t - start
    target = sfm_t - start
    interpolated = np.empty_like(sfm_p)
    for axis in range(3):
        interpolated[:, axis] = np.interp(target, grid, xr_p[:, axis])

    return sfm_p, interpolated


def _path_length(points: np.ndarray) -> float:
    """Total Euclidean arc length of a point sequence."""
    if points.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _positive_float(value: float, name: str) -> float:
    """Coerce ``value`` to a positive finite float or raise ``ValueError``."""
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number.") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite number.")
    return result


def _positive_int(value: int, name: str) -> int:
    """Coerce ``value`` to a positive int or raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer.")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return result
