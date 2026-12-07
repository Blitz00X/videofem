"""Temporal Measurement Graph (TMG) scale solver for VideoFEM.

Pure Python (stdlib-only) backend engine that fuses cross-frame pairwise
relative object size observations with one or more metric anchors in log-space
using Iteratively Reweighted Least Squares (IRLS) with Huber loss.

Public API:
  - ``compute_depth_corrected_ratio(px_a, depth_a, px_b, depth_b, angle_a_deg=0.0, angle_b_deg=0.0)``
  - ``MeasurementGraph``
  - ``solve_measurement_graph_payload(payload)``
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

MAX_ANGLE_DEG = 75.0
DEFAULT_CONFIDENCE = 0.8
MIN_OBSERVATION_WEIGHT = 0.05
DEFAULT_ANCHOR_UNCERTAINTY_PCT = 1.0
DEFAULT_IRLS_ITERATIONS = 8
DEFAULT_HUBER_DELTA = 0.06
OUTLIER_THRESHOLD_PCT = 12.0
REFERENCE_OBS_SIGMA = 0.05
MIN_ANCHOR_SIGMA = 0.002


def _validate_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{field_name}' alanı geçerli bir sayı olmalıdır.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"'{field_name}' alanı sonlu (finite) bir sayı olmalıdır.")
    return result


def _validate_positive_float(value: Any, field_name: str) -> float:
    result = _validate_finite_float(value, field_name)
    if result <= 0.0:
        raise ValueError(f"'{field_name}' alanı 0'dan büyük olmalıdır.")
    return result


def _validate_non_negative_float(value: Any, field_name: str) -> float:
    result = _validate_finite_float(value, field_name)
    if result < 0.0:
        raise ValueError(f"'{field_name}' alanı negatif olamaz.")
    return result


def _validate_node_id(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field_name}' alanı boş olmayan bir metin (kimlik) olmalıdır.")
    return value.strip()


def compute_depth_corrected_ratio(
    px_a: float,
    depth_a: float,
    px_b: float,
    depth_b: float,
    angle_a_deg: float = 0.0,
    angle_b_deg: float = 0.0,
) -> float:
    """Compute depth- and foreshortening-angle-corrected physical size ratio L_a / L_b.

    Formula:
        L_a / L_b = (px_a * depth_a / cos(angle_a)) / (px_b * depth_b / cos(angle_b))

    Angles are clamped safely to [-75, 75] degrees before taking ``cos``.
    """
    pa = _validate_positive_float(px_a, "px_a")
    da = _validate_positive_float(depth_a, "depth_a")
    pb = _validate_positive_float(px_b, "px_b")
    db = _validate_positive_float(depth_b, "depth_b")
    ang_a = _validate_finite_float(angle_a_deg, "angle_a_deg")
    ang_b = _validate_finite_float(angle_b_deg, "angle_b_deg")

    clamped_a = max(-MAX_ANGLE_DEG, min(MAX_ANGLE_DEG, ang_a))
    clamped_b = max(-MAX_ANGLE_DEG, min(MAX_ANGLE_DEG, ang_b))

    cos_a = math.cos(math.radians(clamped_a))
    cos_b = math.cos(math.radians(clamped_b))

    phys_a = (pa * da) / cos_a
    phys_b = (pb * db) / cos_b
    return phys_a / phys_b


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve Ax = b via Gaussian elimination with partial pivoting (pure Python)."""
    n = len(rhs)
    if n == 0:
        return []

    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]

    for col in range(n):
        pivot_row = col
        pivot_val = abs(aug[col][col])
        for row in range(col + 1, n):
            candidate = abs(aug[row][col])
            if candidate > pivot_val:
                pivot_val = candidate
                pivot_row = row

        if pivot_val < 1e-14:
            # Tiny ridge fallback for numerical stability on near-singular systems
            aug[col][col] += 1e-12
            pivot_row = col
        elif pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        for row in range(col + 1, n):
            factor = aug[row][col] / pivot
            if factor == 0.0:
                continue
            aug[row][col] = 0.0
            for k in range(col + 1, n + 1):
                aug[row][k] -= factor * aug[col][k]

    solution = [0.0] * n
    for row in range(n - 1, -1, -1):
        acc = aug[row][n]
        for k in range(row + 1, n):
            acc -= aug[row][k] * solution[k]
        solution[row] = acc / aug[row][row]

    return solution


@dataclass
class _Observation:
    index: int
    object_a: str
    object_b: str
    size_ratio: float
    log_ratio: float
    confidence: float
    base_weight: float
    frame: int | None
    ratio_source: str


@dataclass
class _Anchor:
    node_id: str
    length_cm: float
    log_length: float
    uncertainty_pct: float
    weight: float


class MeasurementGraph:
    """Temporal Measurement Graph for multi-frame relative-to-metric scale propagation."""

    def __init__(self) -> None:
        self._node_order: list[str] = []
        self._node_labels: dict[str, str] = {}
        self._observations: list[_Observation] = []
        self._anchors: list[_Anchor] = []

    def add_node(self, node_id: str, label: str | None = None) -> None:
        nid = _validate_node_id(node_id, "nodes[].id")
        if nid not in self._node_labels:
            self._node_order.append(nid)
            self._node_labels[nid] = (
                label.strip() if isinstance(label, str) and label.strip() else nid
            )
        elif isinstance(label, str) and label.strip():
            self._node_labels[nid] = label.strip()

    def add_anchor(
        self,
        node_id: str,
        length_cm: float,
        uncertainty_pct: float = DEFAULT_ANCHOR_UNCERTAINTY_PCT,
    ) -> None:
        nid = _validate_node_id(node_id, "anchors[].id")
        length = _validate_positive_float(length_cm, "anchors[].length_cm")
        unc = _validate_non_negative_float(uncertainty_pct, "anchors[].uncertainty_pct")

        self.add_node(nid)
        sigma = max(MIN_ANCHOR_SIGMA, unc / 100.0)
        anchor_weight = (REFERENCE_OBS_SIGMA / sigma) ** 2

        self._anchors.append(
            _Anchor(
                node_id=nid,
                length_cm=length,
                log_length=math.log(length),
                uncertainty_pct=unc,
                weight=anchor_weight,
            )
        )

    def add_observation(
        self,
        object_a: str,
        object_b: str,
        size_ratio: float | None = None,
        confidence: float | None = None,
        frame: int | None = None,
        px_a: float | None = None,
        depth_a: float | None = None,
        px_b: float | None = None,
        depth_b: float | None = None,
        angle_a_deg: float = 0.0,
        angle_b_deg: float = 0.0,
    ) -> None:
        a = _validate_node_id(object_a, "observations[].object_a")
        b = _validate_node_id(object_b, "observations[].object_b")
        if a == b:
            raise ValueError(
                f"Gözlemde 'object_a' ve 'object_b' aynı nesne olamaz ('{a}')."
            )

        if size_ratio is not None:
            ratio = _validate_positive_float(size_ratio, "observations[].size_ratio")
            ratio_source = "direct"
        else:
            if any(v is None for v in (px_a, depth_a, px_b, depth_b)):
                raise ValueError(
                    "Her gözlemde 'size_ratio' veya eksiksiz olarak "
                    "'px_a', 'depth_a', 'px_b', 'depth_b' alanları verilmelidir."
                )
            ratio = compute_depth_corrected_ratio(
                px_a=px_a,  # type: ignore[arg-type]
                depth_a=depth_a,  # type: ignore[arg-type]
                px_b=px_b,  # type: ignore[arg-type]
                depth_b=depth_b,  # type: ignore[arg-type]
                angle_a_deg=0.0 if angle_a_deg is None else angle_a_deg,
                angle_b_deg=0.0 if angle_b_deg is None else angle_b_deg,
            )
            ratio_source = "depth_corrected"

        if confidence is None:
            conf = DEFAULT_CONFIDENCE
        else:
            conf = _validate_finite_float(confidence, "observations[].confidence")
            if conf < 0.0 or conf > 1.0:
                raise ValueError("'observations[].confidence' alanı 0 ile 1 arasında olmalıdır.")

        parsed_frame: int | None = None
        if frame is not None:
            if isinstance(frame, bool) or not isinstance(frame, int):
                raise ValueError("'observations[].frame' alanı tam sayı olmalıdır.")
            parsed_frame = frame

        self.add_node(a)
        self.add_node(b)

        self._observations.append(
            _Observation(
                index=len(self._observations),
                object_a=a,
                object_b=b,
                size_ratio=ratio,
                log_ratio=math.log(ratio),
                confidence=conf,
                base_weight=max(MIN_OBSERVATION_WEIGHT, conf),
                frame=parsed_frame,
                ratio_source=ratio_source,
            )
        )

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> MeasurementGraph:
        if not isinstance(payload, dict):
            raise ValueError("Girdi verisi (payload) bir JSON nesnesi (dict) olmalıdır.")

        observations = payload.get("observations")
        if not isinstance(observations, list) or len(observations) == 0:
            raise ValueError(
                "'observations' alanı boş olmayan bir gözlem listesi olmalıdır."
            )

        graph = cls()

        nodes = payload.get("nodes")
        if nodes is not None:
            if not isinstance(nodes, list):
                raise ValueError("'nodes' alanı bir liste olmalıdır.")
            for idx, node in enumerate(nodes):
                if not isinstance(node, dict):
                    raise ValueError(f"'nodes[{idx}]' bir nesne (dict) olmalıdır.")
                if "id" not in node:
                    raise ValueError(f"'nodes[{idx}]' içinde 'id' alanı zorunludur.")
                graph.add_node(node["id"], label=node.get("label"))

        for idx, obs in enumerate(observations):
            if not isinstance(obs, dict):
                raise ValueError(f"'observations[{idx}]' bir nesne (dict) olmalıdır.")
            graph.add_observation(
                object_a=obs.get("object_a"),  # type: ignore[arg-type]
                object_b=obs.get("object_b"),  # type: ignore[arg-type]
                size_ratio=obs.get("size_ratio"),
                confidence=obs.get("confidence"),
                frame=obs.get("frame"),
                px_a=obs.get("px_a"),
                depth_a=obs.get("depth_a"),
                px_b=obs.get("px_b"),
                depth_b=obs.get("depth_b"),
                angle_a_deg=obs.get("angle_a_deg", 0.0),
                angle_b_deg=obs.get("angle_b_deg", 0.0),
            )

        anchors = payload.get("anchors")
        if anchors is not None:
            if not isinstance(anchors, list):
                raise ValueError("'anchors' alanı bir liste olmalıdır.")
            for idx, anchor in enumerate(anchors):
                if not isinstance(anchor, dict):
                    raise ValueError(f"'anchors[{idx}]' bir nesne (dict) olmalıdır.")
                if "id" not in anchor or "length_cm" not in anchor:
                    raise ValueError(
                        f"'anchors[{idx}]' içinde 'id' ve 'length_cm' alanları zorunludur."
                    )
                graph.add_anchor(
                    node_id=anchor["id"],
                    length_cm=anchor["length_cm"],
                    uncertainty_pct=anchor.get(
                        "uncertainty_pct", DEFAULT_ANCHOR_UNCERTAINTY_PCT
                    ),
                )

        return graph

    def _connected_components(self) -> list[list[str]]:
        adj: dict[str, set[str]] = {nid: set() for nid in self._node_order}
        for obs in self._observations:
            adj[obs.object_a].add(obs.object_b)
            adj[obs.object_b].add(obs.object_a)

        order_index = {nid: i for i, nid in enumerate(self._node_order)}
        visited: set[str] = set()
        components: list[list[str]] = []

        for nid in self._node_order:
            if nid in visited:
                continue
            comp: list[str] = []
            queue: deque[str] = deque([nid])
            visited.add(nid)
            while queue:
                curr = queue.popleft()
                comp.append(curr)
                for nxt in sorted(adj[curr], key=lambda x: order_index[x]):
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
            comp.sort(key=lambda x: order_index[x])
            components.append(comp)

        return components

    def _solve_component(
        self,
        comp_nodes: list[str],
        comp_obs: list[_Observation],
        comp_anchors: list[_Anchor],
        irls_iterations: int,
        huber_delta: float,
    ) -> tuple[dict[str, float], dict[int, float]]:
        """Solve log-scale x_i for one connected component using Huber IRLS."""
        n = len(comp_nodes)
        if n == 1:
            nid = comp_nodes[0]
            if not comp_anchors:
                return {nid: 0.0}, {}
            total_w = sum(a.weight for a in comp_anchors)
            val = sum(a.weight * a.log_length for a in comp_anchors) / total_w
            return {nid: val}, {}

        # Determine whether to pin a single variable exactly:
        # - 0 anchors -> pin first node to 0.0 (relative_scale = 1.0)
        # - 1 anchor -> pin that anchor node to log(length_cm) exactly
        # - >= 2 anchors -> weighted least squares with all anchor priors
        pinned_node: str | None = None
        pinned_value: float = 0.0
        if len(comp_anchors) == 0:
            pinned_node = comp_nodes[0]
            pinned_value = 0.0
        elif len(comp_anchors) == 1:
            pinned_node = comp_anchors[0].node_id
            pinned_value = comp_anchors[0].log_length

        free_nodes = [nid for nid in comp_nodes if nid != pinned_node]
        free_idx = {nid: i for i, nid in enumerate(free_nodes)}
        m = len(free_nodes)

        eff_weights: dict[int, float] = {obs.index: obs.base_weight for obs in comp_obs}
        x_map: dict[str, float] = {nid: 0.0 for nid in comp_nodes}
        if pinned_node is not None:
            x_map[pinned_node] = pinned_value

        total_iters = max(1, irls_iterations)
        for iteration in range(total_iters):
            ata = [[0.0] * m for _ in range(m)]
            atb = [0.0] * m

            for obs in comp_obs:
                w = eff_weights[obs.index]
                ia = free_idx.get(obs.object_a)
                ib = free_idx.get(obs.object_b)
                target = obs.log_ratio

                # Equation: x_a - x_b = target
                if ia is not None and ib is not None:
                    ata[ia][ia] += w
                    ata[ib][ib] += w
                    ata[ia][ib] -= w
                    ata[ib][ia] -= w
                    atb[ia] += w * target
                    atb[ib] -= w * target
                elif ia is not None and ib is None:
                    # x_a = target + pinned_value
                    ata[ia][ia] += w
                    atb[ia] += w * (target + pinned_value)
                elif ia is None and ib is not None:
                    # -x_b = target - pinned_value => x_b = pinned_value - target
                    ata[ib][ib] += w
                    atb[ib] += w * (pinned_value - target)

            if pinned_node is None:
                for anchor in comp_anchors:
                    idx = free_idx[anchor.node_id]
                    ata[idx][idx] += anchor.weight
                    atb[idx] += anchor.weight * anchor.log_length

            sol = _solve_linear_system(ata, atb)
            max_delta = 0.0
            for nid, idx in free_idx.items():
                new_val = sol[idx]
                delta = abs(new_val - x_map[nid])
                if delta > max_delta:
                    max_delta = delta
                x_map[nid] = new_val

            if iteration > 0 and max_delta < 1e-9:
                break

            # Update Huber weights for next iteration
            if iteration < total_iters - 1:
                for obs in comp_obs:
                    residual = abs((x_map[obs.object_a] - x_map[obs.object_b]) - obs.log_ratio)
                    if residual <= huber_delta:
                        huber_factor = 1.0
                    else:
                        huber_factor = huber_delta / residual
                    eff_weights[obs.index] = obs.base_weight * huber_factor

        return x_map, eff_weights

    def _compute_hop_distances(
        self,
        comp_nodes: list[str],
        comp_obs: list[_Observation],
        anchor_ids: set[str],
    ) -> dict[str, int]:
        if not anchor_ids:
            return {}

        adj: dict[str, set[str]] = {nid: set() for nid in comp_nodes}
        for obs in comp_obs:
            adj[obs.object_a].add(obs.object_b)
            adj[obs.object_b].add(obs.object_a)

        dist: dict[str, int] = {}
        queue: deque[str] = deque()
        for aid in comp_nodes:
            if aid in anchor_ids:
                dist[aid] = 0
                queue.append(aid)

        while queue:
            curr = queue.popleft()
            for nxt in adj[curr]:
                if nxt not in dist:
                    dist[nxt] = dist[curr] + 1
                    queue.append(nxt)

        return dist

    def solve(
        self,
        irls_iterations: int = DEFAULT_IRLS_ITERATIONS,
        huber_delta: float = DEFAULT_HUBER_DELTA,
        outlier_threshold_pct: float = OUTLIER_THRESHOLD_PCT,
    ) -> dict[str, Any]:
        if not self._observations:
            raise ValueError("Çözümleme için en az bir gözlem gereklidir.")

        components = self._connected_components()

        x_values: dict[str, float] = {}
        eff_weights: dict[int, float] = {}
        node_component_idx: dict[str, int] = {}
        component_resolved: dict[int, bool] = {}
        component_first_node: dict[int, str] = {}
        node_hop_distance: dict[str, int | None] = {}
        component_anchor_unc: dict[int, float] = {}

        anchors_by_node: dict[str, list[_Anchor]] = {}
        for anchor in self._anchors:
            anchors_by_node.setdefault(anchor.node_id, []).append(anchor)

        for comp_idx, comp_nodes in enumerate(components):
            comp_set = set(comp_nodes)
            comp_obs = [
                obs
                for obs in self._observations
                if obs.object_a in comp_set and obs.object_b in comp_set
            ]
            comp_anchors = [a for a in self._anchors if a.node_id in comp_set]

            comp_x, comp_eff_w = self._solve_component(
                comp_nodes=comp_nodes,
                comp_obs=comp_obs,
                comp_anchors=comp_anchors,
                irls_iterations=irls_iterations,
                huber_delta=huber_delta,
            )

            x_values.update(comp_x)
            eff_weights.update(comp_eff_w)
            component_first_node[comp_idx] = comp_nodes[0]
            has_anchor = len(comp_anchors) > 0
            component_resolved[comp_idx] = has_anchor

            if has_anchor:
                inv_var_sum = sum(
                    1.0 / (max(0.1, a.uncertainty_pct) ** 2) for a in comp_anchors
                )
                component_anchor_unc[comp_idx] = math.sqrt(1.0 / inv_var_sum)
                hops = self._compute_hop_distances(
                    comp_nodes, comp_obs, {a.node_id for a in comp_anchors}
                )
            else:
                hops = {}

            for nid in comp_nodes:
                node_component_idx[nid] = comp_idx
                node_hop_distance[nid] = hops.get(nid) if has_anchor else None

        # Evaluate observation residuals and outliers
        obs_diagnostics: list[dict[str, Any]] = []
        node_incident_errors: dict[str, list[float]] = {nid: [] for nid in self._node_order}
        node_incident_confs: dict[str, list[float]] = {nid: [] for nid in self._node_order}

        outlier_count = 0
        inlier_errors: list[float] = []

        for obs in self._observations:
            pred_log = x_values[obs.object_a] - x_values[obs.object_b]
            pred_ratio = math.exp(pred_log)
            rel_err_pct = abs(pred_ratio - obs.size_ratio) / obs.size_ratio * 100.0
            log_residual = pred_log - obs.log_ratio
            is_outlier = rel_err_pct > outlier_threshold_pct

            if is_outlier:
                outlier_count += 1
            else:
                inlier_errors.append(rel_err_pct)

            node_incident_errors[obs.object_a].append(rel_err_pct)
            node_incident_errors[obs.object_b].append(rel_err_pct)
            node_incident_confs[obs.object_a].append(obs.confidence)
            node_incident_confs[obs.object_b].append(obs.confidence)

            obs_diagnostics.append(
                {
                    "index": obs.index,
                    "frame": obs.frame,
                    "object_a": obs.object_a,
                    "object_b": obs.object_b,
                    "observed_ratio": round(obs.size_ratio, 6),
                    "predicted_ratio": round(pred_ratio, 6),
                    "relative_error_pct": round(rel_err_pct, 3),
                    "log_residual": round(log_residual, 6),
                    "confidence": round(obs.confidence, 4),
                    "effective_weight": round(eff_weights.get(obs.index, obs.base_weight), 4),
                    "is_outlier": is_outlier,
                    "ratio_source": obs.ratio_source,
                }
            )

        # Build per-pair aggregated edges (canonical unordered pair)
        pair_buckets: dict[tuple[str, str], list[tuple[float, float, bool]]] = {}
        for obs, diag in zip(self._observations, obs_diagnostics):
            if obs.object_a < obs.object_b:
                key = (obs.object_a, obs.object_b)
                r_canon = obs.size_ratio
            else:
                key = (obs.object_b, obs.object_a)
                r_canon = 1.0 / obs.size_ratio
            pair_buckets.setdefault(key, []).append(
                (r_canon, obs.confidence, diag["is_outlier"])
            )

        edges_summary: list[dict[str, Any]] = []
        for (a, b), entries in sorted(pair_buckets.items()):
            weights = [max(MIN_OBSERVATION_WEIGHT, c) for _, c, _ in entries]
            total_w = sum(weights)
            w_log_mean = sum(w * math.log(r) for (r, _, _), w in zip(entries, weights)) / total_w
            w_geom_mean = math.exp(w_log_mean)
            ratios = [r for r, _, _ in entries]
            spread_pct = (
                ((max(ratios) - min(ratios)) / w_geom_mean) * 100.0
                if len(ratios) >= 2
                else 0.0
            )
            avg_conf = sum(c for _, c, _ in entries) / len(entries)
            pair_outliers = sum(1 for _, _, out in entries if out)
            pred_pair_ratio = math.exp(x_values[a] - x_values[b])

            edges_summary.append(
                {
                    "object_a": a,
                    "object_b": b,
                    "count": len(entries),
                    "weighted_ratio": round(w_geom_mean, 6),
                    "predicted_ratio": round(pred_pair_ratio, 6),
                    "spread_pct": round(spread_pct, 3),
                    "avg_confidence": round(avg_conf, 4),
                    "outlier_count": pair_outliers,
                }
            )

        # Build node results
        nodes_result: list[dict[str, Any]] = []
        resolved_count = 0

        for nid in self._node_order:
            comp_idx = node_component_idx[nid]
            is_resolved = component_resolved[comp_idx]
            first_nid = component_first_node[comp_idx]
            rel_scale = math.exp(x_values[nid] - x_values[first_nid])
            node_anchors = anchors_by_node.get(nid, [])
            is_anchor = len(node_anchors) > 0
            hops = node_hop_distance[nid]

            if is_resolved:
                resolved_count += 1
                length_cm = math.exp(x_values[nid])
                length_m = length_cm / 100.0

                if is_anchor:
                    inv_var = sum(
                        1.0 / (max(0.1, a.uncertainty_pct) ** 2) for a in node_anchors
                    )
                    base_unc = math.sqrt(1.0 / inv_var)
                else:
                    base_unc = component_anchor_unc[comp_idx]

                confs = node_incident_confs[nid]
                avg_conf = sum(confs) / len(confs) if confs else DEFAULT_CONFIDENCE
                hop_val = hops if hops is not None else 0
                # Each hop adds uncertainty scaled by inverse sqrt(confidence)
                hop_unc = (1.5 / math.sqrt(max(MIN_OBSERVATION_WEIGHT, avg_conf))) * math.sqrt(
                    hop_val
                )
                # Redundancy dampening for nodes with multiple observations
                redundancy_factor = 1.0 / math.sqrt(max(1.0, len(confs) / 2.0))
                errs = node_incident_errors[nid]
                inlier_node_errs = [e for e in errs if e <= outlier_threshold_pct]
                res_rms = (
                    math.sqrt(sum(e * e for e in inlier_node_errs) / len(inlier_node_errs))
                    if inlier_node_errs
                    else (min(errs) if errs else 0.0)
                )
                total_unc = math.sqrt(
                    base_unc * base_unc
                    + (hop_unc * redundancy_factor) ** 2
                    + (0.5 * res_rms) ** 2
                )
                uncertainty_pct: float | None = round(max(0.1, min(80.0, total_unc)), 2)

                nodes_result.append(
                    {
                        "id": nid,
                        "label": self._node_labels[nid],
                        "resolved": True,
                        "is_anchor": is_anchor,
                        "length_cm": round(length_cm, 4),
                        "length_m": round(length_m, 6),
                        "relative_scale": round(rel_scale, 6),
                        "uncertainty_pct": uncertainty_pct,
                        "hop_distance": hops,
                        "component_id": comp_idx,
                    }
                )
            else:
                nodes_result.append(
                    {
                        "id": nid,
                        "label": self._node_labels[nid],
                        "resolved": False,
                        "is_anchor": False,
                        "length_cm": None,
                        "length_m": None,
                        "relative_scale": round(rel_scale, 6),
                        "uncertainty_pct": None,
                        "hop_distance": None,
                        "component_id": comp_idx,
                    }
                )

        # Overall consistency score (0-100)
        total_obs = len(self._observations)
        outlier_ratio = outlier_count / total_obs
        if inlier_errors:
            mean_inlier_err = sum(inlier_errors) / len(inlier_errors)
        else:
            mean_inlier_err = (
                sum(d["relative_error_pct"] for d in obs_diagnostics) / total_obs
            )
        raw_score = 100.0 * math.exp(-mean_inlier_err / 15.0) * (1.0 - 0.5 * outlier_ratio)
        consistency_score = round(max(0.0, min(100.0, raw_score)), 1)

        total_nodes = len(self._node_order)
        unresolved_count = total_nodes - resolved_count

        if unresolved_count == 0:
            summary = (
                f"{total_nodes} nesnenin tamamı metrik ölçeğe çözüldü "
                f"({total_obs} gözlem, {outlier_count} aykırı değer, "
                f"tutarlılık skoru: {consistency_score}/100)."
            )
        elif resolved_count == 0:
            summary = (
                f"Çapa (anchor) bulunmadığı için {total_nodes} nesne yalnızca göreli ölçekte çözüldü "
                f"({total_obs} gözlem, {outlier_count} aykırı değer, "
                f"tutarlılık skoru: {consistency_score}/100)."
            )
        else:
            summary = (
                f"{total_nodes} nesneden {resolved_count} tanesi metrik ölçeğe çözüldü, "
                f"{unresolved_count} nesne çapasız bileşende kaldı "
                f"({total_obs} gözlem, {outlier_count} aykırı değer, "
                f"tutarlılık skoru: {consistency_score}/100)."
            )

        return {
            "nodes": nodes_result,
            "edges": edges_summary,
            "observations": obs_diagnostics,
            "consistency_score": consistency_score,
            "resolved_count": resolved_count,
            "total_nodes": total_nodes,
            "total_observations": total_obs,
            "outlier_count": outlier_count,
            "component_count": len(components),
            "summary": summary,
        }


def solve_measurement_graph_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and solve a Temporal Measurement Graph JSON payload."""
    graph = MeasurementGraph.from_payload(payload)
    return graph.solve()


__all__ = [
    "MAX_ANGLE_DEG",
    "DEFAULT_CONFIDENCE",
    "MIN_OBSERVATION_WEIGHT",
    "DEFAULT_ANCHOR_UNCERTAINTY_PCT",
    "DEFAULT_IRLS_ITERATIONS",
    "DEFAULT_HUBER_DELTA",
    "OUTLIER_THRESHOLD_PCT",
    "compute_depth_corrected_ratio",
    "MeasurementGraph",
    "solve_measurement_graph_payload",
]
