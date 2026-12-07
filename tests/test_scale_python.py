"""Unit tests for the Python metric scale estimation package (`scale`)."""

from pathlib import Path
import inspect
import json
import struct
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scale.umeyama_webxr import umeyama_sim3, align_webxr_to_sfm
from scale.osm_footprint import extract_topdown_obb, scale_from_footprint
from scale.api_scale import estimate_scale_payload


def _rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Return a proper 3x3 SO(3) rotation matrix (det == +1)."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def _make_loop_trajectory(n: int = 60) -> np.ndarray:
    """Generate a non-planar 3D walking loop around a building."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    x = 5.0 * np.cos(t) + 0.4 * np.cos(3.0 * t)
    y = 1.6 + 0.35 * np.sin(2.0 * t)
    z = 3.5 * np.sin(t)
    return np.column_stack([x, y, z])


def _unpack_sim3(res):
    """Extract (scale, R, t) from either a tuple or dict return value."""
    if isinstance(res, dict):
        s = res.get('scale', res.get('s'))
        R = np.asarray(res.get('R', res.get('rotation')), dtype=float)
        t = np.asarray(res.get('t', res.get('translation')), dtype=float)
        return float(s), R, t
    s, R, t = res[:3]
    return float(s), np.asarray(R, dtype=float), np.asarray(t, dtype=float)


def _extract_scale(res) -> float:
    """Extract scalar scale value from a dict or numeric return."""
    if isinstance(res, (int, float, np.floating)):
        return float(res)
    if isinstance(res, dict):
        for key in ('scale', 'scale_m_per_unit', 'fused_scale', 's'):
            if key in res and res[key] is not None:
                return float(res[key])
    raise AssertionError(f'Could not find scale in result: {res!r}')


def _make_box_point_cloud(length: float, width: float, height: float,
                          yaw_deg: float = 0.0, seed: int = 7) -> np.ndarray:
    """Generate a 3D point cloud covering the surfaces of a rectangular box."""
    rng = np.random.default_rng(seed)
    n_per_face = 300
    pts = []
    # 4 vertical walls (XZ horizontal footprint, Y vertical up)
    u = rng.uniform(-length / 2, length / 2, n_per_face)
    v = rng.uniform(0.0, height, n_per_face)
    pts.append(np.column_stack([u, v, np.full(n_per_face, width / 2)]))
    pts.append(np.column_stack([u, v, np.full(n_per_face, -width / 2)]))

    w = rng.uniform(-width / 2, width / 2, n_per_face)
    v2 = rng.uniform(0.0, height, n_per_face)
    pts.append(np.column_stack([np.full(n_per_face, length / 2), v2, w]))
    pts.append(np.column_stack([np.full(n_per_face, -length / 2), v2, w]))

    # Roof
    ru = rng.uniform(-length / 2, length / 2, n_per_face)
    rw = rng.uniform(-width / 2, width / 2, n_per_face)
    pts.append(np.column_stack([ru, np.full(n_per_face, height), rw]))

    cloud = np.vstack(pts)
    if yaw_deg:
        rad = np.deg2rad(yaw_deg)
        c, s = np.cos(rad), np.sin(rad)
        rot_y = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        cloud = cloud @ rot_y.T
    return cloud


def _load_binary_ply_xyz(path: Path) -> np.ndarray:
    """Minimal binary little-endian PLY vertex reader supporting short/float xyz."""
    type_map = {
        'char': ('b', 1), 'uchar': ('B', 1),
        'short': ('h', 2), 'ushort': ('H', 2),
        'int': ('i', 4), 'uint': ('I', 4),
        'float': ('f', 4), 'double': ('d', 8),
    }
    n_verts = 0
    props = []
    in_vertex = False
    with path.open('rb') as f:
        while True:
            line = f.readline().decode('ascii').strip()
            if line.startswith('element vertex'):
                n_verts = int(line.split()[-1])
                in_vertex = True
            elif line.startswith('element '):
                in_vertex = False
            elif line.startswith('property ') and in_vertex:
                parts = line.split()
                props.append((parts[1], parts[2]))
            elif line == 'end_header':
                break
        fmt = '<' + ''.join(type_map[t][0] for t, _ in props)
        stride = struct.calcsize(fmt)
        raw = f.read(n_verts * stride)
    names = [name for _, name in props]
    ix, iy, iz = names.index('x'), names.index('y'), names.index('z')
    arr = np.empty((n_verts, 3), dtype=np.float64)
    for idx, rec in enumerate(struct.iter_unpack(fmt, raw)):
        arr[idx, 0] = rec[ix]
        arr[idx, 1] = rec[iy]
        arr[idx, 2] = rec[iz]
    return arr


class UmeyamaWebXRTests(unittest.TestCase):
    def test_umeyama_sim3_exact_scale_recovery_on_clean_data(self):
        src = _make_loop_trajectory(50)
        s_true = 2.75
        R_true = _rotation_matrix(0.55, -0.25, 0.18)
        t_true = np.array([1.4, -0.7, 3.1])
        dst = s_true * (src @ R_true.T) + t_true

        s, R, t = _unpack_sim3(umeyama_sim3(src, dst))

        self.assertAlmostEqual(s, s_true, places=6)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=6)
        np.testing.assert_allclose(R, R_true, atol=1e-6)
        np.testing.assert_allclose(t, t_true, atol=1e-6)
        np.testing.assert_allclose(s * (src @ R.T) + t, dst, atol=1e-6)

    def test_umeyama_sim3_rejects_too_few_points(self):
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        with self.assertRaises(ValueError):
            umeyama_sim3(pts, pts)

    def _as_pose_dicts(self, pts: np.ndarray, with_timestamps: bool = False):
        if with_timestamps:
            return [{"t": float(i) * 0.1, "pos": p.tolist()} for i, p in enumerate(pts)]
        return [{"pos": p.tolist()} for p in pts]

    def test_align_webxr_to_sfm_clean_exact_scale(self):
        sfm_pts = _make_loop_trajectory(60)
        s_true = 3.20
        R_true = _rotation_matrix(-0.8, 0.15, -0.1)
        t_true = np.array([-2.0, 0.9, 1.5])
        webxr_pts = s_true * (sfm_pts @ R_true.T) + t_true

        res = align_webxr_to_sfm(
            self._as_pose_dicts(sfm_pts, with_timestamps=True),
            self._as_pose_dicts(webxr_pts, with_timestamps=True),
        )
        scale = _extract_scale(res)
        self.assertLess(abs(scale - s_true) / s_true, 1e-4)
        self.assertAlmostEqual(res["inlier_ratio"], 1.0, places=6)
        self.assertLess(res["rmse_m"], 1e-6)

    def test_align_webxr_to_sfm_under_noise_and_outliers(self):
        rng = np.random.default_rng(42)
        sfm_pts = _make_loop_trajectory(80)
        s_true = 2.40
        R_true = _rotation_matrix(0.9, -0.12, 0.22)
        t_true = np.array([0.8, 1.1, -1.7])

        webxr_pts = s_true * (sfm_pts @ R_true.T) + t_true
        # Add realistic sensor noise (~2 cm)
        webxr_pts = webxr_pts + rng.normal(0.0, 0.02, size=webxr_pts.shape)
        # Inject 10% gross tracking outliers
        outlier_idx = np.array([5, 17, 29, 41, 53, 64, 71, 77])
        webxr_pts[outlier_idx] += rng.uniform(2.5, 6.0, size=(len(outlier_idx), 3))

        res = align_webxr_to_sfm(
            self._as_pose_dicts(sfm_pts, with_timestamps=False),
            self._as_pose_dicts(webxr_pts, with_timestamps=False),
            seed=42,
        )
        scale = _extract_scale(res)
        rel_err = abs(scale - s_true) / s_true
        self.assertLess(rel_err, 0.03, f'Expected <3% error, got {rel_err:.4%} (scale={scale})')
        self.assertGreater(res["inlier_ratio"], 0.8)


class OsmFootprintTests(unittest.TestCase):
    def test_extract_topdown_obb_synthetic_box(self):
        cloud = _make_box_point_cloud(length=10.0, width=6.0, height=4.0, yaw_deg=32.0)
        obb = extract_topdown_obb(cloud)
        self.assertIsInstance(obb, dict)

        length = obb.get('length', obb.get('long_side', obb.get('major')))
        width = obb.get('width', obb.get('short_side', obb.get('minor')))
        self.assertIsNotNone(length)
        self.assertIsNotNone(width)
        self.assertGreaterEqual(length, width)
        self.assertAlmostEqual(length, 10.0, delta=0.5)
        self.assertAlmostEqual(width, 6.0, delta=0.5)

    def test_scale_from_footprint_synthetic_box(self):
        s_true = 4.0
        sfm_cloud = _make_box_point_cloud(length=10.0 / s_true, width=6.0 / s_true,
                                          height=4.0 / s_true, yaw_deg=25.0)
        obb = extract_topdown_obb(sfm_cloud)

        osm_footprint = {
            'length_m': 10.0,
            'width_m': 6.0,
            'area_m2': 60.0,
            'perimeter_m': 32.0,
        }
        sig = list(inspect.signature(scale_from_footprint).parameters.keys())
        if len(sig) >= 2 and ('point' in sig[0].lower() or 'cloud' in sig[0].lower()):
            res = scale_from_footprint(sfm_cloud, osm_footprint)
        else:
            res = scale_from_footprint(obb, osm_footprint)

        scale = _extract_scale(res)
        self.assertLess(abs(scale - s_true) / s_true, 0.05)

    def test_trafo_model_ply_if_present(self):
        ply_path = REPO_ROOT / 'site' / 'data' / 'trafo' / 'model.ply'
        if not ply_path.exists():
            self.skipTest('site/data/trafo/model.ply not present')

        pts = _load_binary_ply_xyz(ply_path)
        self.assertGreater(len(pts), 1000)

        obb = extract_topdown_obb(pts)
        length = obb.get('length', obb.get('long_side', obb.get('major')))
        width = obb.get('width', obb.get('short_side', obb.get('minor')))
        self.assertGreater(length, 0.0)
        self.assertGreater(width, 0.0)
        self.assertGreaterEqual(length, width)

        olcum_path = REPO_ROOT / 'site' / 'data' / 'trafo' / 'olcum.json'
        if olcum_path.exists():
            olcum = json.loads(olcum_path.read_text(encoding='utf-8'))
            osm_footprint = {
                'length_m': float(olcum['uzun_m']),
                'width_m': float(olcum['kisa_m']),
                'area_m2': float(olcum['uzun_m']) * float(olcum['kisa_m']),
                'perimeter_m': 2.0 * (float(olcum['uzun_m']) + float(olcum['kisa_m'])),
            }
            sig = list(inspect.signature(scale_from_footprint).parameters.keys())
            if len(sig) >= 2 and ('point' in sig[0].lower() or 'cloud' in sig[0].lower()):
                res = scale_from_footprint(pts, osm_footprint)
            else:
                res = scale_from_footprint(obb, osm_footprint)
            scale = _extract_scale(res)
            self.assertTrue(np.isfinite(scale) and scale > 0.0)


class ApiScalePayloadTests(unittest.TestCase):
    def _webxr_payload(self, s_true: float = 2.5):
        sfm = _make_loop_trajectory(40)
        R = _rotation_matrix(0.4, -0.1, 0.05)
        t = np.array([0.5, -0.3, 1.2])
        xr = s_true * (sfm @ R.T) + t
        return {
            'sfm_poses': [{'t': i * 0.1, 'pos': p.tolist()} for i, p in enumerate(sfm)],
            'xr_poses': [{'t': i * 0.1, 'pos': p.tolist()} for i, p in enumerate(xr)],
        }

    def _osm_payload(self, s_true: float = 2.5):
        return {
            'model_bbox_units': [6.0 / s_true, 10.0 / s_true, 4.0 / s_true],
            'osm_footprint_m': [6.0, 10.0],
        }

    def test_webxr_only(self):
        res = estimate_scale_payload(self._webxr_payload(2.5))
        scale = _extract_scale(res)
        self.assertLess(abs(scale - 2.5) / 2.5, 0.03)
        self.assertEqual(res['method'], 'webxr_umeyama')
        self.assertTrue(res['fem_ready'])

    def test_osm_only(self):
        res = estimate_scale_payload(self._osm_payload(4.0))
        scale = _extract_scale(res)
        self.assertLess(abs(scale - 4.0) / 4.0, 0.05)
        self.assertEqual(res['method'], 'osm_footprint')
        self.assertIsNotNone(res['dimensions_m'])
        self.assertAlmostEqual(res['dimensions_m']['length_m'], 10.0, delta=0.5)

    def test_fused_webxr_and_osm(self):
        payload = {
            **self._webxr_payload(2.50),
            **self._osm_payload(2.55),
        }
        res = estimate_scale_payload(payload)
        scale = _extract_scale(res)
        self.assertGreaterEqual(scale, 2.40)
        self.assertLessEqual(scale, 2.65)
        self.assertTrue(res['method'].startswith('fused:'))
        self.assertEqual(res['breakdown']['fusion']['n_sources'], 2)

    def test_imu_fallback(self):
        payload = {
            'imu_fallback': {
                'step_distance_m': 14.4,
                'sfm_path_units': 7.2,
            },
        }
        res = estimate_scale_payload(payload)
        scale = _extract_scale(res)
        self.assertEqual(res['method'], 'imu_fallback')
        self.assertTrue(np.isfinite(scale) and scale > 0.0)
        self.assertLess(abs(scale - 2.0) / 2.0, 0.05)

    def test_invalid_inputs_raise_value_error(self):
        invalid_payloads = [
            {},
            None,
            [],
            {'xr_poses': [{'pos': [0, 0, 0]}]},
            {'osm_footprint_m': [6.0, 10.0]},
            {'model_bbox_units': [-1.0, 2.0, 3.0], 'osm_footprint_m': [6.0, 10.0]},
            {'model_bbox_units': [float('nan'), 2.0, 3.0], 'osm_footprint_m': [6.0, 10.0]},
            {'imu_fallback': {}},
        ]
        for bad in invalid_payloads:
            with self.subTest(payload=bad), self.assertRaises(ValueError):
                estimate_scale_payload(bad)


if __name__ == '__main__':
    unittest.main()
