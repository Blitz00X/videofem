"""recon.estimate (C1: ölçek + tahmini hata) için hızlı, ağsız testler.

Sentetik sahne: 4 × 2 × 2,5 m kutu bina, model çerçevesi kasten döndürülmüş ve
0,5 m/birim ölçeklenmiş (yani ``m_per_unit`` 0,5 olmalı). COLMAP modeli metin
biçiminde yazılıp pycolmap ile geri okunur. Ağ, gerçek veri ve büyük model
kullanılmaz; ağır gerçek veri doğrulaması ``recon/ajan-raporlari/C1.md``'de.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recon import estimate as E  # noqa: E402

BUILDING_M = {"uzun": 4.0, "kisa": 2.0, "yukseklik": 2.5}
M_PER_UNIT = 0.5  # model birimi → metre
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 960
FOCAL = 900.0


# ---------------------------------------------------------------------------
# Sentetik sahne ve COLMAP metin modeli
# ---------------------------------------------------------------------------


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def _look_at(center: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = np.asarray(target, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.vstack([right, down, forward])


def _quaternion(rotation: np.ndarray) -> tuple[float, float, float, float]:
    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw, qx = 0.25 * s, (matrix[2, 1] - matrix[1, 2]) / s
        qy, qz = (matrix[0, 2] - matrix[2, 0]) / s, (matrix[1, 0] - matrix[0, 1]) / s
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        s = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        qw, qx = (matrix[2, 1] - matrix[1, 2]) / s, 0.25 * s
        qy, qz = (matrix[0, 1] + matrix[1, 0]) / s, (matrix[0, 2] + matrix[2, 0]) / s
    elif matrix[1, 1] > matrix[2, 2]:
        s = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        qw, qy = (matrix[0, 2] - matrix[2, 0]) / s, 0.25 * s
        qx, qz = (matrix[0, 1] + matrix[1, 0]) / s, (matrix[1, 2] + matrix[2, 1]) / s
    else:
        s = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        qw, qz = (matrix[1, 0] - matrix[0, 1]) / s, 0.25 * s
        qx, qy = (matrix[0, 2] + matrix[2, 0]) / s, (matrix[1, 2] + matrix[2, 1]) / s
    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz
    return float(qw), float(qx), float(qy), float(qz)


@dataclass
class Scene:
    points_metric: np.ndarray
    points_model: np.ndarray
    point_ids: np.ndarray
    rotation: np.ndarray          # model → metric
    up_model: np.ndarray
    views: list[dict] = field(default_factory=list)

    def camera_rotation(self, view: dict) -> np.ndarray:
        return view["rotation"] @ self.rotation

    def camera_center_model(self, view: dict) -> np.ndarray:
        return self.rotation.T @ view["center"] / M_PER_UNIT


def _box_points(open_side: bool) -> np.ndarray:
    half_u = BUILDING_M["uzun"] / 2.0
    half_k = BUILDING_M["kisa"] / 2.0
    height = BUILDING_M["yukseklik"]
    points: list[np.ndarray] = []
    for y in (-half_k, half_k):  # uzun cepheler
        for x in np.linspace(-half_u, half_u, 26):
            for z in np.linspace(0.05, height - 0.05, 10):
                points.append(np.array([x, y, z]))
    for index, x in enumerate((-half_u, half_u)):  # kısa cepheler
        if open_side and index == 1:
            continue
        for y in np.linspace(-half_k, half_k, 12):
            for z in np.linspace(0.05, height - 0.05, 10):
                points.append(np.array([x, y, z]))
    for x in np.linspace(-half_u * 0.96, half_u * 0.96, 21):  # çatı
        for y in np.linspace(-half_k * 0.94, half_k * 0.94, 11):
            points.append(np.array([x, y, height]))
    return np.array(points, dtype=np.float64)


def build_scene(*, open_side: bool = False) -> Scene:
    points_metric = _box_points(open_side)
    rotation = _rotation(np.array([0.3, -0.5, 1.0]), 0.5) @ _rotation(np.array([1.0, 0.2, 0.1]), 0.18)
    points_model = (points_metric / M_PER_UNIT) @ rotation
    views: list[dict] = []
    target = np.array([0.0, 0.0, 1.2])
    for index, angle in enumerate(np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False) + 0.3, start=1):
        center = np.array([6.5 * math.cos(angle), 6.5 * math.sin(angle), 1.5])
        views.append({"name": f"{index:06d}.jpg", "center": center,
                      "rotation": _look_at(center, target), "image_id": index})
    up_model = rotation.T @ np.array([0.0, 0.0, 1.0])
    return Scene(points_metric=points_metric, points_model=points_model,
                 point_ids=np.arange(1, points_metric.shape[0] + 1, dtype=np.int64),
                 rotation=rotation, up_model=up_model / np.linalg.norm(up_model), views=views)


def _project(scene: Scene, view: dict, index: int) -> tuple[float, float] | None:
    center = scene.camera_center_model(view)
    rotation = scene.camera_rotation(view)
    cam = rotation @ (scene.points_model[index] - center)
    if cam[2] <= 0.5:
        return None
    x = FOCAL * cam[0] / cam[2] + IMAGE_WIDTH / 2.0
    y = FOCAL * cam[1] / cam[2] + IMAGE_HEIGHT / 2.0
    if not (4.0 <= x <= IMAGE_WIDTH - 4.0 and 4.0 <= y <= IMAGE_HEIGHT - 4.0):
        return None
    return float(x), float(y)


def _write_text_model(work: Path, scene: Scene) -> None:
    model_dir = work / "sparse" / "0"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "cameras.txt").write_text(
        "# Camera list\n"
        f"1 PINHOLE {IMAGE_WIDTH} {IMAGE_HEIGHT} {FOCAL} {FOCAL} "
        f"{IMAGE_WIDTH / 2.0} {IMAGE_HEIGHT / 2.0}\n",
        encoding="ascii",
    )
    image_lines: list[str] = ["# Image list", "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME"]
    tracks: dict[int, list[tuple[int, int]]] = {}
    for view in scene.views:
        rotation = scene.camera_rotation(view)
        translation = -rotation @ scene.camera_center_model(view)
        quaternion = _quaternion(rotation)
        image_lines.append(
            f"{view['image_id']} {quaternion[0]:.17g} {quaternion[1]:.17g} "
            f"{quaternion[2]:.17g} {quaternion[3]:.17g} {translation[0]:.17g} "
            f"{translation[1]:.17g} {translation[2]:.17g} 1 {view['name']}"
        )
        entries: list[str] = []
        for index in range(scene.points_metric.shape[0]):
            pixel = _project(scene, view, index)
            if pixel is None:
                continue
            point_id = int(scene.point_ids[index])
            tracks.setdefault(point_id, []).append((view["image_id"], len(entries)))
            entries.append(f"{pixel[0]:.4f} {pixel[1]:.4f} {point_id}")
        image_lines.append(" ".join(entries))
    (model_dir / "images.txt").write_text("\n".join(image_lines) + "\n", encoding="ascii")

    point_lines = ["# 3D point list"]
    for index, point in enumerate(scene.points_model):
        point_id = int(scene.point_ids[index])
        if point_id not in tracks:
            continue
        track = " ".join(f"{image_id} {position}" for image_id, position in tracks[point_id])
        point_lines.append(
            f"{point_id} {point[0]:.9f} {point[1]:.9f} {point[2]:.9f} 200 200 200 0.4 {track}"
        )
    (model_dir / "points3D.txt").write_text("\n".join(point_lines) + "\n", encoding="ascii")


def prepare_work(tmp_path: Path, scene: Scene, *, meta: dict | None = None) -> Path:
    work = tmp_path / "work"
    work.mkdir(parents=True)
    _write_text_model(work, scene)
    (work / "frames.json").write_text(
        json.dumps([{"name": view["name"], "t": round(index * 0.5, 3), "kept": True,
                     "width": IMAGE_WIDTH, "height": IMAGE_HEIGHT}
                    for index, view in enumerate(scene.views)]), encoding="utf-8")
    payload = {"fps": 2.0, "source": "frames", "webxr": False, "gps": None}
    payload.update(meta or {})
    (work / "meta.json").write_text(json.dumps(payload), encoding="utf-8")
    (work / "sfm_report.json").write_text(
        json.dumps({"registered": len(scene.views), "total": len(scene.views),
                    "points": int(scene.points_metric.shape[0]),
                    "mean_reproj_px": 0.42}), encoding="utf-8")
    return work


@pytest.fixture(scope="module")
def scene() -> Scene:
    return build_scene()


@pytest.fixture()
def work(tmp_path: Path, scene: Scene) -> Path:
    return prepare_work(tmp_path, scene)


def test_jsonable_converts_numpy_and_non_finite_values():
    payload = {"value": np.float32(0.5), "count": np.int64(3), "flag": np.bool_(True),
               "bad": float("nan"), "nested": [np.float64(1.25), {"deep": np.int32(7)}]}
    out = E._jsonable(payload)
    assert out == {"value": 0.5, "count": 3, "flag": True, "bad": None,
                   "nested": [1.25, {"deep": 7}]}
    json.dumps(out)  # katı JSON: numpy/NaN kalmadı


# ---------------------------------------------------------------------------
# Blok bootstrap çerçevesi
# ---------------------------------------------------------------------------


def test_block_bootstrap_frames_shape_and_block_size():
    names = [f"{index:06d}.jpg" for index in range(1, 66)]
    samples, size = E.block_bootstrap_frames(names, reps=E.BOOTSTRAP_REPS, seed=0)
    assert size == 8  # sqrt(65) ≈ 8,06
    assert len(samples) == E.BOOTSTRAP_REPS
    for sample in samples:
        assert len(sample) == len(set(sample))  # tekrarlar teke indi
        assert set(sample) <= set(names)
        assert 1 <= len(sample) < len(names)  # blok çekme örneklemi daraltır


def test_block_bootstrap_frames_is_seeded_and_override_works():
    names = [f"{index:06d}.jpg" for index in range(1, 21)]
    first, size = E.block_bootstrap_frames(names, reps=5, seed=7, block_size=2)
    second, _ = E.block_bootstrap_frames(names, reps=5, seed=7, block_size=2)
    other, _ = E.block_bootstrap_frames(names, reps=5, seed=8, block_size=2)
    assert size == 2
    assert first == second
    assert first != other
    assert all(len(sample) <= 20 for sample in first)


def test_block_bootstrap_frames_empty_and_zero_reps():
    assert E.block_bootstrap_frames([], reps=10) == ([], 0)
    assert E.block_bootstrap_frames(["a.jpg"], reps=0) == ([], 0)


# ---------------------------------------------------------------------------
# σ hesabı ve X95
# ---------------------------------------------------------------------------


def test_sigma_from_samples_matches_mad_formula():
    sigma, median = E.sigma_from_samples([1.0, 2.0, 3.0, 4.0, 5.0])
    assert median == pytest.approx(3.0)
    # MAD = 1 → σ = 1,4826 · 1 / 3 = %49,42
    assert sigma == pytest.approx(100.0 * E.MAD_TO_SIGMA / 3.0)


def test_sigma_from_samples_rejects_degenerate_inputs():
    assert E.sigma_from_samples([]) == (None, None)
    assert E.sigma_from_samples([4.0]) == (None, None)
    assert E.sigma_from_samples([0.0, 0.0, 0.0]) == (None, None)
    sigma, median = E.sigma_from_samples([2.0, 2.0, 2.0, 2.5])
    assert median == pytest.approx(2.0)
    assert sigma == pytest.approx(0.0)


def test_x95_pct_combines_scale_and_geometry():
    assert E.x95_pct(17.24137931034483, 3.0) == pytest.approx(1.96 * math.hypot(17.24137931034483, 3.0))
    assert E.x95_pct(None, 3.0) is None
    assert E.x95_pct(5.0, None) is None


# ---------------------------------------------------------------------------
# Log uzayında birleştirme + Q testi
# ---------------------------------------------------------------------------


def test_combine_single_source_keeps_value_and_sigma():
    out = E.combine_log_space([{"name": "known:kisa", "m_per_unit": 0.96, "sigma_pct": 3.0}])
    assert out["m_per_unit"] == pytest.approx(0.96)
    assert out["sigma_pct"] == pytest.approx(3.0)
    assert out["consistent"] is True
    assert out["Q"] == pytest.approx(0.0)
    assert out["used"] == ["known:kisa"]


def test_combine_agreeing_sources_pools_in_log_space():
    first, second = 0.96, 0.98
    sigma_first, sigma_second = 3.0, 3.5
    out = E.combine_log_space([
        {"name": "known:kisa", "m_per_unit": first, "sigma_pct": sigma_first},
        {"name": "webxr", "m_per_unit": second, "sigma_pct": sigma_second},
    ])
    w1 = 1.0 / (sigma_first / 100.0) ** 2
    w2 = 1.0 / (sigma_second / 100.0) ** 2
    expected = math.exp((w1 * math.log(first) + w2 * math.log(second)) / (w1 + w2))
    assert out["m_per_unit"] == pytest.approx(expected)
    assert out["sigma_pct"] == pytest.approx(100.0 / math.sqrt(w1 + w2))
    assert out["consistent"] is True
    assert out["dof"] == 1
    assert out["chi2_crit"] == pytest.approx(3.8415, abs=1e-3)


def test_combine_disagreeing_sources_falls_back_to_min_sigma():
    out = E.combine_log_space([
        {"name": "known:uzun", "m_per_unit": 1.0, "sigma_pct": 3.0},
        {"name": "camera_height", "m_per_unit": 1.6, "sigma_pct": 17.24},
    ])
    assert out["consistent"] is False
    assert out["Q"] > out["chi2_crit"]
    assert out["m_per_unit"] == pytest.approx(1.0)  # en küçük σ (known) tek başına
    assert out["used"] == ["known:uzun"]
    assert any("uyuşmuyor" in warning for warning in out["warnings"])


def test_combine_without_sigma_uses_only_value_and_warns():
    out = E.combine_log_space([{"name": "osm", "m_per_unit": 1.2, "sigma_pct": None}])
    assert out["m_per_unit"] == pytest.approx(1.2)
    assert out["sigma_pct"] is None
    assert out["consistent"] is None
    assert any("σ" in warning for warning in out["warnings"])


def test_combine_without_sources_returns_none():
    out = E.combine_log_space([{"name": "osm", "m_per_unit": None, "sigma_pct": None}])
    assert out["m_per_unit"] is None
    assert out["sigma_pct"] is None
    assert out["used"] == []


# ---------------------------------------------------------------------------
# Kısmi cephe / alt sınır
# ---------------------------------------------------------------------------


def _axes(*, extents=(6.0, 5.5), perpendicular=(0.0, 3.0), lo=0.0, hi=6.0) -> dict:
    """Eksen 0'da ``extent`` ölçüsü (uçlar ``lo``/``hi``), eksen 1'de dik cepheler."""

    return {
        "axes": {
            0: {"best": max(extents), "best_method": "extent",
                "extents": list(extents),
                "facades": [
                    {"offset": -1.0, "lo": lo, "hi": lo + extents[0], "n": 900},
                    {"offset": 1.0, "lo": lo, "hi": lo + extents[1], "n": 800},
                ]},
            1: {"best": 4.0, "best_method": "separation",
                "facades": [{"offset": value, "lo": 0.0, "hi": 2.0, "n": 700 - 10 * index}
                            for index, value in enumerate(perpendicular)],
                "separation": 4.0},
        },
        "angle_deg": 0.0,
    }


def test_corner_support_marks_lower_bound_when_an_end_is_open():
    # uzun uzanım 0 → 6 birim; yalnız alt uçta (0,0) dik cephe var
    support = E.corner_support(_axes(perpendicular=(0.0,)), 0, thr=0.1, factor=3.0)
    assert support["checked"] is True
    assert support["lo"] is True
    assert support["hi"] is False
    assert support["lower_bound"] is True
    assert "üst uç" in support["reason"]


def test_corner_support_full_box_is_not_lower_bound():
    support = E.corner_support(_axes(perpendicular=(0.0, 6.0)), 0, thr=0.1, factor=3.0)
    assert support["lo"] is True and support["hi"] is True
    assert support["lower_bound"] is False


def test_corner_support_nothing_at_either_end_is_lower_bound():
    support = E.corner_support(_axes(perpendicular=(-3.0, 12.0)), 0, thr=0.1, factor=3.0)
    assert support["lo"] is False and support["hi"] is False
    assert support["lower_bound"] is True
    assert "iki uçta" in support["reason"]


def test_corner_support_separation_is_not_checked():
    support = E.corner_support(_axes(), 1, thr=0.1)
    assert support["checked"] is False
    assert support["lower_bound"] is False


def test_corner_support_tolerance_is_factor_times_threshold():
    # üst uçtaki dik cephe 0,35 birim ötede: eşik 1·0,1 = 0,1 → destek yok, 4·0,1 = 0,4 → var
    tight = E.corner_support(_axes(perpendicular=(0.0, 6.35)), 0, thr=0.1, factor=1.0)
    loose = E.corner_support(_axes(perpendicular=(0.0, 6.35)), 0, thr=0.1, factor=4.0)
    assert tight["hi"] is False
    assert loose["hi"] is True


# ---------------------------------------------------------------------------
# meta.known ayrıştırma ve kamera yüksekliği önseli
# ---------------------------------------------------------------------------


def test_known_specs_accepts_dict_list_and_aliases():
    specs, problems = E._known_specs({"known": {"name": "uzun", "m": 4.49}})
    assert specs == [("uzun", 4.49)] and problems == []
    specs, problems = E._known_specs({"known": [{"name": "short", "m": 2.3},
                                               {"name": "yükseklik", "m": 2.76}]})
    assert specs == [("kisa", 2.3), ("yukseklik", 2.76)] and problems == []


def test_known_specs_reports_bad_entries():
    specs, problems = E._known_specs({"known": {"name": "kapı", "m": 0.9}})
    assert specs == [] and any("tanınmadı" in problem for problem in problems)
    specs, problems = E._known_specs({"known": {"name": "uzun", "m": -1.0}})
    assert specs == [] and any("geçersiz metre" in problem for problem in problems)
    specs, problems = E._known_specs({"known": {"name": "uzun", "m": "çok"}})
    assert specs == [] and any("sayı değil" in problem for problem in problems)
    specs, problems = E._known_specs({"known": "uzun=4.49"})
    assert specs == [] and any("sözlük değil" in problem for problem in problems)
    assert E._known_specs({}) == ([], [])


def _cloud_with_ground(heights: list[float], *, plane_point=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0)) -> dict:
    centers = np.array([[0.0, 0.0, float(h)] for h in heights], dtype=np.float64)
    return {
        "centers": centers,
        "up": np.asarray(up, dtype=np.float64),
        "gravity": {"plane_point": None if plane_point is None else np.asarray(plane_point, float),
                    "source": "camera_axes+ground"},
        "points_model": np.zeros((10, 3)),
    }


def test_camera_height_source_uses_median_and_design_prior():
    cloud = _cloud_with_ground([1.2, 1.4, 1.45, 1.5, 1.7])
    source, warnings = E.source_camera_height(cloud)
    assert warnings == []
    assert source["m_per_unit"] == pytest.approx(1.45 / 1.45)
    assert source["sigma_pct"] == pytest.approx(100.0 * 0.25 / 1.45)
    assert source["sigma_pct"] == pytest.approx(17.24137931034483)


def test_camera_height_source_skipped_without_ground_plane():
    cloud = _cloud_with_ground([1.4], plane_point=None)
    source, warnings = E.source_camera_height(cloud)
    assert source["m_per_unit"] is None
    assert any("Zemin düzlemi bulunamadı" in warning for warning in warnings)


def test_camera_height_source_rejects_centers_below_ground():
    cloud = _cloud_with_ground([-1.0, -1.2, -0.9])
    source, warnings = E.source_camera_height(cloud)
    assert source["m_per_unit"] is None
    assert warnings


# ---------------------------------------------------------------------------
# OSM kaynağı (ağ yok)
# ---------------------------------------------------------------------------


def _osm_cloud() -> dict:
    """Model biriminde 8 × 4 (×2,5) kutu: m_per_unit = 0,5 olmalı."""

    half_u, half_k, height = 4.0, 2.0, 5.0
    points: list[np.ndarray] = []
    for y in (-half_k, half_k):
        for x in np.linspace(-half_u, half_u, 20):
            for z in np.linspace(0.2, height, 8):
                points.append(np.array([x, y, z]))
    for x in (-half_u, half_u):
        for y in np.linspace(-half_k, half_k, 10):
            for z in np.linspace(0.2, height, 8):
                points.append(np.array([x, y, z]))
    for x in np.linspace(-half_u * 0.9, half_u * 0.9, 12):
        for y in np.linspace(-half_k * 0.9, half_k * 0.9, 8):
            points.append(np.array([x, y, height]))
    return {
        "points_model": np.array(points, dtype=np.float64),
        "up": np.array([0.0, 0.0, 1.0]),
        "gravity": {"plane_point": np.array([0.0, 0.0, 0.0]), "source": "camera_axes+ground"},
        "centers": np.array([[0.0, 0.0, 1.45]]),
    }


def _footprints(short_m: float = 2.0, long_m: float = 4.0) -> list[dict]:
    half_u, half_k = long_m / 2.0, short_m / 2.0
    ring = [[-half_u, -half_k], [half_u, -half_k], [half_u, half_k], [-half_u, half_k]]
    return [{"osm_type": "way", "osm_id": 42, "name": "sentetik", "short_side_m": short_m,
             "long_side_m": long_m, "height_m": 2.5, "angle_rad": 0.0, "distance_m": 3.0,
             "rings_local": ring, "corners_2d": ring}]


def test_osm_source_skipped_without_gps(monkeypatch):
    called = {"count": 0}

    def fake_fetch(*args, **kwargs):  # pragma: no cover - çağrılmamalı
        called["count"] += 1
        return _footprints()

    monkeypatch.setattr("scale.osm_footprint.fetch_osm_footprints", fake_fetch)
    source, warnings = E.source_osm({}, _osm_cloud())
    assert source["m_per_unit"] is None
    assert called["count"] == 0
    assert warnings == []


def test_osm_source_network_failure_is_a_warning_not_a_crash(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("ağ yok")

    monkeypatch.setattr("scale.osm_footprint.fetch_osm_footprints", boom)
    source, warnings = E.source_osm({"gps": {"lat": 38.4, "lon": 27.1}}, _osm_cloud())
    assert source["m_per_unit"] is None
    assert any("OSM" in warning for warning in warnings)


def test_osm_source_verified_match_uses_ten_percent_prior(monkeypatch):
    monkeypatch.setattr("scale.osm_footprint.fetch_osm_footprints",
                        lambda *args, **kwargs: _footprints())
    source, warnings = E.source_osm({"gps": {"lat": 38.4, "lon": 27.1}}, _osm_cloud())
    assert source["m_per_unit"] == pytest.approx(0.5, rel=0.10)
    assert source["sigma_pct"] == pytest.approx(E.OSM_SIGMA_PCT)
    assert warnings == []


def test_osm_source_weak_match_is_not_used(monkeypatch):
    # ayak izi 4 × 2 m yerine 8 × 6 m: köşe eşleşmesi zayıf
    monkeypatch.setattr("scale.osm_footprint.fetch_osm_footprints",
                        lambda *args, **kwargs: _footprints(short_m=6.0, long_m=8.0))
    source, warnings = E.source_osm({"gps": {"lat": 38.4, "lon": 27.1}}, _osm_cloud())
    assert source["sigma_pct"] is None
    assert any("zayıf eşleşiyor" in warning for warning in warnings)


# ---------------------------------------------------------------------------
# Uçtan uca: sentetik COLMAP modeli
# ---------------------------------------------------------------------------


def test_estimate_without_scale_sources_reports_ratios_only(work: Path):
    payload = E.estimate(work, reps=6, allow_network=False)
    assert payload["ok"] is True
    assert payload["scale"]["m_per_unit"] is None
    assert payload["error_x95_pct"] is None
    assert payload["calibrated"] is False
    assert payload["registered"] == 8 and payload["total"] == 8
    assert payload["reproj_px"] == pytest.approx(0.42)
    dims = payload["dims"]
    assert set(dims) == {"uzun", "kisa", "yukseklik"}
    for dim in dims:
        assert dims[dim]["m"] is None
        assert dims[dim]["x95_pct"] is None
        assert dims[dim]["ratio_to_uzun"] is not None
    assert dims["uzun"]["ratio_to_uzun"] == pytest.approx(1.0)
    assert any("ölçek uydurulmadı" in warning for warning in payload["warnings"])
    written = json.loads((work / "estimate.json").read_text(encoding="utf-8"))
    assert written["scale"]["m_per_unit"] is None


def test_estimate_with_known_facade_recovers_metric_dimensions(tmp_path: Path, scene: Scene):
    work = prepare_work(tmp_path, scene, meta={"known": {"name": "kisa", "m": BUILDING_M["kisa"]}})
    payload = E.estimate(work, reps=8, allow_network=False)
    scale = payload["scale"]
    assert scale["m_per_unit"] == pytest.approx(M_PER_UNIT, rel=0.03)
    assert scale["sigma_pct"] == pytest.approx(E.USER_LENGTH_SIGMA_PCT, rel=0.01)
    assert scale["consistent"] is True
    used = [source["name"] for source in scale["sources"] if source["used"]]
    assert used == ["known:kisa"]
    dims = payload["dims"]
    assert dims["kisa"]["m"] == pytest.approx(BUILDING_M["kisa"], rel=0.02)
    assert dims["uzun"]["m"] == pytest.approx(BUILDING_M["uzun"], rel=0.05)
    assert dims["yukseklik"]["m"] == pytest.approx(BUILDING_M["yukseklik"], rel=0.08)
    assert payload["error_x95_pct"] == pytest.approx(
        max(dims[dim]["x95_pct"] for dim in dims))
    assert dims["kisa"]["x95_pct"] is not None and dims["uzun"]["x95_pct"] is not None
    # kamera yüksekliği önseli de hesaplanır (zemin düzlemi var) ve birleştirmeye katılır
    names = [source["name"] for source in scale["sources"]]
    assert "camera_height" in names and "webxr" in names and "osm" in names


def test_estimate_contradictory_known_measurements_are_flagged(tmp_path: Path, scene: Scene):
    work = prepare_work(tmp_path, scene, meta={"known": [{"name": "uzun", "m": BUILDING_M["uzun"]},
                                                         {"name": "kisa", "m": 1.0}]})
    payload = E.estimate(work, reps=6, allow_network=False)
    scale = payload["scale"]
    assert scale["consistent"] is False
    assert scale["Q"] > scale["chi2_crit"]
    assert len([source for source in scale["sources"] if source["used"]]) == 1
    assert any("uyuşmuyor" in warning for warning in payload["warnings"])


def test_estimate_lower_bound_flag_on_partial_facade(tmp_path: Path):
    partial = build_scene(open_side=True)
    work = prepare_work(tmp_path, partial, meta={"known": {"name": "kisa", "m": BUILDING_M["kisa"]}})
    payload = E.estimate(work, reps=6, allow_network=False)
    uzun = payload["dims"]["uzun"]
    assert uzun["method"] == "extent"
    assert uzun["lower_bound"] is True
    assert any("alt sınır" in warning for warning in payload["warnings"])
    # ölçek alt sınır kenarından kurulmadı (known kisa, separation) → o uyarı çıkmamalı
    assert not any("Ölçek alt sınır işaretli" in warning for warning in payload["warnings"])


def test_estimate_json_matches_contract(work: Path):
    payload = E.estimate(work, reps=6, allow_network=False)
    assert set(payload) >= {"ok", "registered", "total", "reproj_px", "scale", "dims",
                            "error_x95_pct", "calibrated", "warnings", "files"}
    assert set(payload["scale"]) >= {"m_per_unit", "sigma_pct", "consistent", "Q", "sources"}
    for dim in ("uzun", "kisa", "yukseklik"):
        assert set(payload["dims"][dim]) >= {"m", "x95_pct", "lower_bound", "method",
                                             "sigma_g_pct"}
    assert payload["files"] == {"building_ply": "building.ply", "preview_top": "preview_top.png",
                                "preview_3d": "preview_3d.png"}
    assert payload["calibrated"] is False
    for source in payload["scale"]["sources"]:
        assert set(source) >= {"name", "m_per_unit", "sigma_pct", "used", "note"}


def test_estimate_missing_sparse_model_reports_failure(tmp_path: Path):
    work = tmp_path / "work"
    work.mkdir()
    payload = E.estimate(work, reps=4, allow_network=False)
    assert payload["ok"] is False
    assert payload["scale"]["m_per_unit"] is None
    assert any("Seyrek model okunamadı" in warning for warning in payload["warnings"])
    assert json.loads((work / "estimate.json").read_text(encoding="utf-8"))["ok"] is False


def test_cli_writes_estimate_and_returns_zero(work: Path):
    code = E.main(["--work", str(work), "--reps", "4", "--no-network", "--seed", "3"])
    assert code == 0
    payload = json.loads((work / "estimate.json").read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["bootstrap"]["reps"] == 4


def test_cli_rejects_work_without_sparse_model(tmp_path: Path):
    work = tmp_path / "empty"
    work.mkdir()
    assert E.main(["--work", str(work), "--no-network"]) == 2


def test_estimate_writes_progress_free_output_only(tmp_path: Path, scene: Scene):
    """C1 yalnız estimate.json yazar; ``progress.json`` C2 (worker) işidir."""

    work = prepare_work(tmp_path, scene, meta={"known": {"name": "kisa", "m": 2.0}})
    before = {path.name for path in work.iterdir()}
    E.estimate(work, reps=4, allow_network=False)
    after = {path.name for path in work.iterdir()}
    assert after - before == {"estimate.json"}
