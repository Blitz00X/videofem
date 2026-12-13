"""A4 (recon.metric + recon.evaluate) için hızlı, ağsız testler.

Sentetik sahne: 5 x 8 x 3 m kutu bina + zemin, 8 kamera. Model çerçevesi
kasten döndürülmüş ve ölçeklenmiştir (0.37 birim/metre) ki yerçekimi, ölçek ve
çerçeve dönüşümü gerçekten sınansın. COLMAP modeli metin biçiminde yazılıp
pycolmap ile geri okunur; ağ, model indirme ve gerçek veri kullanılmaz.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recon import evaluate, metric  # noqa: E402

SCALE_TRUE = 0.37  # model birimi / metre
BUILDING = {"x": 5.0, "y": 8.0, "z": 3.0}
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 960
FOCAL = 800.0


# ---------------------------------------------------------------------------
# Sentetik sahne
# ---------------------------------------------------------------------------


@dataclass
class View:
    name: str
    center: np.ndarray
    rotation: np.ndarray  # dünya(metre) -> kamera
    image_id: int = 0

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cam = (np.asarray(points, dtype=np.float64) - self.center) @ self.rotation.T
        depth = cam[:, 2]
        safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
        pixels = np.column_stack(
            (FOCAL * cam[:, 0] / safe + IMAGE_WIDTH / 2.0, FOCAL * cam[:, 1] / safe + IMAGE_HEIGHT / 2.0)
        )
        return pixels, depth


@dataclass
class Scene:
    points_metric: np.ndarray
    point_ids: np.ndarray
    building_mask: np.ndarray
    views: list[View]
    rotation_model_to_metric: np.ndarray
    up_model: np.ndarray
    scale: float

    def to_model(self, points_metric: np.ndarray) -> np.ndarray:
        return (np.asarray(points_metric, dtype=np.float64) @ self.rotation_model_to_metric) / self.scale

    def to_metric(self, points_model: np.ndarray) -> np.ndarray:
        return self.scale * (np.asarray(points_model, dtype=np.float64) @ self.rotation_model_to_metric.T)

    def model_view_pose(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        rotation = view.rotation @ self.rotation_model_to_metric
        translation = -(view.rotation @ view.center) / self.scale
        return rotation, translation


def _look_at(center: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Dünya→kamera dönüşümü (COLMAP kuralı: x sağ, y aşağı, z ileri)."""

    forward = target - center
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.vstack([right, down, forward])


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def build_scene() -> Scene:
    """Bina + zemin noktaları, 8 kamera, döndürülmüş/ölçeklenmiş model çerçevesi."""

    half_x = BUILDING["x"] / 2.0
    half_y = BUILDING["y"] / 2.0
    height = BUILDING["z"]

    points: list[np.ndarray] = []
    building_flags: list[bool] = []

    corners = [
        (-half_x, -half_y, 0.0),
        (half_x, -half_y, 0.0),
        (half_x, half_y, 0.0),
        (-half_x, half_y, 0.0),
        (-half_x, -half_y, height),
        (half_x, -half_y, height),
        (half_x, half_y, height),
        (-half_x, half_y, height),
    ]
    for corner in corners:
        points.append(np.array(corner, dtype=np.float64))
        building_flags.append(True)

    # Duvar ızgarası (her cephede 6x4 nokta).
    for x in (-half_x, half_x):
        for z in np.linspace(0.2, height - 0.2, 4):
            for y in np.linspace(-half_y * 0.9, half_y * 0.9, 6):
                points.append(np.array([x, y, z], dtype=np.float64))
                building_flags.append(True)
    for y in (-half_y, half_y):
        for z in np.linspace(0.2, height - 0.2, 4):
            for x in np.linspace(-half_x * 0.9, half_x * 0.9, 5):
                points.append(np.array([x, y, z], dtype=np.float64))
                building_flags.append(True)
    # Çatı ızgarası.
    for x in np.linspace(-half_x * 0.8, half_x * 0.8, 4):
        for y in np.linspace(-half_y * 0.8, half_y * 0.8, 5):
            points.append(np.array([x, y, height], dtype=np.float64))
            building_flags.append(True)
    # Zemin (binadan geniş) — düzlem kestirimini ve kesimi zorlar.
    for x in np.linspace(-9.0, 9.0, 13):
        for y in np.linspace(-11.0, 11.0, 15):
            points.append(np.array([x, y, 0.0], dtype=np.float64))
            building_flags.append(False)

    points_metric = np.array(points, dtype=np.float64)

    views: list[View] = []
    angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False) + 0.25
    target = np.array([0.0, 0.0, 1.4])
    for index, angle in enumerate(angles, start=1):
        center = np.array([8.5 * math.cos(angle), 8.5 * math.sin(angle), 1.6])
        views.append(View(name=f"{index:06d}.jpg", center=center, rotation=_look_at(center, target), image_id=index))

    rotation_model_to_metric = _rotation(np.array([0.3, -0.5, 1.0]), 0.63) @ _rotation(
        np.array([1.0, 0.2, 0.1]), 0.21
    )
    up_model = rotation_model_to_metric.T @ np.array([0.0, 0.0, 1.0])

    return Scene(
        points_metric=points_metric,
        point_ids=np.arange(1, points_metric.shape[0] + 1, dtype=np.int64),
        building_mask=np.array(building_flags, dtype=bool),
        views=views,
        rotation_model_to_metric=rotation_model_to_metric,
        up_model=up_model / np.linalg.norm(up_model),
        scale=SCALE_TRUE,
    )


def _visible(scene: Scene, view: View, index: int) -> tuple[float, float] | None:
    pixels, depth = view.project(scene.points_metric[index : index + 1])
    if depth[0] <= 0.5:
        return None
    x, y = float(pixels[0, 0]), float(pixels[0, 1])
    if not (4.0 <= x <= IMAGE_WIDTH - 4.0 and 4.0 <= y <= IMAGE_HEIGHT - 4.0):
        return None
    return x, y


def _best_pair(scene: Scene, index_a: int, index_b: int) -> list[View]:
    """İki uç için en geniş üçgenleme açısını veren iki kareyi seçer."""

    visible: list[View] = []
    for view in scene.views:
        if _visible(scene, view, index_a) and _visible(scene, view, index_b):
            visible.append(view)
    assert len(visible) >= 3, "sentetik sahnede yeterli ortak görünürlük yok"

    def angle(view_i: View, view_j: View, index: int) -> float:
        point = scene.points_metric[index]
        first = point - view_i.center
        second = point - view_j.center
        cosine = float(first @ second) / (np.linalg.norm(first) * np.linalg.norm(second))
        return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

    best = (0.0, visible[0], visible[1])
    for i in range(len(visible)):
        for j in range(i + 1, len(visible)):
            score = min(angle(visible[i], visible[j], index_a), angle(visible[i], visible[j], index_b))
            if score > best[0]:
                best = (score, visible[i], visible[j])
    return [best[1], best[2]]


def _known_spec(scene: Scene, name: str, index_a: int, index_b: int, metres: float) -> str:
    views = _best_pair(scene, index_a, index_b)
    chunks = []
    for index in (index_a, index_b):
        observations = []
        for view in views:
            pixel = _visible(scene, view, index)
            assert pixel is not None
            observations.append(f"{view.name}:{pixel[0]:.2f},{pixel[1]:.2f}")
        chunks.append(";".join(observations))
    return f"{name}:{chunks[0]}|{chunks[1]}={metres}"


def _write_text_model(work: Path, scene: Scene) -> None:
    """Sentetik sahneyi COLMAP metin modeli olarak yazar (sparse/0)."""

    model_dir = work / "sparse" / "0"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "cameras.txt").write_text(
        "# Camera list\n"
        f"1 PINHOLE {IMAGE_WIDTH} {IMAGE_HEIGHT} {FOCAL} {FOCAL} "
        f"{IMAGE_WIDTH / 2.0} {IMAGE_HEIGHT / 2.0}\n",
        encoding="ascii",
    )

    points_model = scene.to_model(scene.points_metric)

    # Gözlemler: her karede görünen bina noktaları (en çok 60).
    image_lines: list[str] = ["# Image list"]
    tracks: dict[int, list[tuple[int, int]]] = {}
    for view in scene.views:
        rotation, translation = scene.model_view_pose(view)
        quaternion = _quaternion(rotation)
        image_lines.append(
            "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME"
        )
        image_lines.append(
            "{image_id} {qw:.17g} {qx:.17g} {qy:.17g} {qz:.17g} "
            "{tx:.17g} {ty:.17g} {tz:.17g} 1 {name}".format(
                image_id=view.image_id,
                qw=quaternion[0],
                qx=quaternion[1],
                qy=quaternion[2],
                qz=quaternion[3],
                tx=translation[0],
                ty=translation[1],
                tz=translation[2],
                name=view.name,
            )
        )
        entries = []
        for index in range(scene.points_metric.shape[0]):
            pixel = _visible(scene, view, int(index))
            if pixel is None:
                continue
            point_id = int(scene.point_ids[index])
            # point2d_idx, o karedeki POINTS2D listesindeki sıradır.
            tracks.setdefault(point_id, []).append((view.image_id, len(entries)))
            entries.append(f"{pixel[0]:.4f} {pixel[1]:.4f} {point_id}")
        image_lines.append(" ".join(entries))
    (model_dir / "images.txt").write_text("\n".join(image_lines) + "\n", encoding="ascii")

    point_lines = ["# 3D point list"]
    for index, point in enumerate(points_model):
        point_id = int(scene.point_ids[index])
        if point_id not in tracks:
            continue
        track = " ".join(f"{image_id} {position}" for image_id, position in tracks[point_id])
        point_lines.append(
            f"{point_id} {point[0]:.9f} {point[1]:.9f} {point[2]:.9f} 200 200 200 0.4 {track}"
        )
    (model_dir / "points3D.txt").write_text("\n".join(point_lines) + "\n", encoding="ascii")


def _quaternion(rotation: np.ndarray) -> tuple[float, float, float, float]:
    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (matrix[2, 1] - matrix[1, 2]) / s
        qy = (matrix[0, 2] - matrix[2, 0]) / s
        qz = (matrix[1, 0] - matrix[0, 1]) / s
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        s = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        qw = (matrix[2, 1] - matrix[1, 2]) / s
        qx = 0.25 * s
        qy = (matrix[0, 1] + matrix[1, 0]) / s
        qz = (matrix[0, 2] + matrix[2, 0]) / s
    elif matrix[1, 1] > matrix[2, 2]:
        s = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        qw = (matrix[0, 2] - matrix[2, 0]) / s
        qx = (matrix[0, 1] + matrix[1, 0]) / s
        qy = 0.25 * s
        qz = (matrix[1, 2] + matrix[2, 1]) / s
    else:
        s = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        qw = (matrix[1, 0] - matrix[0, 1]) / s
        qx = (matrix[0, 2] + matrix[2, 0]) / s
        qy = (matrix[1, 2] + matrix[2, 1]) / s
        qz = 0.25 * s
    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz
    return float(qw), float(qx), float(qy), float(qz)


def _footprint_cache(scene: Scene, metres: bool = True) -> list[dict]:
    """OSM ayak izi önbelleği (ENU; bina merkezi orijinde)."""

    half_x = BUILDING["x"] / 2.0
    half_y = BUILDING["y"] / 2.0
    ring = [
        [-half_x, -half_y],
        [half_x, -half_y],
        [half_x, half_y],
        [-half_x, half_y],
    ]
    return [
        {
            "osm_type": "way",
            "osm_id": 123456,
            "name": "Sentetik bina",
            "short_side_m": BUILDING["x"],
            "long_side_m": BUILDING["y"],
            "height_m": BUILDING["z"],
            "angle_rad": math.pi / 2.0,
            "distance_m": 0.0,
            "rings_local": ring,
            "corners_2d": ring,
        }
    ]


def _prepare_work(tmp_path: Path, scene: Scene) -> Path:
    work = tmp_path / "work"
    (work / "frames").mkdir(parents=True)
    _write_text_model(work, scene)
    frames = [
        {"name": view.name, "t": round(index * 0.5, 3), "src": "sentetik", "sharpness": None,
         "kept": True, "reason": "test", "width": IMAGE_WIDTH, "height": IMAGE_HEIGHT}
        for index, view in enumerate(scene.views)
    ]
    (work / "frames.json").write_text(json.dumps(frames), encoding="utf-8")
    (work / "meta.json").write_text(
        json.dumps({"fps": 2.0, "duration": len(scene.views) * 0.5, "source": "frames",
                    "webxr": False, "gps": None}),
        encoding="utf-8",
    )
    (work / "sfm_report.json").write_text(
        json.dumps({"registered": len(scene.views), "total": len(scene.views),
                    "points": int(scene.points_metric.shape[0]), "mean_reproj_px": 0.42}),
        encoding="utf-8",
    )
    (work / "osm_cache.json").write_text(
        json.dumps(_footprint_cache(scene)), encoding="utf-8"
    )
    return work


@pytest.fixture(scope="module")
def scene() -> Scene:
    return build_scene()


@pytest.fixture()
def work(tmp_path: Path, scene: Scene) -> Path:
    return _prepare_work(tmp_path, scene)


# ---------------------------------------------------------------------------
# Ayrıştırma
# ---------------------------------------------------------------------------


def test_parse_known_spec_general_and_short_forms():
    general = metric.parse_known_spec(
        "cephe:000001.jpg:100,100;000002.jpg:110,105|000001.jpg:900,100;000002.jpg:905,110=4.5"
    )
    assert general.name == "cephe"
    assert general.metres == 4.5
    assert len(general.endpoints) == 2
    assert len(general.endpoints[0]) == 2

    short = metric.parse_known_spec("kapi:000003.jpg:120,340:400,340=0.9")
    assert short.name == "kapi"
    assert short.endpoints == (
        (("000003.jpg", 120.0, 340.0),),
        (("000003.jpg", 400.0, 340.0),),
    )

    unnamed = metric.parse_known_spec("000003.jpg:1,2|000003.jpg:3,4=1.0")
    assert unnamed.name == "olcu"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1.0",
        "a:1,2|3,4=-1.0",
        "a:1,2|3,4=0",
        "kalabalik:1,2:3,4:5,6=1.0",
        "a:img.jpg:1,2|img.jpg:3,4=abc",
    ],
)
def test_parse_known_spec_rejects_bad_text(text):
    with pytest.raises(metric.MetricError):
        metric.parse_known_spec(text)


def test_parse_known_3d_forms_and_errors():
    spec = metric.parse_known_3d("kisa:12,34=2.3")
    assert spec.point_ids == (12, 34)
    assert spec.metres == 2.3
    assert spec.signature == "known_3d|12,34"
    assert metric.parse_known_3d("7,9=1.5").name == "3d"
    for bad in ("7=1.5", "7,7=1.5", "7,a=1.5", "7,9=-1"):
        with pytest.raises(metric.MetricError):
            metric.parse_known_3d(bad)


# ---------------------------------------------------------------------------
# Geometri
# ---------------------------------------------------------------------------


def test_rotation_up_to_z_maps_up_and_stays_proper(scene: Scene):
    rotation = metric.rotation_up_to_z(scene.up_model)
    mapped = rotation @ scene.up_model
    assert np.allclose(mapped, [0.0, 0.0, 1.0], atol=1e-9)
    assert float(np.linalg.det(rotation)) == pytest.approx(1.0, abs=1e-9)
    assert np.allclose(metric.rotation_up_to_z([0.0, 0.0, 1.0]), np.eye(3))
    flipped = metric.rotation_up_to_z([0.0, 0.0, -1.0])
    assert np.allclose(flipped @ np.array([0.0, 0.0, -1.0]), [0.0, 0.0, 1.0])
    with pytest.raises(metric.MetricError):
        metric.rotation_up_to_z([0.0, 0.0, 0.0])


def test_ransac_plane_and_gravity_recover_up(scene: Scene, work: Path):
    points_model = scene.to_model(scene.points_metric)
    ground = points_model[~scene.building_mask]
    rng = np.random.default_rng(0)
    noisy = ground + rng.normal(scale=1e-4, size=ground.shape)
    plane = metric.ransac_plane(noisy, threshold=1e-3)
    assert abs(float(plane["normal"] @ scene.up_model)) == pytest.approx(1.0, abs=1e-3)
    assert plane["inlier_fraction"] > 0.8

    model = metric.load_sparse_model(work / "sparse" / "0")
    gravity = metric.estimate_gravity(
        points_model, model.centers, camera_ups=model.camera_ups
    )
    angle = math.degrees(
        math.acos(max(-1.0, min(1.0, float(gravity["up"] @ scene.up_model))))
    )
    assert angle < 1.5, f"yerçekimi {angle:.2f}° sapmalı"
    assert gravity["source"] == "camera_axes+ground"
    assert gravity["sign_ambiguous"] is False
    assert gravity["plane_point"] is not None

    # Zemin yüksekliği: düzlem noktası zeminde olmalı (0 m).
    height = float(scene.to_metric(gravity["plane_point"].reshape(1, 3))[0, 2])
    assert abs(height) < 0.05


def test_estimate_gravity_manual_and_insufficient_points():
    manual = metric.estimate_gravity(
        np.random.default_rng(0).normal(size=(50, 3)), None, manual_up=[0.0, 0.0, 2.0]
    )
    assert manual["source"] == "manual"
    assert np.allclose(manual["up"], [0.0, 0.0, 1.0])
    with pytest.raises(metric.MetricError):
        metric.estimate_gravity(np.zeros((2, 3)))


def test_transform_points_matches_expected(scene: Scene):
    rotation = metric.rotation_up_to_z(scene.up_model)
    transformed = metric.transform_points(scene.points_metric[:5], 2.0, rotation, [1.0, 2.0, 3.0])
    expected = 2.0 * (scene.points_metric[:5] @ rotation.T) + np.array([1.0, 2.0, 3.0])
    assert np.allclose(transformed, expected)


def test_triangulation_recovers_corner(scene: Scene, work: Path):
    model = metric.load_sparse_model(work / "sparse" / "0")
    index = 4  # üst köşe (-half_x, -half_y, height)
    truth_metric = scene.points_metric[index]
    views = _best_pair(scene, 0, 4)
    observations = []
    for view in views:
        pixel = _visible(scene, view, index)
        assert pixel is not None
        observations.append((view.name, float(f"{pixel[0]:.2f}"), float(f"{pixel[1]:.2f}")))
    solved = metric.triangulate_observations(model, observations)
    assert solved["method"] == "triangulation"
    assert solved["angle_deg"] is not None and solved["angle_deg"] > 3.0
    estimated_metric = scene.scale * (
        scene.rotation_model_to_metric @ solved["point"]
    )
    error = float(np.linalg.norm(estimated_metric - truth_metric))
    assert error < 0.05, f"üçgenleme hatası {error:.3f} m"
    assert solved["sigma_model"] is not None and solved["sigma_model"] > 0.0


def test_ray_snap_single_view_reports_unknown_sigma(scene: Scene, work: Path):
    model = metric.load_sparse_model(work / "sparse" / "0")
    view = scene.views[0]
    pixel = _visible(scene, view, 2)
    assert pixel is not None
    solved = metric.triangulate_observations(
        model, [(view.name, round(pixel[0], 1), round(pixel[1], 1))]
    )
    assert solved["method"] == "ray_snap"
    assert solved["sigma_model"] is None
    assert solved["n_candidates"] >= 1


def test_triangulation_rejects_unknown_and_degenerate(scene: Scene, work: Path):
    model = metric.load_sparse_model(work / "sparse" / "0")
    with pytest.raises(metric.MetricError):
        metric.triangulate_observations(model, [("yok.jpg", 10.0, 10.0)])
    with pytest.raises(metric.MetricError):
        metric.triangulate_observations(model, [(scene.views[0].name, -500.0, -500.0)])


# ---------------------------------------------------------------------------
# Ölçek kaynakları ve birleştirme
# ---------------------------------------------------------------------------


def test_known_edge_scale_recovers_true_scale(scene: Scene, work: Path):
    model = metric.load_sparse_model(work / "sparse" / "0")
    spec = metric.parse_known_spec(_known_spec(scene, "cephe", 0, 1, BUILDING["x"]))
    sources = metric.scale_from_known(model, [spec])
    assert len(sources) == 1
    source = sources[0]
    assert source["value"] is not None, source.get("error")
    assert source["value"] == pytest.approx(SCALE_TRUE, rel=0.02)
    assert source["sigma_pct"] is not None and 0.0 < source["sigma_pct"] < 5.0
    assert source["detail"]["sigma_components"]["relative_model_pct"] > 0.0


def test_known_3d_scale_is_exact(scene: Scene, work: Path):
    model = metric.load_sparse_model(work / "sparse" / "0")
    point_a = int(scene.point_ids[0])
    point_b = int(scene.point_ids[1])
    spec = metric.parse_known_3d(f"kisa:{point_a},{point_b}={BUILDING['x']}")
    measured = metric.measure_segment(model, spec)
    assert measured["m_per_unit"] == pytest.approx(SCALE_TRUE, rel=1e-9)
    assert measured["sigma_pct"] is not None


def test_known_spec_failure_is_reported_not_hidden(work: Path):
    model = metric.load_sparse_model(work / "sparse" / "0")
    spec = metric.parse_known_spec("hayalet:yok.jpg:1,1|yok.jpg:2,2=1.0")
    sources = metric.scale_from_known(model, [spec])
    assert sources[0]["value"] is None
    assert "kayıtlı değil" in sources[0]["error"]


def _source(kind: str, value: float, sigma: float | None, name: str | None = None) -> dict:
    return {
        "name": name or kind,
        "kind": kind,
        "value": value,
        "sigma_pct": sigma,
        "signature": f"{kind}|test",
    }


def test_combine_scale_sources_priority_and_blend():
    sources = [
        _source("osm", 0.380, 1.2),
        _source("known", 0.370, 0.8),
    ]
    combined = metric.combine_scale_sources(sources, threshold_pct=3.0)
    assert combined["primary"]["kind"] == "known"
    assert combined["method"].startswith("combined(")
    assert 0.370 <= combined["m_per_unit"] <= 0.380
    assert combined["sigma_pct"] is not None
    assert all(item["used"] for item in combined["sources"])

    without_blend = metric.combine_scale_sources(sources, combine=False)
    assert without_blend["method"] == "known"
    assert without_blend["m_per_unit"] == pytest.approx(0.370)


def test_combine_scale_sources_conflict_is_reported():
    sources = [_source("known", 0.370, 0.8), _source("osm", 0.450, 1.0)]
    combined = metric.combine_scale_sources(sources, threshold_pct=3.0)
    osm_entry = next(item for item in combined["sources"] if item["kind"] == "osm")
    assert osm_entry["used"] is False
    assert osm_entry["agrees"] is False
    assert osm_entry["difference_pct"] > 10.0
    assert combined["warnings"], "çelişki uyarısı yazılmalı"


def test_combine_scale_sources_forced_and_empty():
    sources = [_source("osm", 0.380, 1.2), _source("known", 0.370, 0.8)]
    forced = metric.combine_scale_sources(sources, forced="osm", combine=False)
    assert forced["primary"]["kind"] == "osm"
    assert forced["m_per_unit"] == pytest.approx(0.380)
    with pytest.raises(metric.MetricError):
        metric.combine_scale_sources(sources, forced="webxr")
    with pytest.raises(metric.MetricError):
        metric.combine_scale_sources([{"name": "x", "kind": "osm", "value": None}])


def test_scale_from_webxr_needs_matching_times(scene: Scene, work: Path):
    model = metric.load_sparse_model(work / "sparse" / "0")
    missing = metric.scale_from_webxr(model, work)
    assert missing["value"] is None and "webxr.json" in missing["error"]

    # WebXR konumları metre cinsinden gerçek kamera merkezleridir.
    trajectory = [
        {"t": index * 0.5, "position": view.center.tolist()}
        for index, view in enumerate(scene.views)
    ]
    (work / "webxr.json").write_text(json.dumps(trajectory), encoding="utf-8")
    volume = metric.scale_from_webxr(model, work)
    assert volume["value"] == pytest.approx(SCALE_TRUE, rel=0.02), volume.get("error")
    assert volume["sigma_pct"] is not None


def test_scale_from_osm_recovers_scale_and_orientation(scene: Scene):
    points_model = scene.to_model(scene.points_metric)
    entry = metric.scale_from_osm(
        points_model,
        footprint=_footprint_cache(scene)[0],
        up=scene.up_model,
        plane_point=scene.to_model(np.array([[0.0, 0.0, 0.0]]))[0],
        source_text={"origin": "test"},
    )
    assert entry["value"] == pytest.approx(SCALE_TRUE, rel=0.05)
    assert entry["sigma_pct"] is not None and entry["sigma_pct"] < 5.0
    assert entry["detail"]["iou"] > 0.85
    # OBB, extract_topdown_obb içinde yatay %2-98 kırpıldığı için seyrek köşeli
    # bulutlarda gerçek zarftan ~%3-5 küçük çıkar; bu bilinen yanlılıktır.
    assert entry["detail"]["aspect_mismatch_pct"] < 8.0
    assert entry["detail"]["corner_deviation_m"]["mean_m"] < 0.6
    rotation = np.asarray(entry["frame"]["rotation"])
    assert np.allclose(rotation @ scene.up_model, [0.0, 0.0, 1.0], atol=1e-9)
    # ENU çerçevesinde bina uzun ekseni kuzey-güney olmalı (OSM angle = pi/2).
    metric_points = scene.scale * (points_model @ rotation.T)
    assert metric_points[:, 2].min() == pytest.approx(0.0, abs=0.05)


def test_polygon_helpers_and_crop():
    ring = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    inside = metric.points_in_polygon(np.array([[0.0, 0.0], [2.0, 0.0], [0.5, 0.5]]), ring)
    assert inside.tolist() == [True, False, True]
    distances = metric.distance_to_polygon(np.array([[0.0, 0.0], [2.0, 0.0]]), ring)
    assert distances[0] == pytest.approx(1.0)
    assert distances[1] == pytest.approx(1.0)
    assert metric.polygon_iou(ring, ring) == pytest.approx(1.0)
    cropped = metric.crop_by_polygon(
        np.array([[0.0, 0.0, 5.0], [1.4, 0.0, 5.0], [9.0, 9.0, 5.0]]), ring, buffer_m=0.5
    )
    assert cropped.tolist() == [True, True, False]


def test_write_ply_round_trip(tmp_path: Path):
    points = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    colors = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)
    target = tmp_path / "nokta.ply"
    metric.write_ply(target, points, colors)
    text = target.read_text(encoding="ascii")
    assert "property uchar red" in text
    assert np.allclose(metric.read_ply_xyz(str(target)), points)


# ---------------------------------------------------------------------------
# Uçtan uca: metric + evaluate
# ---------------------------------------------------------------------------


def test_metric_end_to_end_writes_scale_and_metric_outputs(scene: Scene, work: Path):
    known = _known_spec(scene, "cephe", 0, 1, BUILDING["x"])
    code = metric.main(
        [
            "--work",
            str(work),
            "--known",
            known,
            "--osm-cache",
            str(work / "osm_cache.json"),
            "--crop-buffer",
            "0.3",
        ]
    )
    assert code == 0

    payload = json.loads((work / "scale.json").read_text(encoding="utf-8"))
    assert payload["m_per_unit"] == pytest.approx(SCALE_TRUE, rel=0.03)
    assert payload["method"] == "known"
    assert payload["sigma_pct"] is not None
    assert len(payload["gravity"]) == 3
    assert payload["crop"]["method"] == "osm"
    assert (work / "metric" / "points.ply").exists()
    assert (work / "metric" / "building.ply").exists()
    assert payload["osm"]["used_for_scale"] is False

    # Çerçeve tutarlılığı: scale.json'daki dönüşüm çapa noktasını
    # anchor_metric'e taşımalı (çapa döndürülmüş/model çerçevesi karışmasın).
    frame = payload["frame"]
    rotation = np.asarray(frame["rotation"])
    translation = np.asarray(frame["translation"])
    anchor_rotated = np.asarray(frame["anchor_rotated"])
    anchor_metric = np.asarray(frame["anchor_metric"])
    mapped = payload["m_per_unit"] * anchor_rotated + translation
    assert np.allclose(mapped, anchor_metric, atol=1e-9), (mapped, anchor_metric)
    assert np.allclose(
        payload["m_per_unit"] * (rotation @ np.asarray(frame["anchor_model"])) + translation,
        anchor_metric,
        atol=1e-9,
    )

    points = metric.read_ply_xyz(str(work / "metric" / "points.ply"))
    assert points[:, 2].min() == pytest.approx(0.0, abs=0.05)
    assert points[:, 2].max() == pytest.approx(BUILDING["z"], abs=0.15)
    building = metric.read_ply_xyz(str(work / "metric" / "building.ply"))
    assert building.shape[0] < points.shape[0]
    assert building.shape[0] > 20


def test_metric_refuses_to_invent_scale(scene: Scene, work: Path, capsys):
    code = metric.main(["--work", str(work)])
    assert code == 3
    captured = capsys.readouterr()
    assert "Ölçek uydurulmadı" in captured.err
    assert not (work / "scale.json").exists()


def test_evaluate_reports_error_against_independent_check(scene: Scene, work: Path):
    known = _known_spec(scene, "cephe", 0, 1, BUILDING["x"])
    assert metric.main(["--work", str(work), "--known", known]) == 0

    # Bağımsız kontrol: dikey kenar (0 -> 3 m), ölçek için kullanılmadı.
    check = _known_spec(scene, "dusey", 0, 4, BUILDING["z"])
    assert evaluate.main(["--work", str(work), "--check", check, "--quiet"]) == 0

    report = json.loads((work / "report.json").read_text(encoding="utf-8"))
    assert report["summary"]["n_checks"] == 1
    assert report["summary"]["n_measured"] == 1
    assert abs(report["checks"][0]["error_pct"]) < 3.0, report["checks"][0]
    assert report["model"]["mean_reproj_px"] == pytest.approx(0.42)
    assert report["model"]["registered_ratio"] == pytest.approx(1.0)
    assert (work / "REPORT.md").exists()

    text = (work / "REPORT.md").read_text(encoding="utf-8")
    assert "isabet raporu" in text
    assert "Ölçeği veren ölçü kontrol olarak kullanılamaz" in text


def test_evaluate_rejects_scale_measurement_as_check(scene: Scene, work: Path, capsys):
    known = _known_spec(scene, "cephe", 0, 1, BUILDING["x"])
    assert metric.main(["--work", str(work), "--known", known]) == 0
    code = evaluate.main(["--work", str(work), "--check", known])
    assert code == 4
    captured = capsys.readouterr()
    assert "REDDEDİLDİ" in captured.err
    assert not (work / "report.json").exists()


def test_evaluate_rejects_same_name_check(scene: Scene, work: Path):
    point_a = int(scene.point_ids[0])
    point_b = int(scene.point_ids[1])
    scale_spec = f"kisa:{point_a},{point_b}={BUILDING['x']}"
    assert metric.main(["--work", str(work), "--known-3d", scale_spec]) == 0
    other_a = int(scene.point_ids[2])
    other_b = int(scene.point_ids[3])
    assert evaluate.main(["--work", str(work), "--check-3d", f"kisa:{other_b},{other_a}=5.0"]) == 4


def test_evaluate_without_checks_says_not_measured(scene: Scene, work: Path):
    quiet = _known_spec(scene, "cephe", 0, 1, BUILDING["x"])
    assert metric.main(["--work", str(work), "--known", quiet]) == 0
    assert evaluate.main(["--work", str(work), "--quiet"]) == 0
    report = json.loads((work / "report.json").read_text(encoding="utf-8"))
    assert report["checks"] == []
    assert report["summary"]["mean_abs_error_cm"] is None
    text = (work / "REPORT.md").read_text(encoding="utf-8")
    assert "isabet ölçülmedi" in text


def test_evaluate_uses_sparse_path_from_scale_json(scene: Scene, work: Path):
    """metric --sparse ile başka klasör verdiyse evaluate de onu kullanmalı."""

    import shutil

    scaled = work / "model_alt"
    shutil.copytree(work / "sparse" / "0", scaled)
    quiet = _known_spec(scene, "cephe", 0, 1, BUILDING["x"])
    assert metric.main(["--work", str(work), "--known", quiet, "--sparse", "model_alt"]) == 0
    payload = json.loads((work / "scale.json").read_text(encoding="utf-8"))
    assert payload["params"]["sparse"] == "model_alt"
    assert evaluate.main(["--work", str(work), "--quiet"]) == 0
    report = json.loads((work / "report.json").read_text(encoding="utf-8"))
    assert report["model"]["n_registered_images"] == len(scene.views)


def test_evaluate_requires_scale_json(tmp_path: Path, capsys):
    code = evaluate.main(["--work", str(tmp_path)])
    assert code == 3
    assert "scale.json" in capsys.readouterr().err


def test_osm_failure_does_not_abort_other_sources(scene: Scene, work: Path):
    """OSM önbelleği bozuksa --known ile üretilen ölçek yine de yazılmalı."""

    known = _known_spec(scene, "cephe", 0, 1, BUILDING["x"])
    code = metric.main(
        ["--work", str(work), "--known", known, "--osm-cache", str(work / "yok.json")]
    )
    assert code == 0
    payload = json.loads((work / "scale.json").read_text(encoding="utf-8"))
    assert payload["m_per_unit"] == pytest.approx(SCALE_TRUE, rel=0.03)
    assert any("osm-cache" in warning or "yok.json" in warning for warning in payload["warnings"])


def test_metric_help_runs():
    with pytest.raises(SystemExit) as info:
        metric.main(["--help"])
    assert info.value.code == 0
