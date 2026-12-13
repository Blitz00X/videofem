"""A3 · Pozlar (recon/sfm.py) + yoğun 3B (recon/dense.py) testleri.

Hızlı testler ağ, model indirme ve GPU gerektirmez. Ağır olanlar (pycolmap ile
gerçek özellik çıkarma / eşleme) ``@pytest.mark.slow`` ile işaretlidir:

    pytest tests/test_recon_a3.py -q              # hepsi (yerelde ~20 s)
    pytest tests/test_recon_a3.py -q -m "not slow"  # yalnız saf fonksiyonlar
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recon import dense as dense_mod
from recon import sfm as sfm_mod


# --------------------------------------------------------------------------- #
# Yardımcılar
# --------------------------------------------------------------------------- #


class FakeReconstruction:
    """``pycolmap.Reconstruction`` arayüzünün test için küçük taklidi."""

    def __init__(self, reg: int, points: int, obs: int | None, reproj: float | None):
        self._reg = reg
        self._points = points
        self._obs = obs
        self._reproj = reproj

    def num_reg_images(self) -> int:
        return self._reg

    def num_points3D(self) -> int:
        return self._points

    def compute_num_observations(self) -> int:
        if self._obs is None:
            raise AttributeError("yok")
        return self._obs

    def compute_mean_reprojection_error(self) -> float:
        if self._reproj is None:
            raise RuntimeError("hesaplanamaz")
        return self._reproj

    def compute_mean_track_length(self) -> float:
        return 3.0


def _touch_frames(frames_dir: Path, names: list[str]) -> None:
    frames_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        (frames_dir / name).write_bytes(b"x")


# --------------------------------------------------------------------------- #
# Kare listesi / maske kapsamı
# --------------------------------------------------------------------------- #


def test_list_frame_names_sorted(tmp_path: Path) -> None:
    _touch_frames(tmp_path / "frames", ["000003.jpg", "000001.jpg", "000002.jpeg"])
    assert sfm_mod.list_frame_names(tmp_path) == ["000001.jpg", "000002.jpeg", "000003.jpg"]


def test_list_frame_names_respects_frames_json_kept(tmp_path: Path) -> None:
    _touch_frames(tmp_path / "frames", ["000001.jpg", "000002.jpg", "000003.jpg"])
    (tmp_path / "frames.json").write_text(
        json.dumps(
            [
                {"name": "000001.jpg", "kept": True},
                {"name": "000002.jpg", "kept": False, "reason": "bulanık"},
                {"name": "000003.jpg", "kept": True},
                # diskte olmayan kayıt listeye girmemeli
                {"name": "000009.jpg", "kept": True},
            ]
        ),
        encoding="utf-8",
    )
    assert sfm_mod.list_frame_names(tmp_path) == ["000001.jpg", "000003.jpg"]


def test_list_frame_names_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        sfm_mod.list_frame_names(tmp_path)


def test_find_masks_dir_and_count(tmp_path: Path) -> None:
    assert sfm_mod.find_masks_dir(tmp_path) is None
    masks = tmp_path / "masks"
    masks.mkdir()
    assert sfm_mod.find_masks_dir(tmp_path) is None  # boş klasör maske sayılmaz
    (masks / "000001.jpg.png").write_bytes(b"x")
    assert sfm_mod.find_masks_dir(tmp_path) == masks
    hits, missing = sfm_mod.count_masks(masks, ["000001.jpg", "000002.jpg"])
    assert (hits, missing) == (1, ["000002.jpg"])


# --------------------------------------------------------------------------- #
# Eşleştirme planı
# --------------------------------------------------------------------------- #


def test_plan_matching_exhaustive_for_small_sets() -> None:
    plan = sfm_mod.plan_matching(150)
    assert plan.mode == "exhaustive"
    assert plan.loop_pairs == ()
    assert "tam eşleştirme" in plan.reason

    plan = sfm_mod.plan_matching(1)
    assert plan.mode == "exhaustive"


def test_plan_matching_sequential_for_large_sets() -> None:
    plan = sfm_mod.plan_matching(400, exhaustive_max=150, overlap=10, loop_stride=15)
    assert plan.mode == "sequential"
    assert plan.overlap == 10
    assert plan.loop_pairs, "seçilmiş exhaustive çiftleri boş olmamalı"
    assert all(j - i > plan.overlap for i, j in plan.loop_pairs)
    # her çift farklı kareler olmalı
    assert all(i != j for i, j in plan.loop_pairs)


def test_plan_matching_pair_budget_bumps_stride() -> None:
    tight = sfm_mod.plan_matching(2000, exhaustive_max=150, loop_stride=5, max_loop_pairs=50)
    loose = sfm_mod.plan_matching(2000, exhaustive_max=150, loop_stride=5, max_loop_pairs=10_000)
    assert tight.loop_stride > loose.loop_stride
    assert len(tight.loop_pairs) <= 50


def test_plan_matching_rejects_empty() -> None:
    with pytest.raises(ValueError):
        sfm_mod.plan_matching(0)


def test_pairs_to_names_and_write_match_list(tmp_path: Path) -> None:
    names = ["000001.jpg", "000002.jpg", "000003.jpg"]
    pairs = sfm_mod.pairs_to_names([(0, 2)], names)
    assert pairs == [("000001.jpg", "000003.jpg")]
    path = sfm_mod.write_match_list(tmp_path / "sfm" / "match_list.txt", pairs)
    assert path.read_text(encoding="utf-8") == "000001.jpg 000003.jpg\n"


# --------------------------------------------------------------------------- #
# Model seçimi ve rapor alanları
# --------------------------------------------------------------------------- #


def test_choose_best_model() -> None:
    assert sfm_mod.choose_best_model({}) is None
    stats = {
        0: {"num_images": 3, "num_points3D": 100},
        1: {"num_images": 20, "num_points3D": 900},
        2: {"num_images": 20, "num_points3D": 1200},
    }
    assert sfm_mod.choose_best_model(stats) == 2  # eşit kare sayısında çok nokta
    assert sfm_mod.choose_best_model({5: {"num_images": 4}, 3: {"num_images": 4}}) == 3


def test_summarize_reconstruction_schema() -> None:
    summary = sfm_mod.summarize_reconstruction(FakeReconstruction(20, 1259, 4837, 0.729), 45)
    assert summary == {
        "registered": 20,
        "total": 45,
        "points": 1259,
        "mean_reproj_px": 0.729,
        "mean_track_length": 3.0,
        "observations": 4837,
    }


def test_summarize_reconstruction_without_points() -> None:
    summary = sfm_mod.summarize_reconstruction(FakeReconstruction(3, 0, None, None), 10)
    assert summary["points"] == 0
    assert summary["mean_reproj_px"] is None
    assert summary["mean_track_length"] is None
    assert summary["observations"] is None


def test_registered_ratio() -> None:
    assert sfm_mod.registered_ratio(0, 0) == 0.0
    assert sfm_mod.registered_ratio(20, 45) == pytest.approx(0.4444, abs=1e-4)


# --------------------------------------------------------------------------- #
# Yoğun 3B yardımcıları
# --------------------------------------------------------------------------- #


def _four_small_one_huge_mesh():
    """Poisson çıktısının tipik hâli: çoğu küçük üçgen + birkaç dev yapay üçgen."""
    import open3d as o3d

    verts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [4.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
        [4.0, 1.0, 0.0],
        [6.0, 0.0, 0.0],
        [7.0, 0.0, 0.0],
        [6.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [50.0, 0.0, 0.0],
        [0.0, 50.0, 0.0],
    ]
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.array(verts))
    mesh.triangles = o3d.utility.Vector3iVector(
        np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]])
    )
    return mesh


def test_triangle_edge_lengths_and_mask() -> None:
    mesh = _four_small_one_huge_mesh()
    lengths = dense_mod.triangle_edge_lengths(mesh.vertices, mesh.triangles)
    assert lengths.shape == (5,)
    assert lengths[0] == pytest.approx(np.sqrt(2.0))
    assert lengths[4] == pytest.approx(50.0 * np.sqrt(2.0))
    mask = dense_mod.long_triangle_mask(mesh.vertices, mesh.triangles, factor=4.0)
    assert mask.tolist() == [False, False, False, False, True]


def test_filter_long_triangles_removes_only_big() -> None:
    mesh = _four_small_one_huge_mesh()
    dense_mod.filter_long_triangles(mesh, factor=4.0)
    assert len(mesh.triangles) == 4
    dense_mod.filter_long_triangles(mesh, factor=4.0)  # ikinci kez de bozmamalı
    assert len(mesh.triangles) == 4
    assert dense_mod.mesh_stats(mesh) == {"vertices": 12, "triangles": 4}


def test_long_triangle_mask_empty_mesh() -> None:
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh()
    assert dense_mod.long_triangle_mask(mesh.vertices, mesh.triangles).shape == (0,)
    assert dense_mod.filter_long_triangles(mesh).is_empty()


def test_auto_voxel_size() -> None:
    pts = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0]])
    assert dense_mod.auto_voxel_size(pts, target=100) == pytest.approx(1.41421356, rel=1e-5)
    assert dense_mod.auto_voxel_size(np.zeros((0, 3))) == 0.01


def test_poisson_mesh_from_sphere() -> None:
    o3d = pytest.importorskip("open3d")
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(1500, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts * 5.0)
    prepared = dense_mod.prepare_cloud(pcd, voxel_size=0.3, outlier_neighbors=0)
    mesh = dense_mod.poisson_mesh(prepared, depth=5, density_quantile=0.02)
    assert len(mesh.triangles) > 0
    dense_mod.filter_long_triangles(mesh, factor=4.0)
    stats = dense_mod.mesh_stats(mesh)
    assert stats["triangles"] > 0 and stats["vertices"] > 0


def test_run_dense_without_sparse_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        dense_mod.run_dense(tmp_path, verbose=False)


def test_has_cuda_returns_bool() -> None:
    assert isinstance(dense_mod.has_cuda(), bool)


# --------------------------------------------------------------------------- #
# Ağır testler: gerçek pycolmap çağrıları
# --------------------------------------------------------------------------- #


@pytest.mark.slow
def test_mask_wiring_reduces_keypoints(tmp_path: Path) -> None:
    """Maske ``<masks>/<ad>.png`` kuralıyla okunuyor mu: yarım maske anahtar noktayı azaltmalı."""
    cv2 = pytest.importorskip("cv2")
    pycolmap = pytest.importorskip("pycolmap")

    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), (3, 3), 0)
    frames = tmp_path / "frames"
    masks = tmp_path / "masks"
    frames.mkdir()
    masks.mkdir()
    cv2.imwrite(str(frames / "000001.jpg"), img)
    cv2.imwrite(str(frames / "000002.jpg"), img)
    cv2.imwrite(str(masks / "000001.jpg.png"), np.full((480, 640), 255, np.uint8))
    half = np.zeros((480, 640), np.uint8)
    half[:, :320] = 255
    cv2.imwrite(str(masks / "000002.jpg.png"), half)

    db = tmp_path / "db.db"
    sfm_mod.create_database(db)
    sfm_mod.import_images(db, frames, ["000001.jpg", "000002.jpg"])
    sfm_mod.extract_features(
        db, frames, ["000001.jpg", "000002.jpg"], masks_dir=masks, max_image_size=640
    )
    with pycolmap.Database.open(str(db)) as database:
        counts = {
            image.name: database.num_keypoints_for_image(image.image_id)
            for image in database.read_all_images()
        }
    assert counts["000001.jpg"] > 0
    assert counts["000002.jpg"] > 0
    # yarım maske: anahtar nokta belirgin biçimde azalmalı (en az %25)
    assert counts["000002.jpg"] < 0.75 * counts["000001.jpg"]


@pytest.mark.slow
def test_run_sfm_end_to_end_synthetic(tmp_path: Path) -> None:
    """Sentetik görüntülerle tam akış: rapor şeması, sparse/0 ve JSON dosyası."""
    pycolmap = pytest.importorskip("pycolmap")

    work = tmp_path / "work"
    frames = work / "frames"
    frames.mkdir(parents=True)

    opts = pycolmap.SyntheticDatasetOptions()
    opts.num_rigs = 1
    opts.num_frames_per_rig = 8
    opts.num_points3D = 150
    opts.camera_width = 640
    opts.camera_height = 480
    opts.camera_params = [640.0, 320.0, 240.0, 0.02]
    pycolmap.set_random_seed(0)
    ground_truth = pycolmap.synthesize_dataset(opts, pycolmap.Database.open(str(tmp_path / "gt.db")))
    pycolmap.synthesize_images(pycolmap.SyntheticImageOptions(), ground_truth, str(frames))
    assert len(list(frames.glob("*.png"))) == 8

    report = sfm_mod.run_sfm(
        work, use_masks=False, exhaustive_max=150, min_model_size=2, verbose=False
    )

    for key in ("registered", "total", "points", "mean_reproj_px", "models", "elapsed_s"):
        assert key in report, f"rapor alanı eksik: {key}"
    assert report["total"] == 8
    assert set(report["models"])  # model kimlikleri metin anahtarı olmalı
    written = json.loads((work / "sfm_report.json").read_text(encoding="utf-8"))
    assert written["total"] == 8
    assert isinstance(report["registered"], int)
    if report["ok"]:
        assert (work / "sparse" / "0" / "images.bin").is_file()
        assert report["registered"] >= 2
        assert report["registered"] <= 8
    else:
        assert report["error"]


@pytest.mark.slow
def test_run_dense_from_sparse_without_cuda(tmp_path: Path) -> None:
    """CUDA yokken yoğun yol atlanır, seyrek buluttan Poisson mesh üretilir."""
    pycolmap = pytest.importorskip("pycolmap")
    pytest.importorskip("open3d")

    work = tmp_path / "work"
    (work / "sparse").mkdir(parents=True)
    opts = pycolmap.SyntheticDatasetOptions()
    opts.num_rigs = 1
    opts.num_frames_per_rig = 4
    opts.num_points3D = 200
    opts.camera_width = 640
    opts.camera_height = 480
    opts.camera_params = [640.0, 320.0, 240.0, 0.02]
    pycolmap.set_random_seed(0)
    rec = pycolmap.synthesize_dataset(opts, pycolmap.Database.open(str(tmp_path / "gt.db")))
    sfm_mod.write_model(rec, work / "sparse" / "0")

    report = dense_mod.run_dense(work, poisson_depth=5, run_mvs_if_cuda=True, verbose=False)
    assert report["has_cuda"] is False
    assert report["dense"] is False
    assert "CUDA" in report["reason"]
    assert report["point_source"] == "sparse/0"
    assert report["points_in"] == rec.num_points3D()
    assert json.loads((work / "dense" / "dense_report.json").read_text(encoding="utf-8"))["ok"] == report["ok"]
