"""A3 · Yoğun 3B: COLMAP MVS (CUDA) ve open3d Poisson mesh.

Sözleşme: ``recon/PLAN.md`` §4 (klasör düzeni) ve §5 A3 paketi.

Girdi:
    sparse/0/{cameras,images,points3D}.bin   recon.sfm çıktısı
    frames/                                  kareler (MVS için)
Çıktı:
    dense/fused.ply     (yalnız CUDA'lı pycolmap varsa) yoğun nokta bulutu, model birimi
    dense/mesh.ply      Poisson mesh (yoğun bulut varsa ondan, yoksa seyrek buluttan)
    dense/dense_report.json   ne yapıldığı, ne atlandığı, sayılar

CUDA yoksa PatchMatch aşaması **atlanır** ve bu açıkça raporlanır; sahte yoğun bulut
üretilmez. Yerel makinede ``pycolmap.has_cuda`` False olduğu için yoğun yol yalnız
Colab T4 defterinde (``colab/videofem_recon.ipynb``) çalışır.

CLI:
    python -m recon.dense --work <work>
    python -m recon.dense --work <work> --poisson-depth 10 --require-dense
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

DEFAULT_POISSON_DEPTH = 9
DEFAULT_DENSITY_QUANTILE = 0.05
DEFAULT_OUTLIER_NEIGHBORS = 16
DEFAULT_OUTLIER_STD = 2.0
DEFAULT_EDGE_FACTOR = 4.0


# --------------------------------------------------------------------------- #
# Saf yardımcılar
# --------------------------------------------------------------------------- #


def has_cuda() -> bool:
    """pycolmap CUDA ile mi derlenmiş (PatchMatch için gerekli)."""
    try:
        import pycolmap

        flag = pycolmap.has_cuda
        return bool(flag() if callable(flag) else flag)
    except Exception:
        return False


def triangle_edge_lengths(vertices: Any, triangles: Any) -> Any:
    """Üçgenlerin en uzun kenar uzunlukları (numpy dizi)."""
    import numpy as np

    v = np.asarray(vertices, dtype=float)
    t = np.asarray(triangles, dtype=int)
    if t.size == 0:
        return np.zeros((0,), dtype=float)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    edges = np.stack(
        [
            np.linalg.norm(a - b, axis=1),
            np.linalg.norm(b - c, axis=1),
            np.linalg.norm(c - a, axis=1),
        ],
        axis=1,
    )
    return edges.max(axis=1)


def long_triangle_mask(vertices: Any, triangles: Any, factor: float = DEFAULT_EDGE_FACTOR) -> Any:
    """Medyan kenarın ``factor`` katından uzun üçgenleri işaretler (True = kırp)."""
    import numpy as np

    lengths = triangle_edge_lengths(vertices, triangles)
    if lengths.size == 0:
        return np.zeros((0,), dtype=bool)
    med = float(np.median(lengths))
    if med <= 0.0:
        return np.zeros((lengths.shape[0],), dtype=bool)
    return lengths > factor * med


def filter_long_triangles(mesh: Any, factor: float = DEFAULT_EDGE_FACTOR) -> Any:
    """Poisson'un büyük/uzun yapay üçgenlerini kırpar (yerinde değiştirir)."""
    import numpy as np
    import open3d as o3d

    if len(mesh.triangles) == 0:
        return mesh
    mask = long_triangle_mask(np.asarray(mesh.vertices), np.asarray(mesh.triangles), factor)
    if mask.any():
        mesh.remove_triangles_by_mask(mask)
        mesh.remove_unreferenced_vertices()
    return mesh


def mesh_stats(mesh: Any) -> dict[str, int]:
    """Mesh boyutu: köşe ve üçgen sayısı."""
    return {"vertices": int(len(mesh.vertices)), "triangles": int(len(mesh.triangles))}


def auto_voxel_size(points: Any, target: int = 400) -> float:
    """Bulutun sınır kutusuna göre kaba voxel boyu (en az 1e-4)."""
    import numpy as np

    pts = np.asarray(points, dtype=float)
    if pts.size == 0:
        return 0.01
    extent = pts.max(axis=0) - pts.min(axis=0)
    diag = float(np.linalg.norm(extent))
    if diag <= 0.0:
        return 0.01
    return max(diag / max(target, 1), 1e-4)


# --------------------------------------------------------------------------- #
# open3d işlemleri
# --------------------------------------------------------------------------- #


def prepare_cloud(
    pcd: Any,
    voxel_size: float | None = None,
    outlier_neighbors: int = DEFAULT_OUTLIER_NEIGHBORS,
    outlier_std: float = DEFAULT_OUTLIER_STD,
) -> Any:
    """Nokta bulutunu seyreltir, normallerini kestirir, aykırıları atar."""
    import numpy as np
    import open3d as o3d

    pts = np.asarray(pcd.points)
    if pts.shape[0] == 0:
        raise ValueError("Nokta bulutu boş; Poisson mesh için nokta gerekli")
    vox = float(voxel_size) if voxel_size else auto_voxel_size(pts)
    down = pcd.voxel_down_sample(vox)
    if len(down.points) < outlier_neighbors + 3:
        down = pcd
    if outlier_neighbors > 0 and len(down.points) > outlier_neighbors + 3:
        down, _ = down.remove_statistical_outlier(
            nb_neighbors=int(outlier_neighbors), std_ratio=float(outlier_std)
        )
    if len(down.points) == 0:
        raise ValueError("Seyreltme/aykırı eleme sonrası nokta kalmadı")
    down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=vox * 4.0, max_nn=30)
    )
    down.orient_normals_consistent_tangent_plane(min(30, max(3, len(down.points) - 1)))
    return down


def poisson_mesh(
    pcd: Any,
    depth: int = DEFAULT_POISSON_DEPTH,
    density_quantile: float = DEFAULT_DENSITY_QUANTILE,
) -> Any:
    """open3d Poisson yüzeyi; düşük yoğunluklu (uydurma) bölgeleri kırpar."""
    import numpy as np
    import open3d as o3d

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=int(depth)
    )
    if density_quantile > 0.0 and len(densities) > 0:
        dens = np.asarray(densities)
        cut = float(np.quantile(dens, float(density_quantile)))
        mesh.remove_vertices_by_mask(dens < cut)
    return mesh


def cloud_from_sparse(rec: Any) -> Any:
    """Seyrek modelin 3B noktalarından open3d bulutu (renkli)."""
    import numpy as np
    import open3d as o3d

    xyz, rgb = [], []
    for point in rec.points3D.values():
        xyz.append([point.xyz[0], point.xyz[1], point.xyz[2]])
        rgb.append([point.color[0] / 255.0, point.color[1] / 255.0, point.color[2] / 255.0])
    pcd = o3d.geometry.PointCloud()
    if xyz:
        pcd.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=float))
        pcd.colors = o3d.utility.Vector3dVector(np.asarray(rgb, dtype=float))
    return pcd


def load_sparse(work: str | Path) -> Any:
    """``sparse/0`` modelini okur; yoksa anlaşılır hata verir."""
    import pycolmap

    sparse = Path(work) / "sparse" / "0"
    if not sparse.is_dir():
        raise FileNotFoundError(
            f"Seyrek model yok: {sparse} (önce: python -m recon.sfm --work {work})"
        )
    return pycolmap.Reconstruction(str(sparse))


# --------------------------------------------------------------------------- #
# Yoğun (MVS) aşaması — yalnız CUDA
# --------------------------------------------------------------------------- #


def run_mvs(
    work: str | Path,
    frames_subdir: str = "frames",
    max_image_size: int = -1,
    geom_consistency: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """undistort_images → patch_match_stereo → stereo_fusion (CUDA gerekir)."""
    import pycolmap

    work = Path(work)
    dense_dir = work / "dense"
    dense_dir.mkdir(parents=True, exist_ok=True)
    rec = load_sparse(work)
    names = [rec.image(i).name for i in rec.reg_image_ids()]
    if len(names) < 2:
        raise ValueError(f"MVS için en az 2 kayıtlı kare gerekli, bulunan: {len(names)}")
    if verbose:
        print(f"[dense] {len(names)} kare ile MVS başlıyor (CUDA)", flush=True)

    t0 = time.time()
    undist = pycolmap.UndistortCameraOptions()
    if max_image_size > 0:
        undist.max_image_size = int(max_image_size)
    pycolmap.undistort_images(
        output_path=str(dense_dir),
        input_path=str(work / "sparse" / "0"),
        image_path=str(work / frames_subdir),
        image_names=names,
        output_type="COLMAP",
        undistort_options=undist,
    )
    t_undistort = time.time() - t0

    t0 = time.time()
    pm = pycolmap.PatchMatchOptions()
    pm.geom_consistency = bool(geom_consistency)
    pycolmap.patch_match_stereo(
        workspace_path=str(dense_dir), workspace_format="COLMAP", options=pm
    )
    t_patchmatch = time.time() - t0

    t0 = time.time()
    fused_path = dense_dir / "fused.ply"
    if fused_path.exists():
        fused_path.unlink()
    pycolmap.stereo_fusion(
        output_path=str(fused_path),
        workspace_path=str(dense_dir),
        workspace_format="COLMAP",
        input_type="geometric" if geom_consistency else "photometric",
        output_type="ply",
    )
    t_fusion = time.time() - t0
    if verbose:
        print(f"[dense] fused.ply yazıldı ({fused_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return {
        "fused_ply": str(fused_path),
        "undistort_s": round(t_undistort, 2),
        "patch_match_s": round(t_patchmatch, 2),
        "fusion_s": round(t_fusion, 2),
    }


# --------------------------------------------------------------------------- #
# Ana akış
# --------------------------------------------------------------------------- #


def run_dense(
    work: str | Path,
    poisson_depth: int = DEFAULT_POISSON_DEPTH,
    density_quantile: float = DEFAULT_DENSITY_QUANTILE,
    voxel_size: float | None = None,
    edge_factor: float = DEFAULT_EDGE_FACTOR,
    max_image_size: int = -1,
    run_mvs_if_cuda: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Yoğun bulut (mümkünse) + Poisson mesh; ``dense/dense_report.json`` yazar."""
    import open3d as o3d

    work = Path(work)
    dense_dir = work / "dense"
    dense_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    cuda = has_cuda()
    report: dict[str, Any] = {
        "ok": False,
        "has_cuda": cuda,
        "dense": False,
        "reason": "",
        "point_source": None,
        "points_in": 0,
        "points_out": 0,
        "vertices": 0,
        "triangles": 0,
        "poisson_depth": int(poisson_depth),
        "density_quantile": float(density_quantile),
        "edge_factor": float(edge_factor),
        "files": {},
        "stages_s": {},
        "elapsed_s": 0.0,
    }

    rec = load_sparse(work)
    if rec.num_reg_images() == 0:
        report["reason"] = "Seyrek modelde kayıtlı kare yok"
        report["elapsed_s"] = round(time.time() - started, 2)
        _write_report(dense_dir, report)
        return report

    fused = dense_dir / "fused.ply"
    if run_mvs_if_cuda and cuda:
        try:
            mvs = run_mvs(work, max_image_size=max_image_size, verbose=verbose)
            report["dense"] = True
            report["stages_s"].update(
                {
                    "undistort_s": mvs["undistort_s"],
                    "patch_match_s": mvs["patch_match_s"],
                    "fusion_s": mvs["fusion_s"],
                }
            )
        except Exception as exc:  # MVS düşerse seyrek bulutla devam, ama sakla
            report["reason"] = f"MVS başarısız ({type(exc).__name__}: {exc}); seyrek bulut kullanıldı"
    elif run_mvs_if_cuda and not cuda:
        report["reason"] = (
            "CUDA yok (pycolmap.has_cuda=False): PatchMatch/yoğun bulut atlandı"
        )
    else:
        report["reason"] = "yoğun MVS istenmedi (--run-mvs yok): mesh seyrek buluttan üretildi"

    t0 = time.time()
    if fused.is_file():
        pcd = o3d.io.read_point_cloud(str(fused))
        report["point_source"] = str(fused)
    else:
        pcd = cloud_from_sparse(rec)
        report["point_source"] = "sparse/0"
    report["points_in"] = int(len(pcd.points))
    if verbose:
        print(
            f"[dense] bulut kaynağı: {report['point_source']} · "
            f"{report['points_in']} nokta",
            flush=True,
        )
    if report["points_in"] < 4:
        report["reason"] = (report["reason"] + " " if report["reason"] else "") + (
            f"Mesh için yeterli nokta yok ({report['points_in']})"
        )
        report["elapsed_s"] = round(time.time() - started, 2)
        _write_report(dense_dir, report)
        return report

    prepared = prepare_cloud(pcd, voxel_size=voxel_size)
    report["points_out"] = int(len(prepared.points))
    report["stages_s"]["prepare_s"] = round(time.time() - t0, 2)

    t0 = time.time()
    mesh = poisson_mesh(prepared, depth=poisson_depth, density_quantile=density_quantile)
    before = mesh_stats(mesh)
    filter_long_triangles(mesh, factor=edge_factor)
    after = mesh_stats(mesh)
    report["stages_s"]["mesh_s"] = round(time.time() - t0, 2)
    report["poisson_vertices_before"] = before["vertices"]
    report["poisson_triangles_before"] = before["triangles"]
    report["vertices"] = after["vertices"]
    report["triangles"] = after["triangles"]

    if after["triangles"] == 0:
        report["reason"] = (report["reason"] + " " if report["reason"] else "") + (
            "Poisson mesh üçgen üretmedi (bulut çok seyrek/dağınık)"
        )
    else:
        mesh_path = dense_dir / "mesh.ply"
        if mesh_path.exists():
            mesh_path.unlink()
        o3d.io.write_triangle_mesh(str(mesh_path), mesh)
        report["files"]["mesh_ply"] = str(mesh_path)
        report["ok"] = True
        if fused.is_file():
            report["files"]["fused_ply"] = str(fused)

    report["max_edge_after_cut"] = (
        float(triangle_edge_lengths(mesh.vertices, mesh.triangles).max())
        if report["triangles"]
        else None
    )
    report["elapsed_s"] = round(time.time() - started, 2)
    _write_report(dense_dir, report)
    if verbose:
        print(
            f"[dense] mesh: {report['vertices']} köşe, {report['triangles']} üçgen "
            f"({report['elapsed_s']} s) · kaynak: {report['point_source']}",
            flush=True,
        )
    return report


def _write_report(dense_dir: Path, report: dict[str, Any]) -> Path:
    path = Path(dense_dir) / "dense_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m recon.dense",
        description="Yoğun nokta bulutu (CUDA varsa) ve Poisson mesh (A3).",
    )
    p.add_argument("--work", required=True, help="Çalışma klasörü (PLAN §4)")
    p.add_argument("--poisson-depth", type=int, default=DEFAULT_POISSON_DEPTH)
    p.add_argument("--density-quantile", type=float, default=DEFAULT_DENSITY_QUANTILE)
    p.add_argument("--voxel", type=float, default=None, help="Seyreltme voxel boyu (model birimi)")
    p.add_argument("--edge-factor", type=float, default=DEFAULT_EDGE_FACTOR, help="Uzun üçgen kırpma katsayısı")
    p.add_argument("--max-image-size", type=int, default=-1, help="MVS görüntü boyu sınırı")
    p.add_argument(
        "--run-mvs",
        action="store_true",
        help="CUDA varsa PatchMatch aşamasını da çalıştır (yoğun bulut)",
    )
    p.add_argument("--require-dense", action="store_true", help="Yoğun bulut yoksa hata koduyla çık")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_dense(
            args.work,
            poisson_depth=args.poisson_depth,
            density_quantile=args.density_quantile,
            voxel_size=args.voxel,
            edge_factor=args.edge_factor,
            max_image_size=args.max_image_size,
            run_mvs_if_cuda=args.run_mvs,
            verbose=not args.quiet,
        )
    except FileNotFoundError as exc:
        print(f"[dense] HATA: {exc}", file=sys.stderr)
        return 5
    if args.require_dense and not report.get("dense"):
        print(
            "[dense] HATA: yoğun bulut istenmiş ama üretilemedi "
            f"({report.get('reason') or 'bilinmeyen neden'})",
            file=sys.stderr,
        )
        return 2
    return 0 if report.get("ok") else 4


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
