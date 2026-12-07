"""Balçova saha verisi (konteyner, trafo, wc) üzerinde metrik ölçek değerlendirmesi.

Saf Python + NumPy ile üç ölçekleme yöntemini (A: OSM Footprint,
B: WebXR VIO + RANSAC Umeyama Sim(3), C: Ters-Varyans Ağırlıklı Füzyon)
ölçer, Türkçe Markdown tablosu yazdırır ve sonuçları ``scale/BENCHMARK.md``
dosyasına kaydeder.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scale.api_scale import (  # noqa: E402
    FEM_READY_MAX_UNCERTAINTY_PCT,
    WEBXR_BASE_UNCERTAINTY_PCT,
    _fuse_estimates,
)
from scale.osm_footprint import (  # noqa: E402
    extract_topdown_obb,
    read_ply_xyz,
    scale_from_footprint,
)
from scale.umeyama_webxr import align_webxr_to_sfm  # noqa: E402

BUILDINGS: tuple[str, ...] = ("konteyner", "trafo", "wc")
BUILDING_LABELS: dict[str, str] = {
    "konteyner": "Konteyner",
    "trafo": "Trafo Köşkü",
    "wc": "WC Binası",
}
TRUE_SCALES: dict[str, float] = {
    "konteyner": 0.78,
    "trafo": 1.085,
    "wc": 1.241,
}

N_POSES = 60
LOOP_MARGIN_M = 2.0
LINEAR_DRIFT_RATIO = 0.03
GAUSS_NOISE_M = 0.03
N_OUTLIERS = 3
OUTLIER_JUMP_M = 1.2
OSM_NOISE_RATIO = 0.03
SEED = 42


def _rotation_matrix_so3(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """3x3 proper rotation matrix (det = +1)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return rz @ ry @ rx


def _generate_walking_loop(
    xyz_m: np.ndarray,
    gt_obb: dict[str, Any],
    n_poses: int = N_POSES,
    margin_m: float = LOOP_MARGIN_M,
) -> np.ndarray:
    """Bina çevresinde yürüyüş döngüsü boyunca 3B kamera pozları (metre) üret."""
    corners = np.asarray(gt_obb["corners_2d"], dtype=np.float64)
    cx, cy = corners.mean(axis=0)
    z_ground = float(np.percentile(xyz_m[:, 2], 0.5))
    angle = float(gt_obb["angle_rad"])

    semi_long = 0.5 * float(gt_obb["long_side"]) + margin_m
    semi_short = 0.5 * float(gt_obb["short_side"]) + margin_m

    theta = np.linspace(0.0, 2.0 * np.pi, n_poses, endpoint=False)
    u = semi_long * np.cos(theta) + 0.25 * np.cos(3.0 * theta)
    v = semi_short * np.sin(theta)
    z = z_ground + 1.55 + 0.18 * np.sin(2.0 * theta)

    cos_a, sin_a = math.cos(angle), math.sin(angle)
    x = cx + u * cos_a - v * sin_a
    y = cy + u * sin_a + v * cos_a
    return np.column_stack([x, y, z])


def _rel_err_pct(estimated: float, reference: float) -> float:
    return abs(estimated - reference) / reference * 100.0


def evaluate_building(
    bid: str,
    rng_osm: np.random.Generator,
    rng_xr: np.random.Generator,
) -> dict[str, Any]:
    """Tek bir bina için A, B ve C ölçekleme yöntemlerini değerlendir."""
    ply_path = REPO_ROOT / "site" / "data" / bid / "model.ply"
    xyz_m = read_ply_xyz(ply_path) / 1000.0
    gt_obb = extract_topdown_obb(xyz_m)

    k_true = TRUE_SCALES[bid]
    xyz_sfm = xyz_m / k_true
    sfm_obb = extract_topdown_obb(xyz_sfm)

    # --- Yöntem A: OSM Footprint (±%3 deterministik gürültü, seed=42) ---
    osm_noise = rng_osm.uniform(-OSM_NOISE_RATIO, OSM_NOISE_RATIO, size=2)
    osm_short_m = float(gt_obb["short_side"]) * (1.0 + float(osm_noise[0]))
    osm_long_m = float(gt_obb["long_side"]) * (1.0 + float(osm_noise[1]))
    osm_res = scale_from_footprint(sfm_obb, osm_short_m, osm_long_m)

    s_osm = float(osm_res["scale_m_per_unit"])
    pred_a = osm_res["predicted_m"]
    err_a_pct = _rel_err_pct(s_osm, k_true)
    w_err_a_pct = _rel_err_pct(float(pred_a["short"]), float(gt_obb["short_side"]))
    l_err_a_pct = _rel_err_pct(float(pred_a["long"]), float(gt_obb["long_side"]))
    h_err_a_pct = _rel_err_pct(float(pred_a["height"]), float(gt_obb["height"]))

    # --- Yöntem B: WebXR VIO (%3 doğrusal sürüklenme + 3 cm Gauss + 3 aykırı kare 1.2 m) ---
    clean_poses_m = _generate_walking_loop(xyz_m, gt_obb, n_poses=N_POSES)

    # Ölçeksiz SfM pozları: rastgele sert çerçeve + 1/k ölçekleme
    r_sfm = _rotation_matrix_so3(0.45, -0.12, 0.08)
    t_sfm = np.array([1.25, -0.85, 0.40], dtype=np.float64)
    sfm_pts = (clean_poses_m @ r_sfm.T + t_sfm) / k_true

    # WebXR VIO pozları: başlangıç pozuna göre %3 doğrusal ölçek sürüklenmesi + 3 cm gürültü + 3 aykırı kare
    t_frac = np.linspace(0.0, 1.0, N_POSES)[:, None]
    xr_pts = clean_poses_m[0] + (clean_poses_m - clean_poses_m[0]) * (
        1.0 + LINEAR_DRIFT_RATIO * t_frac
    )
    xr_pts = xr_pts + rng_xr.normal(0.0, GAUSS_NOISE_M, size=xr_pts.shape)

    outlier_indices = rng_xr.choice(N_POSES, size=N_OUTLIERS, replace=False)
    outlier_dirs = rng_xr.normal(0.0, 1.0, size=(N_OUTLIERS, 3))
    outlier_dirs /= np.linalg.norm(outlier_dirs, axis=1, keepdims=True)
    xr_pts[outlier_indices] += OUTLIER_JUMP_M * outlier_dirs

    sfm_poses = [{"t": float(i) * 0.5, "pos": p.tolist()} for i, p in enumerate(sfm_pts)]
    xr_poses = [{"t": float(i) * 0.5, "pos": p.tolist()} for i, p in enumerate(xr_pts)]
    xr_res = align_webxr_to_sfm(sfm_poses, xr_poses, seed=SEED)

    s_xr = float(xr_res["scale_m_per_unit"])
    err_b_pct = _rel_err_pct(s_xr, k_true)
    unc_b_pct = max(WEBXR_BASE_UNCERTAINTY_PCT, float(xr_res["uncertainty_pct"]))

    # --- Yöntem C: Ters-Varyans Ağırlıklı Füzyon (A + B) ---
    unc_a_pct = float(osm_res["uncertainty_pct"])
    fused_scale, fused_unc_pct, weights, chi2_red = _fuse_estimates(
        [
            ("osm_footprint", s_osm, unc_a_pct),
            ("webxr_umeyama", s_xr, unc_b_pct),
        ]
    )
    err_c_pct = _rel_err_pct(fused_scale, k_true)
    w_err_c_pct = _rel_err_pct(fused_scale * float(sfm_obb["short_side"]), float(gt_obb["short_side"]))
    l_err_c_pct = _rel_err_pct(fused_scale * float(sfm_obb["long_side"]), float(gt_obb["long_side"]))
    h_err_c_pct = _rel_err_pct(fused_scale * float(sfm_obb["height"]), float(gt_obb["height"]))

    return {
        "id": bid,
        "label": BUILDING_LABELS[bid],
        "n_points": int(xyz_m.shape[0]),
        "k_true": k_true,
        "gt_obb": gt_obb,
        "method_a": {
            "osm_short_m": osm_short_m,
            "osm_long_m": osm_long_m,
            "scale": s_osm,
            "scale_err_pct": err_a_pct,
            "w_err_pct": w_err_a_pct,
            "l_err_pct": l_err_a_pct,
            "h_err_pct": h_err_a_pct,
            "uncertainty_pct": unc_a_pct,
        },
        "method_b": {
            "scale": s_xr,
            "scale_err_pct": err_b_pct,
            "rmse_m": float(xr_res["rmse_m"]),
            "inlier_ratio": float(xr_res["inlier_ratio"]),
            "uncertainty_pct": unc_b_pct,
        },
        "method_c": {
            "scale": float(fused_scale),
            "scale_err_pct": err_c_pct,
            "w_err_pct": w_err_c_pct,
            "l_err_pct": l_err_c_pct,
            "h_err_pct": h_err_c_pct,
            "uncertainty_pct": float(fused_unc_pct),
            "weight_osm": float(weights["osm_footprint"]),
            "weight_webxr": float(weights["webxr_umeyama"]),
            "chi2_reduced": float(chi2_red),
            "fem_ready": bool(fused_unc_pct <= FEM_READY_MAX_UNCERTAINTY_PCT),
        },
    }


def format_markdown_report(results: list[dict[str, Any]]) -> str:
    """Ölçülen sonuçlardan Türkçe Markdown raporu ve özet tablo üret."""
    lines: list[str] = [
        "# Balçova Saha Verisi Ölçekleme Benchmark Sonuçları",
        "",
        "Bu rapor, `scale/evaluate_balcova.py` tarafından `site/data/{konteyner,trafo,wc}/model.ply` "
        "nokta bulutları (int16 mm → metre) üzerinde ölçülen sonuçları içerir.",
        "",
        "## Deney Kurulumu",
        "",
        "- **Gerçek Ölçekler (`k`, m/birim):** `konteyner = 0.780`, `trafo = 1.085`, `wc = 1.241`",
        "- **Yöntem A (OSM Footprint):** Gerçek OBB kısa/uzun kenarlarına deterministik ±%3 gürültü (`seed=42`) "
        "eklenip ölçeklenmemiş (`1/k`) nokta bulutunun OBB'si üzerinde `scale_from_footprint` çalıştırıldı.",
        f"- **Yöntem B (WebXR VIO):** Bina çevresinde {N_POSES} pozlu yürüyüş döngüsü üretildi; "
        f"%{int(LINEAR_DRIFT_RATIO * 100)} doğrusal sürüklenme, {int(GAUSS_NOISE_M * 100)} cm Gauss gürültüsü "
        f"ve {N_OUTLIERS} aykırı kare ({OUTLIER_JUMP_M:.1f} m sıçrama) eklendi; "
        "SfM pozları `1/k` ile ölçeklenip `align_webxr_to_sfm` çalıştırıldı.",
        "- **Yöntem C (Füzyon WebXR + OSM):** Yöntem A (`uncertainty_pct`) ve Yöntem B "
        f"(`max({WEBXR_BASE_UNCERTAINTY_PCT:.1f}%, uncertainty_pct)`) tahminlerinin Birge-oranı düzeltmeli "
        "ters-varyans ağırlıklı birleşimi.",
        "",
        "## Karşılaştırma Özeti (Türkçe Özet Tablo)",
        "",
        "| Bina | Gerçek Ölçek (k) | A: OSM Ölçek Hatası (%) | A: W/L/H Hatası (%) | "
        "B: WebXR Ölçek Hatası (%) | B: RMSE (m) | B: İç-Kare Oranı | "
        "C: Füzyon Ölçek | C: Füzyon Hatası (%) | FEM Hazır |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]

    for r in results:
        a = r["method_a"]
        b = r["method_b"]
        c = r["method_c"]
        wlh = f"{a['w_err_pct']:.2f} / {a['l_err_pct']:.2f} / {a['h_err_pct']:.2f}"
        fem_str = "Evet" if c["fem_ready"] else "Hayır"
        lines.append(
            f"| {r['label']} (`{r['id']}`) | {r['k_true']:.3f} | "
            f"{a['scale_err_pct']:.2f}% | {wlh} | "
            f"{b['scale_err_pct']:.2f}% | {b['rmse_m']:.4f} | {b['inlier_ratio']:.3f} | "
            f"{c['scale']:.4f} | {c['scale_err_pct']:.2f}% | {fem_str} |"
        )

    lines.extend(
        [
            "",
            "## Bina Bazında Gerçek OBB Boyutları (Metre)",
            "",
            "| Bina | Nokta Sayısı | Kısa Kenar W (m) | Uzun Kenar L (m) | Yükseklik H (m) | En-Boy Oranı |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in results:
        obb = r["gt_obb"]
        lines.append(
            f"| {r['label']} (`{r['id']}`) | {r['n_points']:,} | "
            f"{obb['short_side']:.3f} | {obb['long_side']:.3f} | {obb['height']:.3f} | "
            f"{obb['aspect_ratio']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Yöntem A Detayı (OSM Footprint)",
            "",
            "| Bina | Gürültülü OSM W×L (m) | Tahmin Ölçek | Ölçek Hatası (%) | W Hatası (%) | L Hatası (%) | H Hatası (%) | Belirsizlik (%) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in results:
        a = r["method_a"]
        lines.append(
            f"| {r['label']} (`{r['id']}`) | {a['osm_short_m']:.3f} × {a['osm_long_m']:.3f} | "
            f"{a['scale']:.4f} | {a['scale_err_pct']:.2f}% | "
            f"{a['w_err_pct']:.2f}% | {a['l_err_pct']:.2f}% | {a['h_err_pct']:.2f}% | "
            f"{a['uncertainty_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Yöntem B ve C Detayı (WebXR VIO + Ters-Varyans Füzyon)",
            "",
            "| Bina | B: Tahmin Ölçek | B: Hata (%) | B: RMSE (m) | B: İç-Kare Oranı | "
            "C: Ağırlık (OSM / WebXR) | C: Füzyon Ölçek | C: Hata (%) | C: Belirsizlik (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in results:
        b = r["method_b"]
        c = r["method_c"]
        w_str = f"{c['weight_osm']*100:.1f}% / {c['weight_webxr']*100:.1f}%"
        lines.append(
            f"| {r['label']} (`{r['id']}`) | {b['scale']:.4f} | {b['scale_err_pct']:.2f}% | "
            f"{b['rmse_m']:.4f} | {b['inlier_ratio']:.3f} | {w_str} | "
            f"{c['scale']:.4f} | {c['scale_err_pct']:.2f}% | {c['uncertainty_pct']:.2f}% |"
        )

    mean_a = float(np.mean([r["method_a"]["scale_err_pct"] for r in results]))
    mean_b = float(np.mean([r["method_b"]["scale_err_pct"] for r in results]))
    mean_c = float(np.mean([r["method_c"]["scale_err_pct"] for r in results]))
    mean_rmse = float(np.mean([r["method_b"]["rmse_m"] for r in results]))
    mean_inl = float(np.mean([r["method_b"]["inlier_ratio"] for r in results]))

    lines.extend(
        [
            "",
            "## Ortalama Performans",
            "",
            f"- **Yöntem A (OSM Footprint) ortalama ölçek hatası:** %{mean_a:.2f}",
            f"- **Yöntem B (WebXR VIO) ortalama ölçek hatası:** %{mean_b:.2f} "
            f"(ortalama RMSE: {mean_rmse:.4f} m, ortalama iç-kare oranı: {mean_inl:.3f})",
            f"- **Yöntem C (Füzyon WebXR + OSM) ortalama ölçek hatası:** %{mean_c:.2f}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    rng_osm = np.random.default_rng(SEED)
    rng_xr = np.random.default_rng(SEED)

    results = [evaluate_building(bid, rng_osm, rng_xr) for bid in BUILDINGS]
    report_md = format_markdown_report(results)

    benchmark_path = Path(__file__).resolve().parent / "BENCHMARK.md"
    benchmark_path.write_text(report_md, encoding="utf-8")

    print(report_md)


if __name__ == "__main__":
    main()
