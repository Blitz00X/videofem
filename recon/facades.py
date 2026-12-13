"""Seyrek/yoğun bina noktalarından cephe ölçüleri (uzun kenar, kısa kenar, yükseklik).

Yol:
1. Bina noktaları: ``building_masks/`` oylaması (recon.metric.building_mask_votes).
2. Yukarı yön: kamera "yukarı" vektörleri + zemin RANSAC (recon.metric.estimate_gravity).
3. Üstten görünüm: noktalar yatay düzleme izdüşürülür; cepheler 2B'de çizgidir.
   Ardışık RANSAC ile çizgiler bulunur, baskın yön (mod 90°) seçilir, bina
   bu yöne hizalanır.
4. Her eksende iki ölçü:
   - ``separation``: karşılıklı iki cephe çizgisi arasındaki uzaklık (ikisi de görünüyorsa),
   - ``extent``: o eksene paralel cephe noktalarının uzanımı (P2–P98).
   Karşılıklı cephe varsa ``separation`` tercih edilir (düzlem konumu, uç noktalardan
   daha kararlıdır).
5. ``--ref uzun=4.49`` ölçeği verir; ``--check kisa=2.30`` bağımsız kontroldür.
   Aynı ad hem ref hem check olamaz.

Bu modül ölçek *üretmez*; yalnız model birimindeki ölçüleri verir. Ref verilirse
ölçeği ve kontrol hatasını hesaplar ve ``facades.json`` + ``facades.png`` yazar.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from recon import metric as M


def _ransac_line(p: np.ndarray, thr: float, iters: int, rng: np.random.Generator):
    best = None
    n = len(p)
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        d = p[j] - p[i]
        L = np.linalg.norm(d)
        if L < 1e-9:
            continue
        nrm = np.array([-d[1], d[0]]) / L
        r = np.abs((p - p[i]) @ nrm)
        inl = r < thr
        c = int(inl.sum())
        if best is None or c > best[0]:
            best = (c, inl)
    if best is None:
        return None
    inl = best[1]
    q = p[inl]
    mu = q.mean(0)
    _, _, vt = np.linalg.svd(q - mu)
    direction = vt[0]
    nrm = np.array([-direction[1], direction[0]])
    r = np.abs((p - mu) @ nrm)
    inl = r < thr
    return {"mu": mu, "dir": direction, "inliers": inl}


def find_lines(xy: np.ndarray, *, thr: float, min_pts: int, max_lines: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    rest = np.arange(len(xy))
    lines = []
    for _ in range(max_lines):
        if len(rest) < max(min_pts, 10):
            break
        fit = _ransac_line(xy[rest], thr, 600, rng)
        if fit is None or fit["inliers"].sum() < min_pts:
            break
        idx = rest[fit["inliers"]]
        lines.append({"mu": fit["mu"], "dir": fit["dir"], "idx": idx})
        rest = rest[~fit["inliers"]]
    return lines


def dominant_angle(lines: list[dict]) -> float:
    """Çizgi yönlerinden (nokta sayısıyla ağırlıklı) mod-90° baskın açı."""
    angles = np.array([math.atan2(l["dir"][1], l["dir"][0]) for l in lines])
    w = np.array([len(l["idx"]) for l in lines], float)
    z = (w * np.exp(4j * angles)).sum()
    return float(np.angle(z) / 4.0)


def measure_axes(xy: np.ndarray, lines: list[dict], thr: float) -> dict[str, Any]:
    ang = dominant_angle(lines)
    R = M.rotation_2d(-ang)
    # Yalnız büyük cephe çizgileri ölçüye girer: en kalabalık çizginin %15'inden az
    # noktası olan çizgiler (çit, dağınık parça) karşılıklı-cephe uzaklığını bozuyordu
    # (Balçova trafo, 2026-12-12: kısa kenar 0,72 birim yerine ~3,7 birim).
    n_max = max(len(l["idx"]) for l in lines)
    major = [l for l in lines if len(l["idx"]) >= 0.15 * n_max]
    out: dict[str, Any] = {"angle_deg": math.degrees(ang), "axes": {},
                           "n_major_lines": len(major), "n_lines": len(lines)}
    for axis in (0, 1):
        # eksene paralel cepheler: yönü bu eksene yakın çizgiler
        par = []
        for l in major:
            d = R @ l["dir"]
            if abs(d[axis]) > math.cos(math.radians(15)):
                pts = (R @ xy[l["idx"]].T).T
                par.append({"offset": float(np.median(pts[:, 1 - axis])),
                            "lo": float(np.percentile(pts[:, axis], 2)),
                            "hi": float(np.percentile(pts[:, axis], 98)),
                            "n": int(len(l["idx"]))})
        par.sort(key=lambda p: -p["n"])
        info: dict[str, Any] = {"facades": par}
        if par:
            # Kısmi çekim bir cepheyi yalnız kısaltır (uzatmaz; uçlar P2–P98 ile kırpılı):
            # en kalabalık iki cephenin uzanımlarından büyüğü alınır.
            exts = [p["hi"] - p["lo"] for p in par[:2]]
            info["extents"] = [float(e) for e in exts]
            info["extent"] = float(max(exts))
        out["axes"][axis] = info
    # karşılıklı cephe uzaklığı: eksen a'ya paralel cephelerin offset farkı = diğer eksenin uzunluğu.
    # En kalabalık çiftten başlanır; birbirine çok yakın paralel bantlar (duvar + kaide,
    # saçak) aynı cephe sayılır ve atlanır. Dıştaki küçük paralel parçalar (çit, saçak)
    # artık en dış iki çizgi seçilmediği için uzaklığı şişirmez.
    for axis in (0, 1):
        par = out["axes"][axis]["facades"]
        other = 1 - axis
        for i in range(len(par)):
            done = False
            for j in range(i):
                sep = abs(par[i]["offset"] - par[j]["offset"])
                if sep > 4 * thr:
                    out["axes"][other]["separation"] = float(sep)
                    out["axes"][other]["separation_pair_n"] = [par[j]["n"], par[i]["n"]]
                    done = True
                    break
            if done:
                break
    for axis in (0, 1):
        a = out["axes"][axis]
        a["best"] = a.get("separation", a.get("extent"))
        a["best_method"] = "separation" if "separation" in a else ("extent" if "extent" in a else None)
    return out


def analyse(work: Path, *, mask_vote: float = 0.5, seed: int = 0) -> dict[str, Any]:
    model = M.load_sparse_model(work / "sparse" / "0")
    pts = model.points
    sel_info = None
    bm = work / "building_masks"
    if bm.is_dir():
        mask, sel_info = M.building_mask_votes(model, bm, vote_threshold=mask_vote)
        if int(mask.sum()) >= 50:
            pts = model.points[mask]
    grav = M.estimate_gravity(model.points, model.centers, camera_ups=model.camera_ups, seed=42)
    up = np.asarray(grav["up"], float)
    Rz = M.rotation_up_to_z(up)
    P = (Rz @ pts.T).T
    # istatistiksel aykırı atma (yatayda medyandan uzak)
    med = np.median(P, 0)
    dist = np.linalg.norm(P[:, :2] - med[:2], axis=1)
    keep = dist < np.percentile(dist, 97) * 1.2
    P = P[keep]
    xy = P[:, :2]
    span = float(np.linalg.norm(np.ptp(xy, 0)))
    thr = span / 120.0
    lines = find_lines(xy, thr=thr, min_pts=max(30, len(xy) // 40), seed=seed)
    if not lines:
        raise SystemExit("HATA: cephe çizgisi bulunamadı (bina noktası çok az olabilir)")
    axes = measure_axes(xy, lines, thr)
    a0, a1 = axes["axes"][0].get("best"), axes["axes"][1].get("best")
    dims = sorted([(a0, 0), (a1, 1)], key=lambda t: -(t[0] or 0))
    z = P[:, 2]
    ground = grav.get("plane_point")
    if ground is not None:
        zg = float((Rz @ np.asarray(ground, float))[2])
        height = float(np.percentile(z, 98) - zg)
        h_method = "zemin düzlemi → P98"
    else:
        height = float(np.percentile(z, 98) - np.percentile(z, 2))
        h_method = "P2 → P98 (zemin düzlemi yok)"
    return {
        "n_points_total": int(len(model.points)),
        "n_building_points": int(len(P)),
        "building_mask": sel_info,
        "gravity_source": grav.get("source"),
        "line_threshold_units": thr,
        "n_lines": len(lines),
        "axes": axes,
        "uzun_units": dims[0][0], "uzun_method": axes["axes"][dims[0][1]]["best_method"],
        "kisa_units": dims[1][0], "kisa_method": axes["axes"][dims[1][1]]["best_method"],
        "yukseklik_units": height, "yukseklik_method": h_method,
        "_plot": {"xy": xy, "lines": lines, "angle": axes["angle_deg"]},
        "_frame": {"Rz": Rz, "zg": (float((Rz @ np.asarray(ground, float))[2]) if ground is not None
                                     else float(np.percentile(z, 2))), "points": P},
    }


def plot(res: dict, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = res["_plot"]
    xy = d["xy"]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(xy[:, 0], xy[:, 1], s=1, c="#9aa", alpha=0.5, label="bina noktaları (üstten)")
    for k, l in enumerate(d["lines"]):
        q = xy[l["idx"]]
        ax.scatter(q[:, 0], q[:, 1], s=2, label=f"cephe {k} ({len(q)} nokta)")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_metric(work: Path, res: dict, s: float, out: dict) -> None:
    """Ölçekli, z-yukarı, zemin z=0 çıktılar: metric/building_facades.ply (+ mesh)."""
    fr = res["_frame"]
    Rz, zg = fr["Rz"], fr["zg"]
    mdir = work / "metric"
    mdir.mkdir(exist_ok=True)
    P = fr["points"].copy()
    P[:, 2] -= zg
    M.write_ply(mdir / "building_facades.ply", P * s)
    files = {"building_points": str(mdir / "building_facades.ply")}
    mesh_in = work / "dense" / "mesh.ply"
    if mesh_in.is_file():
        import open3d as o3d
        mesh = o3d.io.read_triangle_mesh(str(mesh_in))
        V = (Rz @ np.asarray(mesh.vertices).T).T
        V[:, 2] -= zg
        mesh.vertices = o3d.utility.Vector3dVector(V * s)
        o3d.io.write_triangle_mesh(str(mdir / "mesh_facades.ply"), mesh)
        files["mesh"] = str(mdir / "mesh_facades.ply")
    out["metric_files"] = files
    out["frame"] = "z yukarı (metre), zemin düzlemi z=0; ölçek cephe referansından"


def _kv(text: str) -> tuple[str, float]:
    k, v = text.split("=", 1)
    k = k.strip()
    if k not in ("uzun", "kisa", "yukseklik"):
        raise argparse.ArgumentTypeError("ad uzun|kisa|yukseklik olmalı")
    return k, float(v)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m recon.facades", description=__doc__.splitlines()[0])
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--ref", type=_kv, help="ölçek veren ölçü: uzun|kisa|yukseklik=<metre>")
    p.add_argument("--check", type=_kv, action="append", default=[], help="bağımsız kontrol: ad=<metre>")
    p.add_argument("--mask-vote", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    res = analyse(a.work, mask_vote=a.mask_vote, seed=a.seed)
    out: dict[str, Any] = {k: v for k, v in res.items() if not k.startswith("_")}
    title = f"{a.work.name}: uzun {res['uzun_units']:.3f} / kısa {res['kisa_units']:.3f} birim"
    if a.ref:
        name, meters = a.ref
        if any(c[0] == name for c in a.check):
            raise SystemExit("HATA: ölçeği veren ölçü kontrol olarak kullanılamaz")
        units = res[f"{name}_units"]
        s = meters / units
        out["scale"] = {"m_per_unit": s, "ref": {"name": name, "m": meters, "units": units}}
        out["metric"] = {k: res[f"{k}_units"] * s for k in ("uzun", "kisa", "yukseklik")}
        out["checks"] = []
        for name_c, m_c in a.check:
            est = res[f"{name_c}_units"] * s
            out["checks"].append({"name": name_c, "reference_m": m_c, "estimate_m": est,
                                  "error_cm": (est - m_c) * 100, "error_pct": (est - m_c) / m_c * 100})
        title += f"\nölçek {name}={meters} m → " + ", ".join(
            f"{c['name']} {c['estimate_m']:.3f} m (ref {c['reference_m']}, {c['error_pct']:+.1f}%)" for c in out["checks"])
    if a.ref:
        write_metric(a.work, res, out["scale"]["m_per_unit"], out)
    (a.work / "facades.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    plot(res, a.work / "facades.png", title)
    print(json.dumps({k: out[k] for k in out if k in ("uzun_units", "kisa_units", "yukseklik_units", "uzun_method",
                                                       "kisa_method", "scale", "metric", "checks", "n_building_points")},
                     ensure_ascii=False, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
