"""recon.facades: üstten görünümde cephe çizgilerinden kenar ölçüsü (sentetik)."""
import math

import numpy as np

from recon.facades import find_lines, measure_axes


def _wall(a, b, n, rng, noise=0.01):
    t = rng.random(n)[:, None]
    p = np.asarray(a) + t * (np.asarray(b) - np.asarray(a))
    return p + rng.normal(0, noise, p.shape)


def _rot(p, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return p @ np.array([[c, s], [-s, c]])


def test_rectangle_three_walls_with_clutter():
    rng = np.random.default_rng(1)
    L, W = 4.0, 2.0
    pts = np.vstack([
        _wall((0, 0), (L, 0), 1500, rng),          # uzun cephe
        _wall((0, W), (L * 0.8, W), 1400, rng),    # karşı uzun cephe, %80 görünür
        _wall((L, 0), (L, W), 1800, rng),          # kısa cephe
        _wall((0.5, W + 0.6), (2.0, W + 0.6), 300, rng),  # dışarıda küçük paralel parça (çit)
        rng.uniform(-1, 5, (100, 2)),             # dağınık gürültü
    ])
    pts = _rot(pts, 23.0)
    thr = np.linalg.norm(np.ptp(pts, 0)) / 120
    lines = find_lines(pts, thr=thr, min_pts=50)
    res = measure_axes(pts, lines, thr)
    best = sorted([res["axes"][0]["best"], res["axes"][1]["best"]])
    kisa, uzun = best
    # kısa kenar: karşılıklı uzun cepheler arası (çit parçası seçilmemeli)
    assert abs(kisa - W) < 0.05, res
    # uzun kenar: en uzun görünen cephenin uzanımı (P2–P98 kırpması ~%4 kısaltır)
    assert abs(uzun - L) / L < 0.06, res


def test_angle_is_recovered_mod_90():
    rng = np.random.default_rng(2)
    pts = _rot(np.vstack([_wall((0, 0), (3, 0), 800, rng), _wall((3, 0), (3, 2), 800, rng)]), 37.0)
    lines = find_lines(pts, thr=0.03, min_pts=50)
    res = measure_axes(pts, lines, 0.03)
    ang = res["angle_deg"] % 90
    assert min(abs(ang - 37.0), abs(ang - 37.0 + 90), abs(ang - 37.0 - 90)) < 1.0
