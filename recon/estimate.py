"""recon.estimate: ölçek (m/birim) + tahmini hata (X95, %) — tek komut.

Tasarım `recon/PLAN2.md` (GPT 6.3 Astra danışması, 2026-12-13):

* Ölçek kaynakları ve **bağıl 1σ** önselleri (mühendislik önselleri, doğrulanmış
  istatistik değil): kullanıcı kenar ölçüsü %3, WebXR+Umeyama %3,5,
  OSM ayak izi (eşleşme doğrulanmışsa) %10, kamera yüksekliği önseli
  1,45 ± 0,25 m → %17,2.
* Birleştirme log uzayında: ``x_i = ln s_i``, ``w_i = 1/σ_i²``,
  ``ŝ = exp(Σw_i x_i / Σw_i)``, ``σ_s = (Σw_i)^-1/2``. Uyuşmazlık
  ``Q = Σ w_i (x_i − ln ŝ)²`` ile χ²_{k−1, 0.95} üstünde yakalanırsa
  kaynaklar çelişiyor demektir: uyarı verilir ve en küçük σ'lı tek kaynağa düşülür.
* Geometrik σ_g: COLMAP yeniden çalıştırılmadan, **karelerin blok bootstrap'ı**
  (ardışık kare blokları yeniden örneklenir, yalnız o karelerde gözlenen 3B
  noktalarla cepheler yeniden uydurulur) → ``σ_g = 1,4826·MAD(L_b)/median(L_b)``,
  her boyut için ayrı.
* Kısmi cephe: `extent` ile ölçülen bir kenarın bir ucunda dik bir büyük cephe
  çizgisi (köşe) desteği yoksa (eşik içinde) o boyut **alt sınır** işaretlenir —
  sözleşme örneğindeki "Uzun cephenin bir ucu görünmüyor: ölçü alt sınır"
  durumu. Bootstrap bu sistematik (tek yönlü) eksikliği ölçemez, bu yüzden
  bayrak ayrıca taşınır.
* Gösterilen sayı: ``X95 = 1,96·√(σ_s² + σ_g²)·100`` (%). ``calibrated: false`` —
  gerçek ölçülü binalarla kalibre edilmedi.

Girdi (iş klasörü, `recon/PLAN.md` §4): ``sparse/0``, ``sfm_report.json``,
``meta.json`` (isteğe bağlı ``gps`` / ``known`` / ``webxr``), ``webxr.json``,
``building_masks/``. Çıktı: ``estimate.json`` (şema `recon/PLAN2.md`).

Kullanım::

    .venv/bin/python -m recon.estimate --work work/trafo
    .venv/bin/python -m recon.estimate --work work/wc --reps 80 --no-network

Not: hiç ölçek kaynağı yoksa ölçek uydurulmaz; ``ok: true`` kalır,
``scale.m_per_unit`` null olur, boyutlar yalnız oran olarak verilir.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from recon import facades as F
from recon import metric as M

DIMS = ("uzun", "kisa", "yukseklik")
DIM_LABELS = {"uzun": "Uzun kenar", "kisa": "Kısa kenar", "yukseklik": "Yükseklik"}
# "Bildiğin bir ölçü" alan adları (Türkçe + ASCII karşılıkları)
DIM_ALIASES = {
    "uzun": "uzun", "long": "uzun",
    "kisa": "kisa", "kısa": "kisa", "short": "kisa",
    "yukseklik": "yukseklik", "yükseklik": "yukseklik", "height": "yukseklik",
}

# --- tasarım önselleri (PLAN2 §"Hata tahmini tasarımı") --------------------
USER_LENGTH_SIGMA_PCT = 3.0
WEBXR_SIGMA_PCT = 3.5
OSM_SIGMA_PCT = 10.0
# OSM eşleşme doğrulaması: mühendislik eşikleri (ölçüm değil)
OSM_MIN_IOU = 0.6
OSM_MAX_RESIDUAL_PCT = 10.0
OSM_MAX_ASPECT_PCT = 25.0
CAMERA_HEIGHT_M = 1.45
CAMERA_HEIGHT_SIGMA_M = 0.25
CAMERA_HEIGHT_SIGMA_PCT = 100.0 * CAMERA_HEIGHT_SIGMA_M / CAMERA_HEIGHT_M  # 17,24 %
MAD_TO_SIGMA = 1.4826
Z95 = 1.96
BOOTSTRAP_REPS = 60
BOOTSTRAP_MIN_REPS = 50
BOOTSTRAP_MIN_VALID = 20
CORNER_TOL_FACTOR = 3.0
CALIBRATED = False
FILES = {"building_ply": "building.ply", "preview_top": "preview_top.png",
         "preview_3d": "preview_3d.png"}


# ---------------------------------------------------------------------------
# Küçük yardımcılar
# ---------------------------------------------------------------------------


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def log(message: str) -> None:
    print(f"[estimate] {message}", file=sys.stderr, flush=True)


def _round(value: Any, digits: int = 4) -> Any:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return round(float(value), digits)
    return value


def _jsonable(value: Any) -> Any:
    """numpy sayıları/NaN'ları JSON'a uygun hale getirir (NaN → null)."""

    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (int, np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _chi2_ppf(p: float, dof: int) -> float:
    """χ²_{dof} ters CDF'i; scipy yoksa Wilson–Hilferty yaklaşımı."""

    try:  # pragma: no cover - scipy kurulu
        from scipy.stats import chi2  # type: ignore

        return float(chi2.ppf(p, dof))
    except Exception:  # pragma: no cover - yedek yol
        z = 1.6448536269514722  # tek yönlü %95
        a = 2.0 / (9.0 * dof)
        return float(dof * (1.0 - a + z * math.sqrt(a)) ** 3)


def _axis_info(axes: Mapping[str, Any], axis: int) -> Mapping[str, Any]:
    """`measure_axes` çıktısında eksen bilgisi (anahtar int ya da str olabilir)."""

    group = axes.get("axes", axes)
    if axis in group:
        return group[axis]
    return group[str(axis)]


# ---------------------------------------------------------------------------
# Ölçek kaynaklarını birleştirme (log uzayı + Q testi)
# ---------------------------------------------------------------------------


def combine_log_space(
    sources: Sequence[Mapping[str, Any]], *, sigma_floor_pct: float = 1e-6
) -> dict[str, Any]:
    """Log uzayında ters varyans birleştirmesi ve χ² uyuşmazlık testi.

    ``sources``: ``{"name", "m_per_unit", "sigma_pct", ...}`` sözlükleri.
    Dönen sözlük ``m_per_unit``, ``sigma_pct``, ``consistent``, ``Q``,
    ``dof``, ``chi2_crit``, ``method``, ``used`` (isim listesi) ve
    ``warnings`` içerir. Ölçek uydurulmaz: kaynak yoksa ``m_per_unit`` None.
    """

    warnings: list[str] = []
    valued = [
        dict(item)
        for item in sources
        if item.get("m_per_unit") is not None and float(item["m_per_unit"]) > 0.0
    ]
    if not valued:
        return {
            "m_per_unit": None,
            "sigma_pct": None,
            "consistent": None,
            "Q": None,
            "dof": 0,
            "chi2_crit": None,
            "method": "none",
            "used": [],
            "warnings": warnings,
        }

    weighted = [
        item
        for item in valued
        if item.get("sigma_pct") is not None and float(item["sigma_pct"]) > sigma_floor_pct
    ]
    if not weighted:
        single = valued[0]
        warnings.append(
            f"Hiçbir ölçek kaynağının σ'sı yok; {single['name']} tek başına kullanıldı, "
            "belirsizlik bilinmiyor"
        )
        return {
            "m_per_unit": float(single["m_per_unit"]),
            "sigma_pct": None,
            "consistent": None,
            "Q": None,
            "dof": 0,
            "chi2_crit": None,
            "method": str(single["name"]),
            "used": [str(single["name"])],
            "warnings": warnings,
        }

    x = np.array([math.log(float(item["m_per_unit"])) for item in weighted], float)
    sigma = np.array([float(item["sigma_pct"]) / 100.0 for item in weighted], float)
    w = 1.0 / (sigma * sigma)
    x_hat = float((w * x).sum() / w.sum())
    sigma_s_pct = 100.0 * math.sqrt(1.0 / float(w.sum()))
    merged = math.exp(x_hat)

    k = len(weighted)
    dof = k - 1
    if k > 1:
        q = float((w * (x - x_hat) ** 2).sum())
        crit = _chi2_ppf(0.95, dof)
    else:
        q, crit = 0.0, None
    consistent = True if k == 1 else bool(q <= float(crit))
    used = [str(item["name"]) for item in weighted]
    method = "combined(" + "+".join(used) + ")"

    if not consistent:
        best = min(weighted, key=lambda item: float(item["sigma_pct"]))
        warnings.append(
            f"Ölçek kaynakları uyuşmuyor: Q={q:.2f} > χ²({dof}, %95)={float(crit):.2f}. "
            f"En güvenilir tek kaynağa düşüldü: {best['name']} "
            f"({float(best['m_per_unit']):.3f} m/birim, σ=%{float(best['sigma_pct']):.1f})"
        )
        unused = [name for name in used if name != str(best["name"])]
        if unused:
            warnings.append(
                "Uyuşmayan kaynak(lar) ölçeğe katılmadı: " + ", ".join(unused)
                + "; gerçek belirsizlik önsellerden büyük olabilir"
            )
        return {
            "m_per_unit": float(best["m_per_unit"]),
            "sigma_pct": float(best["sigma_pct"]),
            "consistent": False,
            "Q": q,
            "dof": dof,
            "chi2_crit": None if crit is None else float(crit),
            "method": f"fallback({best['name']})",
            "used": [str(best["name"])],
            "warnings": warnings,
        }

    weighted_names = {str(item["name"]) for item in weighted}
    skipped = [str(item["name"]) for item in valued if str(item["name"]) not in weighted_names]
    if skipped:
        warnings.append(
            "σ'sı olmadığı için birleştirmeye katılmayan kaynak(lar): " + ", ".join(skipped)
        )
    return {
        "m_per_unit": float(merged),
        "sigma_pct": float(sigma_s_pct),
        "consistent": consistent,
        "Q": q,
        "dof": dof,
        "chi2_crit": None if crit is None else float(crit),
        "method": method,
        "used": used,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Kısmi cephe (alt sınır) tespiti
# ---------------------------------------------------------------------------


def corner_support(
    axes: Mapping[str, Any], axis: int, *, thr: float, factor: float = CORNER_TOL_FACTOR
) -> dict[str, Any]:
    """Bir eksenin ``extent`` ölçüsünün uçlarında köşe desteği var mı?

    Destek, o eksene **dik** büyük cephe çizgisinin (offset) uçla ``factor·thr``
    içinde kesişmesi demektir. Bir uç köşesizse (cephe orada kesilmiş) ölçü yalnız
    kısalabilir: ``lower_bound`` işaretlenir (sözleşme örneği: trafo uzun 3,56 m
    "bir ucu görünmüyor → alt sınır"). ``separation`` ölçüsünde uçlar zaten iki
    cephe düzlemidir; kontrol edilmez (``lower_bound: False``).
    """

    info = _axis_info(axes, axis)
    kind = info.get("best_method")
    out: dict[str, Any] = {"checked": False, "method": kind, "lo": None, "hi": None,
                           "tol_units": float(factor * thr), "lower_bound": False}
    if kind != "extent" or not info.get("facades"):
        out["reason"] = "ölçü karşılıklı cephe düzlemlerinden (separation)" if kind == "separation" \
            else "cephe uzunluğu yok"
        return out

    par = list(info["facades"][:2])
    exts = [float(p["hi"]) - float(p["lo"]) for p in par]
    chosen = par[int(np.argmax(exts))]
    other = list(_axis_info(axes, 1 - axis).get("facades") or [])
    offsets = [float(p["offset"]) for p in other]
    tol = float(factor * thr)
    lo = float(chosen["lo"])
    hi = float(chosen["hi"])
    out["checked"] = True
    out["lo_value"] = lo
    out["hi_value"] = hi
    out["n_perpendicular_facades"] = len(offsets)
    out["lo"] = any(abs(lo - o) <= tol for o in offsets)
    out["hi"] = any(abs(hi - o) <= tol for o in offsets)
    if not out["lo"] and not out["hi"]:
        out["reason"] = "iki uçta da köşe desteği yok"
    elif not out["hi"]:
        out["reason"] = "üst uçta köşe desteği yok"
    elif not out["lo"]:
        out["reason"] = "alt uçta köşe desteği yok"
    else:
        out["reason"] = "iki uçta köşe desteği var"
    out["lower_bound"] = not (out["lo"] and out["hi"])
    return out


# ---------------------------------------------------------------------------
# Blok bootstrap
# ---------------------------------------------------------------------------


def block_bootstrap_frames(
    names: Sequence[str], *, reps: int, seed: int = 0, block_size: int | None = None
) -> tuple[list[list[str]], int]:
    """Ardışık kare bloklarını (yerine koyarak) yeniden örnekler.

    Kareler çekim sırasına göre (isim sırası) dizilir, ``block_size`` uzunluğunda
    ardışık bloklara bölünür, ``ceil(n/block)`` blok yerine koyarak çekilir;
    seçilen bloklardaki karelerin **birleşimi** döner (tekrarlar teke iner).
    """

    order = list(names)
    n = len(order)
    if n == 0 or reps <= 0:
        return [], 0
    size = int(block_size) if block_size else max(2, int(round(math.sqrt(n))))
    size = max(1, min(size, n))
    blocks = [order[i:i + size] for i in range(0, n, size)]
    rng = np.random.default_rng(seed)
    samples: list[list[str]] = []
    for _ in range(int(reps)):
        picks = rng.integers(0, len(blocks), len(blocks))
        seen: dict[str, None] = {}
        for index in picks:
            for name in blocks[int(index)]:
                seen[name] = None
        samples.append(list(seen))
    return samples, size


def sigma_from_samples(values: Iterable[float]) -> tuple[float | None, float | None]:
    """``σ = 1,4826·MAD/median`` (bağıl, %) ve medyanı döndürür."""

    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if len(clean) < 2:
        return None, None
    array = np.asarray(clean, float)
    median = float(np.median(array))
    if median <= 0.0:
        return None, None
    mad = float(np.median(np.abs(array - median)))
    return 100.0 * MAD_TO_SIGMA * mad / median, median


def x95_pct(sigma_scale_pct: float | None, sigma_geom_pct: float | None) -> float | None:
    """Gösterilen aralık: ``X95 = 1,96·√(σ_s² + σ_g²)`` (%, 1σ girdiler)."""

    if sigma_scale_pct is None or sigma_geom_pct is None:
        return None
    return Z95 * math.sqrt(float(sigma_scale_pct) ** 2 + float(sigma_geom_pct) ** 2)


# ---------------------------------------------------------------------------
# Nokta bulutu hazırlığı ve yeniden uydurma
# ---------------------------------------------------------------------------


def prepare_cloud(model: M.SparseModel, work: Path, *, mask_vote: float = 0.5,
                  seed: int = 42) -> dict[str, Any]:
    """`facades.analyse` ile aynı nokta kümesi/çerçevesi (bootstrap için).

    Bootstrap tekrarlarında kullanılacak üstten görünüm (``xy``), z, zemin
    seviyesi (``zg``) ve cephe çizgisi eşiği burada bir kez hazırlanır; böylece
    bütün tekrarlar aynı çerçeve ve aynı eşikle ölçülür. ``keep_rows``,
    ``model.points`` içindeki tutulan satırların indeksleridir (gözlem matrisini
    aynı sıraya getirmek için).
    """

    mask = np.ones(model.points.shape[0], dtype=bool)
    mask_info: dict[str, Any] | None = None
    masks_dir = work / "building_masks"
    if masks_dir.is_dir():
        try:
            selected, info = M.building_mask_votes(model, masks_dir, vote_threshold=mask_vote)
            if int(selected.sum()) >= 50:
                mask = selected
                mask_info = info
        except M.MetricError:
            mask_info = None
    grav = M.estimate_gravity(model.points, model.centers, camera_ups=model.camera_ups, seed=seed)
    up = np.asarray(grav["up"], float)
    Rz = M.rotation_up_to_z(up)
    rows = np.flatnonzero(mask)
    P = (Rz @ model.points[rows].T).T
    med = np.median(P, 0)
    dist = np.linalg.norm(P[:, :2] - med[:2], axis=1)
    keep_local = dist < np.percentile(dist, 97) * 1.2
    rows = rows[keep_local]
    P = P[keep_local]
    xy = P[:, :2]
    span = float(np.linalg.norm(np.ptp(xy, 0)))
    thr = span / 120.0
    zg = grav.get("plane_point")
    zg_value = float((Rz @ np.asarray(zg, float))[2]) if zg is not None else float(np.percentile(P[:, 2], 2))
    return {
        "points_model": np.asarray(model.points[mask], float),
        "mask_info": mask_info,
        "gravity": grav,
        "up": up,
        "Rz": Rz,
        "zg": zg_value,
        "xy": xy,
        "z": P[:, 2],
        "keep_rows": rows,
        "thr": thr,
        "min_pts": max(30, len(xy) // 40),
        "n_points": int(len(xy)),
    }


def measure_cloud(xy: np.ndarray, *, thr: float, min_pts: int, seed: int) -> dict[str, Any] | None:
    """Üstten görünümden cephe çizgilerini yeniden uydurup iki yatay ölçüyü verir."""

    if len(xy) < max(200, min_pts):
        return None
    lines = F.find_lines(xy, thr=thr, min_pts=min_pts, seed=seed)
    if not lines:
        return None
    axes = F.measure_axes(xy, lines, thr)
    a0 = _axis_info(axes, 0).get("best")
    a1 = _axis_info(axes, 1).get("best")
    if a0 is None or a1 is None:
        return None
    dims = sorted([(float(a0), 0), (float(a1), 1)], key=lambda item: -item[0])
    return {
        "uzun": dims[0][0],
        "kisa": dims[1][0],
        "axes": axes,
        "axis_of": {"uzun": dims[0][1], "kisa": dims[1][1]},
        "n_points": int(len(xy)),
    }


def observation_matrix(model: M.SparseModel) -> tuple[list[str], np.ndarray]:
    """3B nokta × kare gözlem matrisi (bootstrap kare seçimi için)."""

    names = sorted(model.views)
    columns = {name: index for index, name in enumerate(names)}
    rows = {int(pid): index for index, pid in enumerate(model.point_ids)}
    matrix = np.zeros((model.points.shape[0], len(names)), dtype=bool)
    for point_id, hits in model.observations.items():
        row = rows.get(int(point_id))
        if row is None:
            continue
        for name, _x, _y in hits:
            column = columns.get(name)
            if column is not None:
                matrix[row, column] = True
    return names, matrix


def block_bootstrap(
    cloud: Mapping[str, Any],
    model: M.SparseModel,
    *,
    reps: int = BOOTSTRAP_REPS,
    seed: int = 0,
    block_size: int | None = None,
    min_points_frac: float = 0.15,
    progress: bool = False,
) -> dict[str, Any]:
    """Karelerin blok bootstrap'ı: her tekrarda cepheler yeniden uydurulur."""

    names, obs = observation_matrix(model)
    columns = {name: index for index, name in enumerate(names)}
    # bootstrap nokta kümesi: `prepare_cloud`'un tuttuğu noktalar (model sırasıyla)
    samples, size = block_bootstrap_frames(names, reps=reps, seed=seed, block_size=block_size)
    xy, z = cloud["xy"], cloud["z"]
    thr, min_pts, zg = cloud["thr"], cloud["min_pts"], cloud["zg"]
    obs = obs[np.asarray(cloud["keep_rows"], dtype=np.int64)]
    min_points = max(int(min_points_frac * len(xy)), 200)
    values: dict[str, list[float]] = {dim: [] for dim in DIMS}
    skipped = 0
    for index, frames in enumerate(samples):
        if progress and (index + 1) % 10 == 0:
            log(f"bootstrap {index + 1}/{len(samples)}")
        if not frames:
            skipped += 1
            continue
        cols = [columns[name] for name in frames if name in columns]
        if not cols:
            skipped += 1
            continue
        selected = obs[:, cols].any(axis=1)
        if int(selected.sum()) < min_points:
            skipped += 1
            continue
        measured = measure_cloud(xy[selected], thr=thr, min_pts=min_pts, seed=seed + index + 1)
        if measured is None:
            skipped += 1
            continue
        values["uzun"].append(measured["uzun"])
        values["kisa"].append(measured["kisa"])
        values["yukseklik"].append(float(np.percentile(z[selected], 98)) - zg)
    sigma: dict[str, float | None] = {}
    median_units: dict[str, float | None] = {}
    for dim in DIMS:
        dim_sigma, dim_median = sigma_from_samples(values[dim])
        sigma[dim] = dim_sigma
        median_units[dim] = dim_median
    return {
        "reps": int(reps),
        "reps_valid": int(len(values["uzun"])),
        "reps_skipped": int(skipped),
        "block_size": int(size),
        "n_frames": len(names),
        "min_points": int(min_points),
        "sigma_g_pct": sigma,
        "median_units": median_units,
        "n_samples": {dim: len(values[dim]) for dim in DIMS},
    }


# ---------------------------------------------------------------------------
# Ölçek kaynakları
# ---------------------------------------------------------------------------


def _known_specs(meta: Mapping[str, Any]) -> tuple[list[tuple[str, float]], list[str]]:
    """`meta.known` → ([(boyut, metre)], sorunlar); sözleşme dışı adlar atlanır."""

    raw = meta.get("known")
    if raw is None:
        return [], []
    entries = raw if isinstance(raw, list) else [raw]
    out: list[tuple[str, float]] = []
    problems: list[str] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            problems.append("meta.known kaydı sözlük değil")
            continue
        name = str(entry.get("name", "")).strip().lower()
        dim = DIM_ALIASES.get(name)
        value = entry.get("m", entry.get("metre"))
        try:
            metres = float(value)
        except (TypeError, ValueError):
            problems.append(f"meta.known {name or '?'}: metre sayı değil ({value!r})")
            continue
        if dim is None:
            problems.append(
                f"meta.known adı tanınmadı: {name or '?'} (uzun|kisa|yukseklik olmalı)"
            )
            continue
        if not math.isfinite(metres) or metres <= 0.0:
            problems.append(f"meta.known {dim}: geçersiz metre ({metres})")
            continue
        out.append((dim, metres))
    return out, problems


def source_known(meta: Mapping[str, Any], fac: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """`meta.known` ölçülerini cephe ölçüleriyle eşler (σ = %3 önseli)."""

    sources: list[dict[str, Any]] = []
    specs, warnings = _known_specs(meta)
    for dim, metres in specs:
        units = float(fac[f"{dim}_units"])
        method = fac[f"{dim}_method"]
        source = {
            "name": f"known:{dim}",
            "kind": "known",
            "m_per_unit": metres / units,
            "sigma_pct": USER_LENGTH_SIGMA_PCT,
            "used": False,
            "note": (f"meta.known {dim}={metres:.2f} m, cephe ölçüsü {units:.4f} birim "
                     f"({method}); kullanıcı ölçüsü önseli σ=%{USER_LENGTH_SIGMA_PCT:.1f}"),
            "detail": {"dim": dim, "metres": metres, "units": units, "method": method},
        }
        sources.append(source)
    return sources, warnings


def source_webxr(model: M.SparseModel, work: Path,
                 meta: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], list[str]]:
    """`webxr.json` + Umeyama (σ = %3,5 önseli).

    WebXR verisi isteğe bağlıdır: ne ``meta.webxr`` ne de ``webxr.json`` varsa
    uyarı üretilmez (kaynak yokluğu ``scale.sources[].note`` alanında yazar).
    """

    warnings: list[str] = []
    declared = bool((meta or {}).get("webxr")) or (work / "webxr.json").exists()
    try:
        res = M.scale_from_webxr(model, work)
    except Exception as exc:  # noqa: BLE001 - eksik/bozuk webxr ölçeği işi durdurmasın
        if declared:
            warnings.append(f"WebXR ölçeği kurulamadı: {exc}")
        return ({"name": "webxr", "kind": "webxr", "m_per_unit": None, "sigma_pct": None,
                 "used": False, "note": f"WebXR ölçeği kurulamadı: {exc}"}, warnings)
    value = res.get("value")
    if value is None:
        if declared:
            warnings.append(f"WebXR verisi bildirildi ama ölçek kurulamadı: "
                            f"{res.get('error') or 'bilinmeyen neden'}")
        return ({"name": "webxr", "kind": "webxr", "m_per_unit": None, "sigma_pct": None,
                 "used": False, "note": res.get("error") or "WebXR verisi yok"}, warnings)
    detail = dict(res.get("detail") or {})
    computed = res.get("sigma_pct")
    note = (f"WebXR yörüngesi → Umeyama ({detail.get('n_inliers')}/{detail.get('n_pairs')} eşleşme, "
            f"RMSE {detail.get('rmse_m')} m); σ=%{WEBXR_SIGMA_PCT:.1f} önseli")
    if computed is not None and float(computed) > WEBXR_SIGMA_PCT:
        warnings.append(
            f"WebXR hizalaması kendi belirsizliğini %{float(computed):.1f} veriyor; "
            f"tasarım önseli %{WEBXR_SIGMA_PCT:.1f} kullanıldı (belirsizlik olduğundan küçük olabilir)"
        )
    return ({"name": "webxr", "kind": "webxr", "m_per_unit": float(value),
             "sigma_pct": WEBXR_SIGMA_PCT, "used": False, "note": note,
             "detail": detail}, warnings)


def osm_match_verified(detail: Mapping[str, Any]) -> tuple[bool, str]:
    """OSM ölçeğinin modele gerçekten oturduğunu eşiklerle sınar.

    Üç ölçüt birlikte aranır: zarf–poligon IoU, en-boy uyuşmazlığı ve artık.
    (``corner_deviation.inside_fraction`` sınır üzerindeki noktaları "dışarıda"
    saydığı için tam oturan ayak izinde bile 0,25 çıkıyor; bu yüzden kullanılmaz.)
    """

    iou = detail.get("iou")
    residual = detail.get("residual_pct") or {}
    aspect = detail.get("aspect_mismatch_pct")
    problems: list[str] = []
    if iou is None or float(iou) < OSM_MIN_IOU:
        problems.append(f"IoU {_round(iou, 3)} < {OSM_MIN_IOU}")
    worst = None
    if isinstance(residual, Mapping) and residual:
        worst = max(abs(float(value)) for value in residual.values())
    if worst is None or worst > OSM_MAX_RESIDUAL_PCT:
        problems.append(f"artık %{_round(worst, 1)} > %{OSM_MAX_RESIDUAL_PCT:.0f}")
    if aspect is None or float(aspect) > OSM_MAX_ASPECT_PCT:
        problems.append(f"en-boy uyuşmazlığı %{_round(aspect, 1)} > %{OSM_MAX_ASPECT_PCT:.0f}")
    return (not problems), ", ".join(problems)


def source_osm(
    meta: Mapping[str, Any],
    cloud: Mapping[str, Any],
    *,
    allow_network: bool = True,
    radius_m: float = 50.0,
    timeout_s: float = 10.0,
) -> tuple[dict[str, Any], list[str]]:
    """`meta.gps` → OSM ayak izi → ölçek (eşleşme doğrulanmışsa σ = %10)."""

    warnings: list[str] = []
    empty = {"name": "osm", "kind": "osm", "m_per_unit": None, "sigma_pct": None, "used": False}
    gps = meta.get("gps")
    if not isinstance(gps, Mapping):
        return (dict(empty, note="meta.gps yok; OSM ölçeği kullanılamaz"), warnings)
    try:
        lat = float(gps["lat"])
        lon = float(gps["lon"])
    except (KeyError, TypeError, ValueError):
        return (dict(empty, note="meta.gps geçersiz (lat/lon sayı değil)"), warnings)
    if not allow_network:
        return (dict(empty, note="ağ erişimi kapatıldı (--no-network); OSM ölçeği atlandı"),
                warnings)

    try:
        from scale.osm_footprint import fetch_osm_footprints

        footprints = fetch_osm_footprints(lat, lon, radius_m=radius_m, timeout=timeout_s)
    except Exception as exc:  # noqa: BLE001 - ağ yoksa sessizce atla + uyarı
        warnings.append(f"OSM'e erişilemedi ({type(exc).__name__}: {exc}); OSM ölçeği atlandı")
        return (dict(empty, note="OSM sorgusu başarısız (ağ yok)"), warnings)
    if not footprints:
        warnings.append(f"OSM'de {radius_m:.0f} m içinde bina ayak izi yok; OSM ölçeği atlandı")
        return (dict(empty, note="yakında OSM ayak izi yok"), warnings)

    footprint = footprints[0]
    try:
        res = M.scale_from_osm(
            cloud["points_model"],
            footprint=footprint,
            up=cloud["up"],
            plane_point=cloud["gravity"].get("plane_point"),
            source_text={"lat": lat, "lon": lon, "gps_accuracy_m": gps.get("accuracy_m"),
                         "radius_m": radius_m, "source": "overpass"},
        )
    except M.MetricError as exc:
        warnings.append(f"OSM ölçeği kurulamadı: {exc}")
        return (dict(empty, note=f"OSM ölçeği kurulamadı: {exc}"), warnings)

    detail = dict(res.get("detail") or {})
    verified, mismatch = osm_match_verified(detail)
    note = (f"OSM {footprint.get('osm_type')}/{footprint.get('osm_id')} "
            f"({float(footprint.get('short_side_m', 0.0)):.2f}×"
            f"{float(footprint.get('long_side_m', 0.0)):.2f} m, "
            f"{float(footprint.get('distance_m', 0.0) or 0.0):.1f} m uzakta); "
            f"model zarfı IoU {_round(detail.get('iou'), 3)}")
    if not verified:
        warnings.append(
            "OSM ayak izi modelle zayıf eşleşiyor "
            f"({mismatch}); ölçek kaynağı olarak kullanılmadı"
        )
        return ({"name": "osm", "kind": "osm", "m_per_unit": float(res["value"]),
                 "sigma_pct": None, "used": False,
                 "note": note + " — eşleşme doğrulanmadı", "detail": detail}, warnings)
    return ({"name": "osm", "kind": "osm", "m_per_unit": float(res["value"]),
             "sigma_pct": OSM_SIGMA_PCT, "used": False,
             "note": note + f"; eşleşme doğrulandı, σ=%{OSM_SIGMA_PCT:.0f} önseli",
             "detail": detail}, warnings)


def source_camera_height(cloud: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Kamera yüksekliği önseli: ``s = 1,45 / median(zemine dik uzaklık)``."""

    warnings: list[str] = []
    empty = {"name": "camera_height", "kind": "camera_height", "m_per_unit": None,
             "sigma_pct": None, "used": False}
    gravity = cloud["gravity"]
    plane_point = gravity.get("plane_point")
    if plane_point is None:
        warnings.append(
            "Zemin düzlemi bulunamadı (yerçekimi kaynağı: "
            f"{gravity.get('source')}); kamera yüksekliği önseli kullanılmadı"
        )
        return (dict(empty, note="zemin düzlemi yok; kamera yüksekliği önseli kullanılamaz"),
                warnings)

    centers = cloud["centers"]
    up = cloud["up"]
    heights = (centers - np.asarray(plane_point, float).reshape(1, 3)) @ up.reshape(3)
    finite = heights[np.isfinite(heights)]
    if finite.size < 3:
        warnings.append("Kamera merkezleri zemine göre ölçülemedi; kamera önseli kullanılmadı")
        return (dict(empty, note="kamera yükseklikleri hesaplanamadı"), warnings)
    h_units = float(np.median(finite))
    if h_units <= 0.0:
        warnings.append(
            "Kamera merkezleri zemin düzleminin altında çıkıyor (medyan "
            f"{h_units:.3f} birim); kamera yüksekliği önseli kullanılmadı"
        )
        return (dict(empty, note="medyan kamera yüksekliği <= 0"), warnings)

    scale = CAMERA_HEIGHT_M / h_units
    note = (f"kamera merkezlerinin zemine dik uzaklığı medyanı {h_units:.3f} birim "
            f"(p25 {np.percentile(finite, 25):.3f}, p75 {np.percentile(finite, 75):.3f}); "
            f"s = {CAMERA_HEIGHT_M:.2f}/{h_units:.3f} = {scale:.3f}; "
            f"önsel {CAMERA_HEIGHT_M:.2f} ± {CAMERA_HEIGHT_SIGMA_M:.2f} m → "
            f"σ=%{CAMERA_HEIGHT_SIGMA_PCT:.1f}")
    return ({"name": "camera_height", "kind": "camera_height", "m_per_unit": scale,
             "sigma_pct": CAMERA_HEIGHT_SIGMA_PCT, "used": False, "note": note,
             "detail": {"h_units_median": h_units,
                        "h_units_p25": float(np.percentile(finite, 25)),
                        "h_units_p75": float(np.percentile(finite, 75)),
                        "n_centers": int(finite.size),
                        "gravity_source": gravity.get("source")}}, warnings)


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------


def _sfm_stats(work: Path) -> tuple[int | None, int | None, float | None, list[str]]:
    report = _read_json(work / "sfm_report.json", default=None)
    warnings: list[str] = []
    if not isinstance(report, Mapping):
        warnings.append("sfm_report.json yok: kayıt oranı ve izdüşüm hatası raporlanamadı")
        return None, None, None, warnings
    registered = report.get("registered")
    total = report.get("total")
    reproj = report.get("mean_reproj_px")
    if registered is not None and total:
        ratio = float(registered) / float(total)
        if ratio < 0.7:
            warnings.append(
                f"Karelerin yalnız %{100.0 * ratio:.1f}'i kayıtlı ({registered}/{total}): "
                "model tek parça değil, ölçüler eksik olabilir"
            )
    return (
        None if registered is None else int(registered),
        None if total is None else int(total),
        None if reproj is None else float(reproj),
        warnings,
    )


def estimate(
    work: Path | str,
    *,
    reps: int = BOOTSTRAP_REPS,
    seed: int = 0,
    block_size: int | None = None,
    allow_network: bool = True,
    osm_radius_m: float = 50.0,
    osm_timeout_s: float = 10.0,
    mask_vote: float = 0.5,
    corner_tol_factor: float = CORNER_TOL_FACTOR,
    write: bool = True,
) -> dict[str, Any]:
    """İş klasöründen ``estimate.json`` üretir (ölçek + tahmini hata)."""

    work = Path(work)
    warnings: list[str] = []
    meta = _read_json(work / "meta.json", default={}) or {}
    if not isinstance(meta, Mapping):
        warnings.append("meta.json sözlük değil; yok sayıldı")
        meta = {}
    registered, total, reproj_px, sfm_warnings = _sfm_stats(work)
    warnings.extend(sfm_warnings)

    try:
        model = M.load_sparse_model(work / "sparse" / "0")
    except M.MetricError as exc:
        payload = {
            "ok": False,
            "registered": registered, "total": total, "reproj_px": _round(reproj_px),
            "scale": {"m_per_unit": None, "sigma_pct": None, "consistent": None, "Q": None,
                      "sources": []},
            "dims": {}, "error_x95_pct": None, "calibrated": CALIBRATED,
            "warnings": warnings + [f"Seyrek model okunamadı: {exc}"], "files": dict(FILES),
        }
        if write:
            M.write_json(work / "estimate.json", payload)
        return payload

    log(f"{work.name}: {len(model.views)} kayıtlı kare, {len(model.points)} 3B nokta")

    # 1) Cephe ölçüleri (Faz 1 modülü; değiştirilmedi)
    try:
        fac = F.analyse(work, mask_vote=mask_vote, seed=0)
    except (SystemExit, M.MetricError) as exc:
        message = str(exc) or "cepheden ölçü çıkarılamadı"
        warnings.append(f"Cephe ölçüleri çıkarılamadı: {message}")
        payload = {
            "ok": False,
            "registered": registered, "total": total, "reproj_px": _round(reproj_px),
            "scale": {"m_per_unit": None, "sigma_pct": None, "consistent": None, "Q": None,
                      "sources": []},
            "dims": {}, "error_x95_pct": None, "calibrated": CALIBRATED,
            "warnings": warnings, "files": dict(FILES), "error": message,
        }
        if write:
            M.write_json(work / "estimate.json", payload)
        return payload
    log(f"cephe: uzun {fac['uzun_units']:.3f} ({fac['uzun_method']}), "
        f"kısa {fac['kisa_units']:.3f} ({fac['kisa_method']}), "
        f"yükseklik {fac['yukseklik_units']:.3f} birim")

    if fac.get("gravity_source") == "camera_axes" or fac.get("gravity_source") is None:
        warnings.append(
            f"Yerçekimi kaynağı {fac.get('gravity_source')}: zemin düzlemi zayıf, "
            "yükseklik ve kamera önseli güvenilmez"
        )

    # 2) Bootstrap için nokta bulutu çerçevesi
    cloud = prepare_cloud(model, work, mask_vote=mask_vote)
    cloud["centers"] = model.centers
    if cloud["n_points"] != int(fac["n_building_points"]):
        warnings.append(
            f"Bootstrap nokta kümesi cephe analiziyle uyuşmuyor "
            f"({cloud['n_points']} ≠ {fac['n_building_points']}); σ_g yaklaşıktır"
        )

    # 3) Ölçek kaynakları
    sources: list[dict[str, Any]] = []
    known_sources, known_warnings = source_known(meta, fac)
    sources.extend(known_sources)
    warnings.extend(known_warnings)

    webxr_source, webxr_warnings = source_webxr(model, work, meta)
    sources.append(webxr_source)
    warnings.extend(webxr_warnings)

    osm_source, osm_warnings = source_osm(meta, cloud, allow_network=allow_network,
                                          radius_m=osm_radius_m, timeout_s=osm_timeout_s)
    sources.append(osm_source)
    warnings.extend(osm_warnings)

    camera_source, camera_warnings = source_camera_height(cloud)
    sources.append(camera_source)
    warnings.extend(camera_warnings)

    combined = combine_log_space(sources)
    warnings.extend(combined["warnings"])
    for source in sources:
        source["used"] = str(source["name"]) in combined["used"]
        if source.get("m_per_unit") is not None and not source["used"] and combined["used"]:
            source.setdefault("note", "")
            source["note"] = (source["note"] + " — birleştirmeye katılmadı").strip(" —")
    m_per_unit = combined["m_per_unit"]
    sigma_s = combined["sigma_pct"]

    if m_per_unit is None:
        warnings.append(
            "Hiçbir ölçek kaynağı yok (meta.known / gps / webxr yok): ölçek uydurulmadı, "
            "boyutlar yalnız oran olarak verildi"
        )

    # 4) Geometrik σ_g (blok bootstrap)
    bootstrap = block_bootstrap(cloud, model, reps=reps, seed=seed, block_size=block_size,
                                progress=True)
    log(f"bootstrap: {bootstrap['reps_valid']}/{bootstrap['reps']} geçerli tekrar, "
        f"blok {bootstrap['block_size']} kare")
    if bootstrap["reps_valid"] < BOOTSTRAP_MIN_VALID:
        detail = ("σ_g hesaplanmadı" if any(value is None for value in bootstrap["sigma_g_pct"].values())
                  else "σ_g bu az sayıda tekrardan, gürültülü")
        warnings.append(
            f"Bootstrap yetersiz: {bootstrap['reps_valid']} geçerli tekrar "
            f"(eşik {BOOTSTRAP_MIN_VALID}); {detail}"
        )
    elif bootstrap["reps"] < BOOTSTRAP_MIN_REPS:
        warnings.append(
            f"Bootstrap tekrar sayısı {bootstrap['reps']} < tasarım eşiği {BOOTSTRAP_MIN_REPS}; "
            "σ_g gürültülü"
        )

    # 5) Boyutlar
    sigma_g = bootstrap["sigma_g_pct"]
    dims: dict[str, Any] = {}
    for dim in DIMS:
        units = float(fac[f"{dim}_units"])
        method = str(fac[f"{dim}_method"])
        if dim == "yukseklik":
            method = "zemin→P98" if "zemin" in method.lower() else "P2→P98"
        value_m = None if m_per_unit is None else units * m_per_unit
        dim_sigma_g = sigma_g.get(dim)
        dim_x95 = x95_pct(sigma_s, dim_sigma_g) if value_m is not None else None
        entry: dict[str, Any] = {
            "m": _round(value_m, 3),
            "x95_pct": _round(dim_x95, 1),
            "lower_bound": False,
            "method": method,
            "sigma_g_pct": _round(dim_sigma_g, 2),
            "units": _round(units, 4),
            "n_bootstrap": bootstrap["n_samples"][dim],
        }
        if value_m is None:
            entry["ratio_to_uzun"] = _round(units / float(fac["uzun_units"]), 4)
        dims[dim] = entry

    # eksen eşlemesi (facades.analyse uzun/kısa atamasını tekrarlar)
    a0 = _axis_info(fac["axes"], 0).get("best")
    a1 = _axis_info(fac["axes"], 1).get("best")
    ranked = sorted([(float(a0), 0), (float(a1), 1)], key=lambda item: -item[0])
    axis_of = {"uzun": ranked[0][1], "kisa": ranked[1][1]}
    for dim, axis in axis_of.items():
        support = corner_support(fac["axes"], axis, thr=float(fac["line_threshold_units"]),
                                 factor=corner_tol_factor)
        dims[dim]["lower_bound"] = bool(support["lower_bound"])
        dims[dim]["corner_support"] = {"checked": support["checked"], "lo": support["lo"],
                                       "hi": support["hi"],
                                       "tol_units": _round(support["tol_units"], 4),
                                       "n_perpendicular_facades": support.get("n_perpendicular_facades")}
        if support["lower_bound"]:
            warnings.append(
                f"{DIM_LABELS[dim]}: {support['reason']} (dik cephe çizgisi "
                f"±{support['tol_units']:.3f} birim içinde yok) — ölçü alt sınır, "
                "gerçek kenar daha uzun olabilir"
            )

    # 6) Ölçek kaynağı alt sınır bir kenardan kurulduysa tüm ölçüler kayar
    for source in sources:
        dim = (source.get("detail") or {}).get("dim") if source.get("used") else None
        if dim in dims and dims[dim].get("lower_bound"):
            warnings.append(
                f"Ölçek alt sınır işaretli '{dim}' kenarından kuruldu: bu kenar eksik "
                "ölçülmüşse diğer boyutlar da orantılı olarak büyük çıkar"
            )

    error_x95 = None
    values = [dims[dim]["x95_pct"] for dim in DIMS if dims[dim]["x95_pct"] is not None]
    if values:
        error_x95 = max(values)
    if m_per_unit is None:
        error_x95 = None

    scale_block = {
        "m_per_unit": _round(m_per_unit, 4),
        "sigma_pct": _round(sigma_s, 2),
        "consistent": combined["consistent"],
        "Q": _round(combined["Q"], 3),
        "method": combined["method"],
        "dof": combined["dof"],
        "chi2_crit": _round(combined["chi2_crit"], 3),
        "sources": [
            {
                "name": source["name"],
                "kind": source.get("kind"),
                "m_per_unit": _round(source.get("m_per_unit"), 4),
                "sigma_pct": _round(source.get("sigma_pct"), 2),
                "used": bool(source.get("used")),
                "note": source.get("note"),
            }
            for source in sources
        ],
    }

    payload = {
        "ok": True,
        "registered": registered,
        "total": total,
        "reproj_px": _round(reproj_px),
        "scale": scale_block,
        "dims": dims,
        "error_x95_pct": error_x95,
        "calibrated": CALIBRATED,
        "bootstrap": {
            "method": "kare blok bootstrap + cephe yeniden uydurma",
            "reps": bootstrap["reps"],
            "reps_valid": bootstrap["reps_valid"],
            "reps_skipped": bootstrap["reps_skipped"],
            "block_size": bootstrap["block_size"],
            "n_frames": bootstrap["n_frames"],
            "sigma_g_pct": {dim: _round(sigma_g.get(dim), 2) for dim in DIMS},
            "median_units": {dim: _round(bootstrap["median_units"].get(dim), 4) for dim in DIMS},
            "note": ("zemin seviyesi (z=0) tüm tekrarlarda ana çözümden sabit alındı; "
                     "bootstrap sistematik (tek yönlü) eksiği ölçmez"),
        },
        "warnings": warnings,
        "files": dict(FILES),
    }

    payload = _jsonable(payload)
    if write:
        M.write_json(work / "estimate.json", payload)
        log(f"yazıldı: {work / 'estimate.json'}")
    return payload


def _print_summary(payload: Mapping[str, Any]) -> None:
    scale = payload.get("scale") or {}
    dims = payload.get("dims") or {}
    print(json.dumps({
        "ok": payload.get("ok"),
        "registered": payload.get("registered"),
        "total": payload.get("total"),
        "reproj_px": payload.get("reproj_px"),
        "m_per_unit": scale.get("m_per_unit"),
        "sigma_pct": scale.get("sigma_pct"),
        "consistent": scale.get("consistent"),
        "Q": scale.get("Q"),
        "dims": {dim: {"m": dims[dim].get("m"), "x95_pct": dims[dim].get("x95_pct"),
                       "lower_bound": dims[dim].get("lower_bound"),
                       "method": dims[dim].get("method"),
                       "sigma_g_pct": dims[dim].get("sigma_g_pct")} for dim in dims},
        "error_x95_pct": payload.get("error_x95_pct"),
        "calibrated": payload.get("calibrated"),
        "warnings": payload.get("warnings"),
    }, ensure_ascii=False, indent=1))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m recon.estimate",
        description="Ölçek (m/birim) + tahmini hata (X95, %) → estimate.json",
    )
    p.add_argument("--work", required=True, type=Path, help="iş klasörü (sparse/0, meta.json)")
    p.add_argument("--reps", type=int, default=BOOTSTRAP_REPS,
                   help=f"blok bootstrap tekrar sayısı (varsayılan {BOOTSTRAP_REPS}, tasarım eşiği "
                        f"{BOOTSTRAP_MIN_REPS})")
    p.add_argument("--seed", type=int, default=0, help="bootstrap tohumu")
    p.add_argument("--block-size", type=int, default=None,
                   help="blok uzunluğu (kare); boşsa sqrt(n) yuvarlanır")
    p.add_argument("--no-network", action="store_true", help="OSM sorgusunu kapat (çevrimdışı)")
    p.add_argument("--osm-radius", type=float, default=50.0, help="OSM arama yarıçapı (m)")
    p.add_argument("--osm-timeout", type=float, default=10.0, help="Overpass zaman aşımı (sn)")
    p.add_argument("--mask-vote", type=float, default=0.5, help="bina maskesi oy eşiği")
    p.add_argument("--corner-tol", type=float, default=CORNER_TOL_FACTOR,
                   help="köşe desteği eşiği (cephe çizgisi eşiğinin katı)")
    p.add_argument("--no-write", action="store_true", help="estimate.json yazma (deneme)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    work = args.work.resolve()
    if not (work / "sparse" / "0").is_dir():
        print(f"HATA: {work}/sparse/0 yok (önce recon.sfm çalışmalı)", file=sys.stderr)
        return 2
    payload = estimate(
        work,
        reps=args.reps,
        seed=args.seed,
        block_size=args.block_size,
        allow_network=not args.no_network,
        osm_radius_m=args.osm_radius,
        osm_timeout_s=args.osm_timeout,
        mask_vote=args.mask_vote,
        corner_tol_factor=args.corner_tol,
        write=not args.no_write,
    )
    _print_summary(payload)
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
