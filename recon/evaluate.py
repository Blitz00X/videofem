"""recon.evaluate — bağımsız kontrol ölçüleri ve isabet raporu (A4).

PLAN.md §5 A4: ``--check "<ad>:<kare>:<x>,<y>|<kare>:<x>,<y>=<metre>"`` (veya
``--check-3d "i,j=<metre>"``) ile verilen **bağımsız** gerçek ölçülere karşı
mutlak (cm) ve göreli (%) hata hesaplanır; OSM köşe sapması, izdüşüm hatası ve
ölçek belirsizliği raporlanır. Çıktı: ``report.json`` + ``REPORT.md`` (Türkçe).

Kural (PLAN §2): **ölçeği veren ölçü kontrol olarak kullanılamaz.** Ölçek
kaynaklarının imzası ``scale.json`` içinde saklanır; aynı ölçü ya da aynı adla
verilen kontrol reddedilir ve komut sıfırdan farklı kodla çıkar.

Ölçülemeyen nicelik ``null`` ve "ölçülmedi" olarak yazılır; uydurma sayı yok.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recon import metric  # noqa: E402

__all__ = ["build_arg_parser", "evaluate", "main", "render_markdown"]

_EXIT_OK = 0
_EXIT_SCALE_MISSING = 3
_EXIT_CHECK_REJECTED = 4


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m recon.evaluate",
        description=(
            "A4: bağımsız kontrol ölçülerine karşı mutlak (cm) ve göreli (%) hata "
            "raporu üretir. Ölçeği veren ölçü kontrol olarak reddedilir."
        ),
    )
    parser.add_argument("--work", required=True, help="iş klasörü (recon.metric çalışmış olmalı)")
    parser.add_argument("--sparse", default=None, help="model klasörü (varsayılan: scale.json/params)")
    parser.add_argument(
        "--check",
        action="append",
        default=[],
        metavar="SPEC",
        help="kontrol ölçüsü: '<ad>:<kare>:<x>,<y>[;<kare>:<x>,<y>]|<kare>:<x>,<y>=<metre>'",
    )
    parser.add_argument(
        "--check-3d",
        action="append",
        default=[],
        metavar="I,J=M",
        help="3B nokta çiftiyle kontrol: '[<ad>:]<i>,<j>=<metre>'",
    )
    parser.add_argument("--pixel-sigma", type=float, default=None, help="işaretleme σ (px), varsayılan scale.json'dan")
    parser.add_argument("--snap-px", type=float, default=None, help="ışın oturtma yarıçapı (px)")
    parser.add_argument("--json", action="store_true", help="report.json özetini stdout'a yaz")
    parser.add_argument("--quiet", action="store_true", help="özet satırlarını yazma")
    return parser


def _load_scale(work: Path) -> dict[str, Any]:
    path = work / "scale.json"
    if not path.exists():
        raise metric.MetricError(
            f"{path} yok: önce 'python -m recon.metric --work {work}' çalışmalı"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise metric.MetricError(f"{path}: okunamadı ({exc})") from exc
    if not isinstance(payload, dict) or "m_per_unit" not in payload:
        raise metric.MetricError(f"{path}: 'm_per_unit' alanı yok")
    return payload


def _used_signatures(scale: Mapping[str, Any]) -> dict[str, str]:
    """Ölçeğe katılan kaynakların imzası → adı."""

    used: dict[str, str] = {}
    for source in scale.get("sources", []) or []:
        if not isinstance(source, Mapping):
            continue
        if not source.get("used"):
            continue
        signature = source.get("signature")
        if signature:
            used[str(signature)] = str(source.get("name"))
    primary = scale.get("primary") or {}
    if isinstance(primary, Mapping) and primary.get("signature"):
        used.setdefault(str(primary["signature"]), str(primary.get("name")))
    return used


def _used_names(scale: Mapping[str, Any]) -> dict[str, str]:
    names: dict[str, str] = {}
    for source in scale.get("sources", []) or []:
        if not isinstance(source, Mapping):
            continue
        if not source.get("used"):
            continue
        name = source.get("name")
        if name:
            names[str(name)] = str(source.get("kind"))
    return names


def reject_scale_check(
    checks: Sequence[metric.KnownSpec | metric.Known3DSpec],
    scale: Mapping[str, Any],
) -> list[str]:
    """Ölçeği veren ölçülerin kontrol olarak verilmesini yakalar (PLAN §2)."""

    signatures = _used_signatures(scale)
    names = _used_names(scale)
    problems: list[str] = []
    for check in checks:
        if check.signature in signatures:
            problems.append(
                f"'{check.name}' kontrolü ölçeği veren '{signatures[check.signature]}' ölçüsünün "
                "aynısı (aynı gözlemler). Ölçeği veren ölçü kontrol olamaz."
            )
            continue
        if check.name in names:
            problems.append(
                f"'{check.name}' kontrolü ölçek kaynağı adıyla çakışıyor "
                f"(kaynak türü: {names[check.name]}). Ölçeği veren ölçü kontrol olamaz."
            )
    return problems


def _params(scale: Mapping[str, Any], args: argparse.Namespace) -> dict[str, float]:
    stored = scale.get("params") or {}
    if not isinstance(stored, Mapping):
        stored = {}

    def pick(name: str, default: float, override: float | None) -> float:
        if override is not None:
            return float(override)
        value = stored.get(name)
        return float(value) if isinstance(value, (int, float)) else float(default)

    return {
        "pixel_sigma_px": pick("pixel_sigma_px", metric._DEFAULT_PIXEL_SIGMA_PX, args.pixel_sigma),
        "snap_px": pick("snap_px", metric._DEFAULT_SNAP_PX, args.snap_px),
        "min_angle_deg": pick("min_angle_deg", metric._MIN_TRIANGLE_ANGLE_DEG, None),
        "known_sigma_m": pick("known_sigma_m", metric._DEFAULT_KNOWN_SIGMA_M, None),
        "point_sigma_m": pick("point_sigma_m", metric._DEFAULT_POINT_SIGMA_M, None),
    }


def _sfm_report(work: Path) -> dict[str, Any] | None:
    path = work / "sfm_report.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def evaluate(
    work: Path,
    checks: Sequence[metric.KnownSpec | metric.Known3DSpec],
    *,
    params: Mapping[str, float],
    sparse: str | Path | None = None,
) -> dict[str, Any]:
    """Kontrol ölçülerini ölçüp isabet raporunu kurar (dosya yazmaz)."""

    scale_payload = _load_scale(work)
    stored_sparse = sparse or (scale_payload.get("params") or {}).get("sparse") or "sparse/0"
    model = metric.load_sparse_model(Path(work) / str(stored_sparse))

    m_per_unit = float(scale_payload["m_per_unit"])
    sigma_pct = scale_payload.get("sigma_pct")
    warnings: list[str] = []

    results: list[dict[str, Any]] = []
    for check in checks:
        try:
            measured = metric.measure_segment(
                model,
                check,
                pixel_sigma_px=float(params["pixel_sigma_px"]),
                snap_px=float(params["snap_px"]),
                known_sigma_m=float(params["known_sigma_m"]),
                point_sigma_m=float(params["point_sigma_m"]),
                min_angle_deg=float(params["min_angle_deg"]),
            )
        except metric.MetricError as exc:
            results.append(
                {
                    "name": check.name,
                    "kind": check.kind,
                    "signature": check.signature,
                    "raw": check.raw,
                    "true_m": float(check.metres),
                    "observed_m": None,
                    "error": str(exc),
                }
            )
            warnings.append(f"kontrol '{check.name}' ölçülemedi: {exc}")
            continue

        observed = float(measured["model_length"]) * m_per_unit
        error = observed - float(check.metres)
        results.append(
            {
                "name": check.name,
                "kind": check.kind,
                "signature": check.signature,
                "raw": check.raw,
                "true_m": float(check.metres),
                "observed_m": observed,
                "model_length": float(measured["model_length"]),
                "error_m": error,
                "error_cm": 100.0 * error,
                "error_pct": 100.0 * error / float(check.metres),
                "sigma_pct": measured["sigma_pct"],
                "endpoints": measured["endpoints"],
                "m_per_unit_check": float(measured["m_per_unit"]),
            }
        )

    measured_ok = [
        item for item in results if item.get("observed_m") is not None and item.get("error_pct") is not None
    ]
    summary: dict[str, Any] = {
        "n_checks": len(checks),
        "n_measured": len(measured_ok),
        "n_failed": len(checks) - len(measured_ok),
        "mean_abs_error_cm": None,
        "rms_error_pct": None,
        "max_abs_error_pct": None,
        "worst": None,
    }
    if measured_ok:
        abs_cm = np.array([abs(float(item["error_cm"])) for item in measured_ok])
        pct = np.array([float(item["error_pct"]) for item in measured_ok])
        worst_index = int(np.argmax(np.abs(pct)))
        summary.update(
            {
                "mean_abs_error_cm": float(abs_cm.mean()),
                "rms_error_pct": float(math.sqrt(np.mean(pct**2))),
                "max_abs_error_pct": float(abs(pct[worst_index])),
                "worst": measured_ok[worst_index]["name"],
            }
        )

    sfm = _sfm_report(work)
    model_info: dict[str, Any] = {
        "n_registered_images": len(model.views),
        "n_points": int(model.points.shape[0]),
        "source": model.source,
        "mean_reproj_px": None,
        "registered_ratio": None,
    }
    if sfm is not None:
        model_info["mean_reproj_px"] = sfm.get("mean_reproj_px")
        registered = sfm.get("registered")
        total = sfm.get("total")
        if isinstance(registered, (int, float)) and isinstance(total, (int, float)) and total:
            model_info["registered_ratio"] = float(registered) / float(total)
        model_info["n_points"] = int(sfm.get("points", model_info["n_points"]) or model_info["n_points"])

    osm_block = scale_payload.get("osm")
    osm_summary: dict[str, Any] | None = None
    if isinstance(osm_block, Mapping) and isinstance(osm_block.get("detail"), Mapping):
        detail = osm_block["detail"]
        osm_summary = {
            "signature": osm_block.get("signature"),
            "used_for_scale": bool(osm_block.get("used_for_scale")),
            "footprint": detail.get("footprint"),
            "aspect_mismatch_pct": detail.get("aspect_mismatch_pct"),
            "iou": detail.get("iou"),
            "corner_deviation_m": detail.get("corner_deviation_m"),
            "residual_pct": detail.get("residual_pct"),
        }

    scale_summary = {
        "m_per_unit": m_per_unit,
        "sigma_pct": None if sigma_pct is None else float(sigma_pct),
        "method": scale_payload.get("method"),
        "primary": scale_payload.get("primary"),
        "sources": [
            {
                "name": item.get("name"),
                "kind": item.get("kind"),
                "value": item.get("value"),
                "sigma_pct": item.get("sigma_pct"),
                "used": item.get("used"),
                "role": item.get("role"),
                "difference_pct": item.get("difference_pct"),
                "error": item.get("error"),
            }
            for item in (scale_payload.get("sources") or [])
            if isinstance(item, Mapping)
        ],
    }

    report = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "work": str(work),
        "scale": scale_summary,
        "model": model_info,
        "gravity": {
            "up": scale_payload.get("gravity"),
            "detail": scale_payload.get("gravity_detail"),
        },
        "checks": results,
        "summary": summary,
        "osm": osm_summary,
        "rejected_scale_checks": [],
        "warnings": warnings,
    }
    return report


def _format(value: Any, pattern: str = "{:.2f}") -> str:
    if value is None:
        return "ölçülmedi"
    if isinstance(value, bool):
        return "evet" if value else "hayır"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    try:
        return pattern.format(float(value))
    except (TypeError, ValueError):
        return str(value)


def render_markdown(report: Mapping[str, Any]) -> str:
    """İsabet raporunu Türkçe Markdown olarak yazar."""

    scale = report.get("scale") or {}
    model = report.get("model") or {}
    summary = report.get("summary") or {}
    lines: list[str] = []
    lines.append("# videoFEM recon — isabet raporu")
    lines.append("")
    lines.append(f"Üretim: {report.get('generated_at')} · İş klasörü: `{report.get('work')}`")
    lines.append("")
    lines.append("## Ölçek")
    lines.append("")
    lines.append(f"- m/birim: **{_format(scale.get('m_per_unit'), '{:.6g}')}**")
    lines.append(
        f"- yöntem: `{scale.get('method')}` · belirsizlik: ±%{_format(scale.get('sigma_pct'))}"
        if scale.get("sigma_pct") is not None
        else f"- yöntem: `{scale.get('method')}` · belirsizlik: **ölçülmedi**"
    )
    lines.append("")
    lines.append("| Kaynak | Tür | Değer (m/birim) | σ % | Kullanıldı | Rol | Fark % |")
    lines.append("|---|---|---|---|---|---|---|")
    for source in scale.get("sources", []) or []:
        lines.append(
            "| {name} | {kind} | {value} | {sigma} | {used} | {role} | {diff} |".format(
                name=source.get("name"),
                kind=source.get("kind"),
                value=_format(source.get("value"), "{:.6g}"),
                sigma=_format(source.get("sigma_pct")),
                used=_format(bool(source.get("used"))),
                role=source.get("role") or "-",
                diff=_format(source.get("difference_pct")),
            )
        )
    failed = [item for item in scale.get("sources", []) or [] if item.get("error")]
    if failed:
        lines.append("")
        lines.append("Kurulamayan kaynaklar (gizlenmedi):")
        for item in failed:
            lines.append(f"- `{item.get('kind')}` / {item.get('name')}: {item.get('error')}")
    lines.append("")
    lines.append("## Kontrol ölçüleri")
    lines.append("")
    checks = report.get("checks") or []
    if not checks:
        lines.append("Kontrol ölçüsü verilmedi; **isabet ölçülmedi**.")
    else:
        lines.append("| Kontrol | Tür | Gerçek (m) | Ölçülen (m) | Hata (cm) | Hata % |")
        lines.append("|---|---|---|---|---|---|")
        for item in checks:
            lines.append(
                "| {name} | {kind} | {true} | {obs} | {cm} | {pct} |".format(
                    name=item.get("name"),
                    kind=item.get("kind"),
                    true=_format(item.get("true_m")),
                    obs=_format(item.get("observed_m")),
                    cm=_format(item.get("error_cm")),
                    pct=_format(item.get("error_pct")),
                )
            )
            if item.get("error"):
                lines.append(f"  ({item.get('name')} ölçülemedi: {item.get('error')})")
        lines.append("")
        lines.append(
            "- Ölçülen kontrol sayısı: {n} / {total}".format(
                n=_format(summary.get("n_measured")), total=_format(summary.get("n_checks"))
            )
        )
        lines.append(f"- Ortalama mutlak hata: {_format(summary.get('mean_abs_error_cm'))} cm")
        lines.append(f"- RMS göreli hata: %{_format(summary.get('rms_error_pct'))}")
        lines.append(
            f"- En büyük mutlak göreli hata: %{_format(summary.get('max_abs_error_pct'))} "
            f"({summary.get('worst') or '-'})"
        )
    lines.append("")
    lines.append("## Model")
    lines.append("")
    lines.append(
        f"- Kayıtlı kare: {_format(model.get('n_registered_images'))} "
        f"(orand: {_format(model.get('registered_ratio'), '{:.3f}')})"
    )
    lines.append(f"- Seyrek nokta: {_format(model.get('n_points'))}")
    lines.append(f"- Ortalama izdüşüm hatası: {_format(model.get('mean_reproj_px'), '{:.3f}')} px")
    lines.append(f"- Model kaynağı: `{model.get('source')}`")
    lines.append("")
    osm = report.get("osm")
    lines.append("## OSM karşılaştırması")
    lines.append("")
    if not osm:
        lines.append("OSM ayak izi kullanılmadı; köşe sapması **ölçülmedi**.")
    else:
        footprint = osm.get("footprint") or {}
        lines.append(
            f"- Ayak izi: `{osm.get('signature')}` "
            f"({_format(footprint.get('short_side_m'))} × {_format(footprint.get('long_side_m'))} m)"
        )
        lines.append(f"- Ölçekte kullanıldı: {_format(bool(osm.get('used_for_scale')))}")
        lines.append(f"- Kenar oranı uyuşmazlığı: %{_format(osm.get('aspect_mismatch_pct'))}")
        lines.append(f"- Poligon örtüşmesi (IoU): {_format(osm.get('iou'), '{:.3f}')}")
        deviation = osm.get("corner_deviation_m") or {}
        lines.append(
            f"- Köşe sapması: ortalama {_format(deviation.get('mean_m'), '{:.3f}')} m, "
            f"en büyük {_format(deviation.get('max_m'), '{:.3f}')} m "
            "(poligon içi 0 sayılır; oturtma bu poligona yapıldığı için alt sınır niteliğindedir)"
        )
    lines.append("")
    lines.append("## Notlar")
    lines.append("")
    lines.append(
        "- Ölçeği veren ölçü kontrol olarak kullanılamaz; bu kural kodda zorlanır "
        "(`recon.evaluate` aynı gözlemleri reddeder)."
    )
    lines.append("- Ölçülmeyen nicelikler 'ölçülmedi' yazılır; uydurma sayı üretilmez.")
    warnings = report.get("warnings") or []
    if warnings:
        lines.append("")
        lines.append("Uyarılar:")
        for warning in warnings:
            lines.append(f"- {warning}")
    rejected = report.get("rejected_scale_checks") or []
    if rejected:
        lines.append("")
        lines.append("Reddedilen kontroller:")
        for item in rejected:
            lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    work = Path(args.work).expanduser().resolve()

    checks: list[metric.KnownSpec | metric.Known3DSpec] = []
    try:
        for text in args.check:
            checks.append(metric.parse_known_spec(text))
        for text in args.check_3d:
            checks.append(metric.parse_known_3d(text))
    except metric.MetricError as exc:
        print(f"recon.evaluate: {exc}", file=sys.stderr)
        return 2

    try:
        scale_payload = _load_scale(work)
    except metric.MetricError as exc:
        print(f"recon.evaluate: {exc}", file=sys.stderr)
        return _EXIT_SCALE_MISSING

    problems = reject_scale_check(checks, scale_payload)
    if problems:
        for problem in problems:
            print(f"recon.evaluate: REDDEDİLDİ — {problem}", file=sys.stderr)
        return _EXIT_CHECK_REJECTED

    params = _params(scale_payload, args)
    try:
        report = evaluate(work, checks, params=params, sparse=args.sparse)
    except metric.MetricError as exc:
        print(f"recon.evaluate: {exc}", file=sys.stderr)
        return _EXIT_SCALE_MISSING

    report["rejected_scale_checks"] = []
    (work / "report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    (work / "REPORT.md").write_text(render_markdown(report), encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=1, ensure_ascii=False))
        return _EXIT_OK
    if not args.quiet:
        summary = report["summary"]
        print(
            f"ölçek {report['scale']['m_per_unit']:.6g} m/birim "
            f"({report['scale']['method']}), kontrol {summary['n_measured']}/{summary['n_checks']}"
        )
        if summary["n_measured"]:
            print(
                f"ortalama mutlak hata {summary['mean_abs_error_cm']:.2f} cm, "
                f"RMS %{summary['rms_error_pct']:.2f}, en büyük %{summary['max_abs_error_pct']:.2f}"
            )
        else:
            print("kontrol ölçüsü ölçülmedi; isabet raporlanmadı")
        print(f"yazıldı: {work / 'report.json'} ve {work / 'REPORT.md'}")
        for warning in report["warnings"]:
            print(f"uyarı: {warning}")
    return _EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
