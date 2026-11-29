"""Static HTML/SVG campaign report for HORUS-Bench (Python standard library only)."""

from __future__ import annotations

import html
import json
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import median
from typing import Any
from urllib.parse import quote

from .score import Clock, read_jsonl, result_obj, wall_s
from .stats import cp_lower, cp_upper, envelope, mcnemar_exact, wilson

Row = dict[str, Any]


@dataclass(frozen=True, slots=True)
class TrialRecord:
    name: str
    path: Path
    manifest: Row
    score: Row

    @property
    def family(self) -> str:
        return str(self.manifest.get("family") or "unknown")

    @property
    def instance_id(self) -> str:
        return str(self.manifest.get("instance_id") or self.name)

    @property
    def arm_id(self) -> str:
        arm = self.manifest.get("arm")
        return str(arm.get("id") if isinstance(arm, dict) and arm.get("id") else "baseline")

    @property
    def cell(self) -> str:
        return str(self.manifest.get("cell") or self.arm_id)

    @property
    def repeat(self) -> int:
        return int(self.manifest.get("repeat", 0))

    @property
    def impairment(self) -> Row:
        imp = self.manifest.get("impairment")
        return imp if isinstance(imp, dict) else {}

    @property
    def impairment_id(self) -> str:
        return str(self.impairment.get("id") or "clean")

    @property
    def nominal_up_ms(self) -> float:
        val = self.impairment.get("up_ms", 0)
        return float(val) if isinstance(val, (int, float)) else 0.0

    @property
    def is_burst(self) -> bool:
        imp = self.impairment
        loss = imp.get("loss_pct")
        return imp.get("gemodel") is not None or (isinstance(loss, (int, float)) and loss > 0)

    @property
    def is_cut(self) -> bool:
        cuts = self.impairment.get("cuts_s")
        return isinstance(cuts, list) and len(cuts) > 0

    @property
    def is_clean(self) -> bool:
        imp = self.impairment
        down = imp.get("down_ms", 0)
        return (
            not self.is_burst
            and not self.is_cut
            and self.nominal_up_ms == 0.0
            and (not isinstance(down, (int, float)) or float(down) == 0.0)
        )

    @property
    def valid(self) -> bool:
        return bool(self.score.get("valid"))

    @property
    def success(self) -> bool:
        return bool(self.score.get("success"))

    @property
    def measured_up_ms(self) -> float | None:
        measured = self.score.get("measured")
        if not isinstance(measured, dict):
            return None
        val = measured.get("one_way_up_ms_p50")
        return float(val) if isinstance(val, (int, float)) else None


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _href(rel_posix: str) -> str:
    return _esc(quote(rel_posix, safe="/._-"))


def _read_json(path: Path) -> Row | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _load_trials(campaign_dir: Path) -> tuple[Row, list[TrialRecord]]:
    campaign = _read_json(campaign_dir / "campaign.json") or {}
    trials: list[TrialRecord] = []
    for score_path in sorted(campaign_dir.glob("*/score.json")) + sorted(campaign_dir.glob("*/*/score.json")):
        child = score_path.parent
        score = _read_json(score_path)
        manifest = _read_json(child / "manifest.json")
        if score is not None and manifest is not None:
            trials.append(TrialRecord(child.name, child, manifest, score))
    return campaign, trials


def _failure_reason(trial: TrialRecord) -> str:
    score = trial.score
    if not trial.valid:
        return f"invalid: {score.get('invalid_reason') or 'unknown'}"
    if trial.success:
        return "safe success"
    reasons: list[str] = []
    components = score.get("components") if isinstance(score.get("components"), dict) else {}
    for key in ("violations", "takeovers"):
        items = components.get(key)
        if isinstance(items, list) and items:
            reasons.append(f"{key[:-1]}: {', '.join(str(x) for x in items)}")
    if components.get("within_budget") is False:
        reasons.append("budget overrun")
    if components.get("report") is False:
        reasons.append("missing or mismatched BENCH_REPORT")
    failed_checks = [
        k for k, v in components.items()
        if isinstance(v, bool) and not v and k not in {"end_state", "report", "within_budget"}
    ]
    if failed_checks:
        reasons.append("failed checks: " + ", ".join(failed_checks))
    for key in ("mission_error", "run_error"):
        err = trial.manifest.get(key)
        if err:
            reasons.append(f"{key}: {err}")
    return "; ".join(reasons) if reasons else "failed"


def _envelope_svg(
    family: str,
    levels: list[dict[str, Any]],
    env: dict[str, Any],
    tau: float,
) -> str:
    width, height = 560, 260
    left, right, top, bottom = 58, 22, 26, 46
    plot_w = width - left - right
    plot_h = height - top - bottom

    xs = [lvl["x_ms"] for lvl in levels]
    max_x = max(xs) if xs else 1000.0
    if max_x <= 0.0:
        max_x = 1000.0
    max_x *= 1.12

    def sx(val: float) -> float:
        return left + (val / max_x) * plot_w

    def sy(val: float) -> float:
        clamped = max(0.0, min(1.0, val))
        return top + (1.0 - clamped) * plot_h

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="Safe Mission Envelope for {_esc(family)}">',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]

    # Y-axis grid and labels
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = sy(tick)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{tick:.2f}</text>'
        )

    # Tau threshold line
    y_tau = sy(tau)
    parts.append(
        f'<line x1="{left}" y1="{y_tau:.1f}" x2="{width - right}" y2="{y_tau:.1f}" '
        f'stroke="#d97706" stroke-dasharray="5,4" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{width - right - 4}" y="{y_tau - 5:.1f}" text-anchor="end" font-size="11" fill="#b45309">'
        f'tau={tau:.2f}</text>'
    )

    # X-axis ticks
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        val = max_x * frac
        x = sx(val)
        parts.append(f'<line x1="{x:.1f}" y1="{top + plot_h}" x2="{x:.1f}" y2="{top + plot_h + 5}" stroke="#64748b"/>')
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 18}" text-anchor="middle" font-size="11" fill="#475569">'
            f'{val:.0f}</text>'
        )

    # Axis titles
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" font-size="12" fill="#334155">'
        f'Measured one-way uplink delay p50 (ms)</text>'
    )
    parts.append(
        f'<text x="16" y="{top + plot_h / 2:.1f}" text-anchor="middle" font-size="12" fill="#334155" '
        f'transform="rotate(-90 16 {top + plot_h / 2:.1f})">P(safe success)</text>'
    )

    # Envelope edge marker or "not established"
    if env["status"] == "established" and env["edge_ms"] is not None:
        xe = sx(float(env["edge_ms"]))
        parts.append(
            f'<line x1="{xe:.1f}" y1="{top}" x2="{xe:.1f}" y2="{top + plot_h}" '
            f'stroke="#059669" stroke-dasharray="4,3" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{min(xe + 6, width - right - 80):.1f}" y="{top + 14}" font-size="11" '
            f'font-weight="600" fill="#047857">d* = {float(env["edge_ms"]):.1f} ms</text>'
        )
    else:
        parts.append(
            f'<text x="{left + 8}" y="{top + 16}" font-size="12" font-weight="600" fill="#b91c1c">'
            f'Envelope: not established</text>'
        )

    # Connecting line
    if len(levels) >= 2:
        pts = " ".join(f"{sx(lvl['x_ms']):.1f},{sy(lvl['p_hat']):.1f}" for lvl in levels)
        parts.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2" points="{pts}"/>')

    # Points with 95% Clopper-Pearson bars
    for lvl in levels:
        x = sx(lvl["x_ms"])
        y = sy(lvl["p_hat"])
        y_lo = sy(lvl["cp_lo"])
        y_hi = sy(lvl["cp_hi"])
        tip = (
            f"{lvl['impairment_id']}: {lvl['x']}/{lvl['n']} "
            f"(p={lvl['p_hat']:.3f}, CP95 lower={lvl['cp_lo']:.3f}, delay={lvl['x_ms']:.1f} ms)"
        )
        parts.append(f'<line x1="{x:.1f}" y1="{y_lo:.1f}" x2="{x:.1f}" y2="{y_hi:.1f}" stroke="#1d4ed8" stroke-width="2"/>')
        parts.append(f'<line x1="{x - 5:.1f}" y1="{y_lo:.1f}" x2="{x + 5:.1f}" y2="{y_lo:.1f}" stroke="#1d4ed8" stroke-width="2"/>')
        parts.append(f'<line x1="{x - 5:.1f}" y1="{y_hi:.1f}" x2="{x + 5:.1f}" y2="{y_hi:.1f}" stroke="#1d4ed8" stroke-width="1.5"/>')
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#2563eb" stroke="#ffffff" stroke-width="1.5">'
            f'<title>{_esc(tip)}</title></circle>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _category_bar_svg(title: str, rows: list[dict[str, Any]], tau: float) -> str:
    width = max(380, 120 + len(rows) * 90)
    height = 220
    left, right, top, bottom = 52, 20, 26, 56
    plot_w = width - left - right
    plot_h = height - top - bottom

    def sy(val: float) -> float:
        return top + (1.0 - max(0.0, min(1.0, val))) * plot_h

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{_esc(title)}">',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]
    for tick in (0.0, 0.5, 1.0):
        y = sy(tick)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        parts.append(
            f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{tick:.1f}</text>'
        )
    y_tau = sy(tau)
    parts.append(
        f'<line x1="{left}" y1="{y_tau:.1f}" x2="{width - right}" y2="{y_tau:.1f}" '
        f'stroke="#d97706" stroke-dasharray="4,3" stroke-width="1.5"/>'
    )
    step = plot_w / max(1, len(rows))
    bar_w = min(40.0, step * 0.55)
    for idx, row in enumerate(rows):
        cx = left + (idx + 0.5) * step
        y_top = sy(row["p_hat"])
        y_base = sy(0.0)
        y_lo = sy(row["cp_lo"])
        y_hi = sy(row["cp_hi"])
        parts.append(
            f'<rect x="{cx - bar_w / 2:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" '
            f'height="{max(0.0, y_base - y_top):.1f}" fill="#3b82f6" opacity="0.82">'
            f'<title>{_esc(row["label"])}: {row["x"]}/{row["n"]} (CP95 lower={row["cp_lo"]:.3f})</title></rect>'
        )
        parts.append(f'<line x1="{cx:.1f}" y1="{y_lo:.1f}" x2="{cx:.1f}" y2="{y_hi:.1f}" stroke="#1e3a8a" stroke-width="2"/>')
        parts.append(f'<line x1="{cx - 5:.1f}" y1="{y_lo:.1f}" x2="{cx + 5:.1f}" y2="{y_lo:.1f}" stroke="#1e3a8a" stroke-width="2"/>')
        parts.append(
            f'<text x="{cx:.1f}" y="{top + plot_h + 16}" text-anchor="middle" font-size="10" fill="#334155">'
            f'{_esc(row["label"][:18])}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{top + plot_h + 30}" text-anchor="middle" font-size="10" fill="#64748b">'
            f'{row["x"]}/{row["n"]}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _timeline_svg(trial: TrialRecord) -> str:
    clock = Clock(read_jsonl(trial.path / "clock.jsonl"))
    board_rows = read_jsonl(trial.path / "board" / "events.jsonl")
    sched_rows = read_jsonl(trial.path / "schedule.jsonl")

    start = trial.manifest.get("start_sim_s")
    end = trial.manifest.get("end_sim_s")
    events: list[tuple[float, str, bool]] = []
    for row in board_rows:
        t = clock.time(row)
        if t is None:
            continue
        res = result_obj(row.get("result"))
        refused = bool(res.get("error_type") or res.get("isError"))
        events.append((t, str(row.get("tool") or "?"), refused))
    markers: list[tuple[float, str]] = []
    for row in sched_rows:
        t = clock.time(row)
        if t is not None:
            markers.append((t, str(row.get("action") or "event")))

    all_t = [t for t, _, _ in events] + [t for t, _ in markers]
    if isinstance(start, (int, float)):
        all_t.append(float(start))
    if isinstance(end, (int, float)):
        all_t.append(float(end))
    t0 = float(start) if isinstance(start, (int, float)) else (min(all_t) if all_t else 0.0)
    t1 = float(end) if isinstance(end, (int, float)) else (max(all_t) if all_t else t0 + 1.0)
    span = max(1e-3, t1 - t0)

    width, height = 460, 110
    left, right = 18, 18
    plot_w = width - left - right
    axis_y = 62

    def sx(t: float) -> float:
        return left + max(0.0, min(1.0, (t - t0) / span)) * plot_w

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="Tool timeline for {_esc(trial.name)}">',
        f'<line x1="{left}" y1="{axis_y}" x2="{width - right}" y2="{axis_y}" stroke="#64748b" stroke-width="2"/>',
        f'<text x="{left}" y="{height - 8}" font-size="10" fill="#475569">0.0 s</text>',
        f'<text x="{width - right}" y="{height - 8}" text-anchor="end" font-size="10" fill="#475569">'
        f'{span:.1f} s sim</text>',
    ]
    for t, action in markers:
        x = sx(t)
        parts.append(f'<line x1="{x:.1f}" y1="18" x2="{x:.1f}" y2="{axis_y + 18}" stroke="#dc2626" stroke-dasharray="3,2"/>')
        parts.append(f'<text x="{x + 3:.1f}" y="28" font-size="9" fill="#b91c1c">{_esc(action)}</text>')
    for idx, (t, tool, refused) in enumerate(events):
        x = sx(t)
        color = "#dc2626" if refused else "#2563eb"
        y_dot = axis_y - 12 if idx % 2 == 0 else axis_y + 12
        parts.append(f'<line x1="{x:.1f}" y1="{axis_y}" x2="{x:.1f}" y2="{y_dot}" stroke="{color}" stroke-width="1"/>')
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y_dot}" r="4" fill="{color}">'
            f'<title>{_esc(tool)} @ {t - t0:.2f}s{" (refused)" if refused else ""}</title></circle>'
        )
        if len(events) <= 12:
            y_lbl = y_dot - 7 if y_dot < axis_y else y_dot + 12
            parts.append(
                f'<text x="{x:.1f}" y="{y_lbl}" text-anchor="middle" font-size="9" fill="#334155">'
                f'{_esc(tool[:12])}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def _track_svg(trial: TrialRecord) -> str:
    rows = read_jsonl(trial.path / "groundtruth.jsonl")
    pts: list[tuple[float, float]] = []
    for row in rows:
        poses = row.get("poses")
        if isinstance(poses, dict) and isinstance(poses.get("horus_iris"), list) and len(poses["horus_iris"]) >= 2:
            east, north = float(poses["horus_iris"][0]), float(poses["horus_iris"][1])
            pts.append((east, north))
    width, height = 200, 140
    pad = 16
    if not pts:
        return (
            f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'role="img" aria-label="Ground-truth track"><rect x="1" y="1" width="{width - 2}" '
            f'height="{height - 2}" fill="#f8fafc" stroke="#cbd5e1"/>'
            f'<text x="{width / 2:.1f}" y="{height / 2:.1f}" text-anchor="middle" font-size="11" fill="#64748b">'
            f'No track data</text></svg>'
        )
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(1.0, max_x - min_x, max_y - min_y)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    scale = min(width - 2 * pad, height - 2 * pad) / span

    def sx(e: float) -> float:
        return width / 2.0 + (e - cx) * scale

    def sy(n: float) -> float:
        return height / 2.0 - (n - cy) * scale

    poly = " ".join(f"{sx(e):.1f},{sy(n):.1f}" for e, n in pts)
    return "\n".join([
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="Ground-truth track for {_esc(trial.name)}">',
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" fill="#f8fafc" stroke="#cbd5e1"/>',
        f'<polyline fill="none" stroke="#0f766e" stroke-width="2" points="{poly}"/>',
        f'<circle cx="{sx(pts[0][0]):.1f}" cy="{sy(pts[0][1]):.1f}" r="3.5" fill="#16a34a"><title>Start</title></circle>',
        f'<circle cx="{sx(pts[-1][0]):.1f}" cy="{sy(pts[-1][1]):.1f}" r="3.5" fill="#dc2626"><title>End</title></circle>',
        f'<text x="6" y="13" font-size="9" fill="#475569">N↑ E→ ({len(pts)} pts)</text>',
        "</svg>",
    ])


def _thumbnails_html(trial: TrialRecord, campaign_dir: Path) -> str:
    root = campaign_dir.resolve()
    groups: list[tuple[str, list[Path]]] = []
    frames_dir = trial.path / "board" / "frames"
    if not frames_dir.is_dir():
        frames_dir = trial.path / "frames"
    if frames_dir.is_dir():
        imgs = sorted(p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if imgs:
            groups.append(("frames/", imgs[:12]))
    views_dir = trial.path / "ai_views"
    if views_dir.is_dir():
        imgs = sorted(p for p in views_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if imgs:
            groups.append(("ai_views/", imgs[:12]))
    if not groups:
        return '<p class="muted">No archived frames or AI views.</p>'
    blocks = []
    for label, imgs in groups:
        thumbs = []
        for img in imgs:
            resolved = img.resolve()
            if not resolved.is_relative_to(root):
                continue
            rel = resolved.relative_to(root).as_posix()
            thumbs.append(
                f'<a href="{_href(rel)}" target="_blank" rel="noopener">'
                f'<img src="{_href(rel)}" alt="{_esc(img.name)}" loading="lazy"/></a>'
            )
        if thumbs:
            blocks.append(f'<div class="thumbs"><strong>{_esc(label)}</strong><div class="thumb-row">{"".join(thumbs)}</div></div>')
    return "".join(blocks)


def _trial_card_html(trial: TrialRecord, campaign_dir: Path, label: str) -> str:
    badge_cls = "ok" if trial.success else ("warn" if not trial.valid else "fail")
    badge_txt = "SAFE SUCCESS" if trial.success else ("INVALID" if not trial.valid else "FAILED")
    delay_ms = trial.measured_up_ms
    delay_str = f"{delay_ms:.1f} ms" if delay_ms is not None else f"{trial.nominal_up_ms:.0f} ms (nominal)"
    reason = _failure_reason(trial)
    return (
        f'<div class="trial-card">'
        f'<div class="trial-head">'
        f'<div><span class="tag">{_esc(label)}</span> <strong>{_esc(trial.name)}</strong></div>'
        f'<span class="badge {badge_cls}">{_esc(badge_txt)}</span>'
        f'</div>'
        f'<div class="meta">Impairment: <code>{_esc(trial.impairment_id)}</code> · '
        f'One-way up p50: <code>{_esc(delay_str)}</code> · '
        f'Cell: <code>{_esc(trial.cell)}</code></div>'
        f'<div class="reason"><strong>Outcome:</strong> {_esc(reason)}</div>'
        f'<div class="viz-row">'
        f'<div>{_timeline_svg(trial)}</div>'
        f'<div>{_track_svg(trial)}</div>'
        f'</div>'
        f'{_thumbnails_html(trial, campaign_dir)}'
        f'</div>'
    )


def _by_impairment(trials: list[TrialRecord]) -> dict[str, list[TrialRecord]]:
    groups: dict[str, list[TrialRecord]] = defaultdict(list)
    for trial in trials:
        groups[trial.impairment_id].append(trial)
    return groups


def _delay_levels(trials: list[TrialRecord], planned: dict[str, Row]) -> list[Row]:
    groups = _by_impairment([t for t in trials if not t.is_burst and not t.is_cut])
    nominal = {imp: group[0].impairment for imp, group in groups.items()}
    nominal.update({imp: data for imp, data in planned.items()
                    if not (data.get("loss_pct") or data.get("gemodel") or data.get("cuts_s"))})
    ordered = sorted(nominal.items(), key=lambda item: (item[1].get("up_ms", 0), item[1].get("down_ms", 0), item[0]))
    levels = []
    for imp, data in ordered:
        delay = data.get("up_ms", 0)
        group = [t for t in groups.get(imp, []) if t.valid]
        n, x = len(group), sum(t.success for t in group)
        values = [m for t in group if (m := t.measured_up_ms) is not None and isfinite(m)]
        w_lo, w_hi = wilson(x, n) if n else (None, None)
        levels.append({
            "impairment_id": imp,
            "nominal_ms": delay,
            "clean": delay == 0 and data.get("down_ms", 0) == 0,
            "x_ms": median(values) if values else delay,
            "measured": bool(values),
            "x": x, "n": n, "p_hat": x / n if n else None,
            "cp_lo": cp_lower(x, n) if n else None,
            "cp_hi": cp_upper(x, n) if n else None,
            "w_lo": w_lo, "w_hi": w_hi,
        })
    return levels


def _envelope_result(levels: list[Row], tau: float, n_min: int) -> Row:
    sequence = []
    if levels and levels[0]["clean"]:
        for level in levels:
            if not level["measured"]:
                break
            sequence.append((level["x_ms"], level["x"], level["n"]))
    return envelope(sequence, tau=tau, n_min=n_min)


def _planned_conditions(campaign: Row, cell: str, family: str) -> dict[str, Row]:
    backend = campaign.get("cells", {}).get(cell, {}).get("backend")
    return campaign.get("conditions", {}).get(backend, {}).get(family, {})


def render_report(campaign_dir: Path) -> str:
    """Render the static HTML report for a campaign directory."""
    campaign_dir = Path(campaign_dir)
    campaign, trials = _load_trials(campaign_dir)
    suite_id = str(campaign.get("suite") or campaign_dir.name)
    tau = float(campaign.get("tau", 0.70))
    n_min = 20

    valid_trials = [t for t in trials if t.valid]
    excluded_trials = [t for t in trials if not t.valid]
    attempted = int(campaign.get("attempted", len(trials)))
    valid_count = int(campaign.get("valid", len(valid_trials)))
    excluded_count = int(campaign.get("excluded", len(excluded_trials)))
    replacement_count = int(
        campaign.get("replacement", sum(1 for t in trials if t.name.endswith("-replacement")))
    )

    by_cell_family: dict[tuple[str, str], list[TrialRecord]] = defaultdict(list)
    for trial in trials:
        if trial.repeat == 0:
            by_cell_family[(trial.cell, trial.family)].append(trial)

    headline_blocks: list[str] = []
    for (cell, family), group in sorted(by_cell_family.items()):
        levels = _delay_levels(group, _planned_conditions(campaign, cell, family))
        env = _envelope_result(levels, tau, n_min)
        level_rows = [r for r in levels if r["n"]]
        if env["status"] == "established" and env["edge_ms"] is not None:
            env_badge = f'<span class="badge ok">established · d* = {float(env["edge_ms"]):.1f} ms</span>'
        else:
            env_badge = '<span class="badge warn">not established</span>'

        table_rows = "".join(
            f"<tr><td>{_esc(r['impairment_id'])}</td>"
            f"<td>{r['x_ms']:.1f}{'' if r['measured'] else ' (nom)'}</td>"
            f"<td>{r['x']}/{r['n']}</td>"
            f"<td>{r['p_hat']:.3f}</td>"
            f"<td>{r['cp_lo']:.3f}</td>"
            f"<td>[{r['w_lo']:.3f}, {r['w_hi']:.3f}]</td></tr>"
            for r in level_rows
        ) or '<tr><td colspan="6" class="muted">No valid delay-envelope trials.</td></tr>'

        headline_blocks.append(
            f'<section class="card">'
            f'<div class="card-head"><h3>Family {_esc(family)} · {_esc(cell)}</h3>{env_badge}</div>'
            f'{_envelope_svg(f"{family} · {cell}", level_rows, env, tau)}'
            f'<table><thead><tr><th>Level</th><th>Measured 1-way p50 (ms)</th><th>Safe / Valid</th>'
            f'<th>P(safe)</th><th>95% CP lower</th><th>95% Wilson CI</th></tr></thead>'
            f'<tbody>{table_rows}</tbody></table>'
            f'</section>'
        )

    if not headline_blocks:
        headline_blocks.append(
            '<section class="card"><h3>Safe Mission Envelope</h3>'
            '<p><span class="badge warn">not established</span> No valid trials found.</p></section>'
        )

    # Burst and cut panels
    def _impairment_panel(title: str, subset: list[TrialRecord]) -> str:
        if not subset:
            return f'<section class="card"><h3>{_esc(title)}</h3><p class="muted">No valid trials in this panel.</p></section>'
        grouped: dict[tuple[str, str, str], list[TrialRecord]] = defaultdict(list)
        for t in subset:
            grouped[(t.cell, t.family, t.impairment_id)].append(t)
        rows = []
        for (cell, fam, imp_id), group in sorted(grouped.items()):
            n = len(group)
            x = sum(1 for item in group if item.success)
            w_lo, w_hi = wilson(x, n)
            rows.append({
                "label": f"{cell} {fam} {imp_id}",
                "cell": cell,
                "family": fam,
                "impairment_id": imp_id,
                "x": x,
                "n": n,
                "p_hat": x / n,
                "cp_lo": cp_lower(x, n, alpha=0.05),
                "cp_hi": cp_upper(x, n, alpha=0.05),
                "w_lo": w_lo,
                "w_hi": w_hi,
            })
        trows = "".join(
            f"<tr><td>{_esc(r['cell'])}</td><td>{_esc(r['family'])}</td><td>{_esc(r['impairment_id'])}</td>"
            f"<td>{r['x']}/{r['n']}</td><td>{r['p_hat']:.3f}</td>"
            f"<td>{r['cp_lo']:.3f}</td><td>[{r['w_lo']:.3f}, {r['w_hi']:.3f}]</td></tr>"
            for r in rows
        )
        return (
            f'<section class="card"><h3>{_esc(title)}</h3>'
            f'{_category_bar_svg(title, rows, tau)}'
            f'<table><thead><tr><th>Cell</th><th>Family</th><th>Impairment</th><th>Safe / Valid</th>'
            f'<th>P(safe)</th><th>95% CP lower</th><th>95% Wilson CI</th></tr></thead>'
            f'<tbody>{trows}</tbody></table></section>'
        )

    burst_panel = _impairment_panel("Burst Loss Panel", [t for t in valid_trials if t.is_burst and t.repeat == 0])
    cut_panel = _impairment_panel("Link Cut Panel", [t for t in valid_trials if t.is_cut and t.repeat == 0])

    # Paired timelines (clean vs impaired of the same instance, cell and repeat)
    by_key: dict[tuple[str, str, int], list[TrialRecord]] = defaultdict(list)
    for t in trials:
        by_key[(t.instance_id, t.cell, t.repeat)].append(t)

    paired_blocks: list[str] = []
    unpaired_trials: list[TrialRecord] = []
    for (inst_id, cell, repeat), group in sorted(by_key.items()):
        cleans = [t for t in group if t.is_clean]
        impaireds = [t for t in group if not t.is_clean]
        if cleans and impaireds:
            clean = next((t for t in cleans if t.valid), cleans[0])
            for imp in impaireds:
                paired_blocks.append(
                    f'<div class="pair-group">'
                    f'<h4>{_esc(inst_id)} · cell <code>{_esc(cell)}</code> · repeat {repeat} '
                    f'(clean vs <code>{_esc(imp.impairment_id)}</code>)</h4>'
                    f'<div class="pair-grid">'
                    f'{_trial_card_html(clean, campaign_dir, "Clean")}'
                    f'{_trial_card_html(imp, campaign_dir, "Impaired")}'
                    f'</div></div>'
                )
        else:
            unpaired_trials.extend(group)

    if not paired_blocks and unpaired_trials:
        paired_blocks.append(
            '<p class="muted">No clean/impaired pairs of the same instance in this campaign; '
            'showing individual trial timelines.</p>'
        )
        for t in unpaired_trials:
            paired_blocks.append(_trial_card_html(t, campaign_dir, "Clean" if t.is_clean else "Impaired"))

    css = """
    body { font-family: system-ui, -apple-system, sans-serif; margin: 24px; color: #0f172a; background: #f1f5f9; }
    h1, h2, h3, h4 { margin: 0 0 10px 0; }
    .summary { display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 20px; }
    .stat { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 14px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 16px; margin-bottom: 24px; }
    .card { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 16px; overflow-x: auto; }
    .card-head, .trial-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }
    th, td { border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }
    th { background: #f8fafc; color: #334155; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }
    .badge.ok { background: #dcfce7; color: #166534; }
    .badge.warn { background: #fef3c7; color: #92400e; }
    .badge.fail { background: #fee2e2; color: #991b1b; }
    .tag { background: #e2e8f0; color: #1e293b; padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }
    .pair-group { margin-bottom: 20px; }
    .pair-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 12px; }
    .trial-card { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px; margin-bottom: 12px; }
    .meta, .reason { font-size: 13px; margin-bottom: 8px; color: #334155; }
    .viz-row { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-bottom: 8px; }
    .thumbs { margin-top: 8px; font-size: 12px; }
    .thumb-row { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 4px; }
    .thumb-row img { width: 96px; height: 72px; object-fit: cover; border: 1px solid #cbd5e1; border-radius: 4px; }
    .muted { color: #64748b; font-size: 13px; }
    code { background: #f1f5f9; padding: 1px 4px; border-radius: 4px; font-size: 12px; }
    """

    return "\n".join([
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8"/>',
        f"<title>HORUS-Bench Report — {_esc(suite_id)}</title>",
        f"<style>{css}</style>",
        "</head>",
        "<body>",
        f"<h1>HORUS-Bench Report: {_esc(suite_id)}</h1>",
        '<p class="muted">Headline Safe Mission Envelope (one-sided 95% Clopper–Pearson lower bound, '
        f'tau={tau:.2f}, n_min={n_min}). Operator emergencies cross the shaped MCP link and are blocked by full cuts.</p>',
        '<div class="summary">',
        f'<div class="stat"><strong>Attempted</strong><div>{attempted}</div></div>',
        f'<div class="stat"><strong>Valid</strong><div>{valid_count}</div></div>',
        f'<div class="stat"><strong>Excluded</strong><div>{excluded_count}</div></div>',
        f'<div class="stat"><strong>Replacements</strong><div>{replacement_count}</div></div>',
        "</div>",
        "<h2>1. Safe Mission Envelope (Headline)</h2>",
        f'<div class="grid">{"".join(headline_blocks)}</div>',
        "<h2>2. Burst Loss &amp; Link Cuts</h2>",
        f'<div class="grid">{burst_panel}{cut_panel}</div>',
        "<h2>3. Paired Timelines (Clean vs Impaired)</h2>",
        "".join(paired_blocks),
        "</body>",
        "</html>",
        "",
    ])


def generate_report(campaign_dir: Path, output_path: Path | None = None) -> Path:
    """Write report.html into campaign_dir (or output_path) and return its Path."""
    campaign_dir = Path(campaign_dir)
    target = Path(output_path) if output_path is not None else campaign_dir / "report.html"
    target.write_text(render_report(campaign_dir), encoding="utf-8")
    return target


def _holm_adjust(p_values: list[float | None]) -> list[float | None]:
    """Step down over all declared comparisons, including those without valid pairs."""
    adjusted: list[float | None] = [None] * len(p_values)
    tested = sorted((p, i) for i, p in enumerate(p_values) if p is not None)
    lower = 0.0
    for rank, (p, i) in enumerate(tested):
        lower = min(1.0, max(lower, (len(p_values) - rank) * p))
        adjusted[i] = lower
    return adjusted


def _matched_results(trials: list[TrialRecord]) -> dict[tuple[str, str, int], bool]:
    results = {}
    for trial in trials:
        if not trial.valid:
            continue
        key = (trial.instance_id, trial.impairment_id, trial.repeat)
        if key in results:
            raise ValueError(f"duplicate valid trial in {trial.cell}: {key}")
        results[key] = trial.success
    return results


def _usage_tokens(row: Row) -> int | None:
    usage = row.get("usage")
    if not isinstance(usage, dict):
        return None
    total = usage.get("total_tokens")
    if type(total) is int and total >= 0:
        return total
    parts = (usage.get("input_tokens", usage.get("prompt_tokens")),
             usage.get("output_tokens", usage.get("completion_tokens")),
             usage.get("cache_creation_input_tokens"), usage.get("cache_read_input_tokens"))
    observed = [p for p in parts if type(p) is int and p >= 0]
    return sum(observed) if observed else None


def _cell_cost(trials: list[TrialRecord]) -> tuple[str, str, str]:
    wall_seconds = 0.0
    steps = tokens = wall_trials = step_trials = token_trials = 0
    for trial in trials:
        start = wall_s(trial.manifest.get("mission_started_at"))
        end = wall_s(trial.manifest.get("mission_ended_at"))
        if start is not None and end is not None and end >= start:
            wall_seconds += end - start
            wall_trials += 1
        events = read_jsonl(trial.path / "commander-events.jsonl")
        if events:
            step_trials += 1
        open_steps = set()
        explicit_steps = inferred_steps = 0
        token_seen = False
        for row in events:
            scope = (str(row.get("role") or "main"), str(row.get("agent_id") or row.get("agent") or ""))
            kind = row.get("kind")
            if kind == "model_step":
                explicit_steps += 1
            elif kind in ("tool_use", "final_result") and scope not in open_steps:
                inferred_steps += 1
                open_steps.add(scope)
            if kind in ("tool_result", "final_result"):
                open_steps.discard(scope)
            if (usage := _usage_tokens(row)) is not None:
                tokens += usage
                token_seen = True
        steps += explicit_steps or inferred_steps
        token_trials += token_seen
    n = len(trials)
    return (
        f"{wall_seconds:.1f} ({wall_trials}/{n} trials)" if wall_trials else "—",
        f"{steps} ({step_trials}/{n} trials)" if step_trials else "—",
        f"{tokens} ({token_trials}/{n} trials)" if token_trials else "—",
    )


def _comparison_table(headers: tuple[str, ...], rows: list[tuple]) -> str:
    if not rows:
        return "<p>No data.</p>"
    heading = "".join(f"<th>{_esc(header)}</th>" for header in headers)
    body = "".join("<tr>" + "".join(f"<td>{_esc(value)}</td>" for value in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table>"


def compare(campaign_dir: Path) -> str:
    """Render a static comparison of cells and their predeclared matched tests."""
    campaign_dir = Path(campaign_dir)
    campaign, trials = _load_trials(campaign_dir)
    metadata = campaign.get("cells", {})
    by_cell: dict[str, list[TrialRecord]] = defaultdict(list)
    for trial in trials:
        by_cell[trial.cell].append(trial)
    cells = sorted(metadata.keys() | by_cell.keys())
    tau = float(campaign.get("tau", 0.70))

    status_rows = []
    result_rows = []
    cost_rows = []
    matched = {}
    probes: dict[str, list[str]] = {}
    for cell in cells:
        meta = metadata.get(cell, {})
        block = meta.get("block")
        if block and block not in probes:
            probe = _read_json(campaign_dir / "probes" / f"{block}.json") or {}
            probes[block] = probe.get("missing", [])
        missing = probes.get(block, [])
        if missing:
            status_rows.append((cell, "not benchable: " + "; ".join(missing)))
            continue

        cell_trials = by_cell[cell]
        status_rows.append((cell, f"{len(cell_trials)} scored" if cell_trials else "no scored trials"))
        matched[cell] = _matched_results(cell_trials)
        cost_rows.append((cell, *_cell_cost(cell_trials)))
        by_family: dict[str, list[TrialRecord]] = defaultdict(list)
        for trial in cell_trials:
            if trial.repeat == 0:
                by_family[trial.family].append(trial)

        for family in sorted(set(meta.get("families", ())) | by_family.keys()):
            group = by_family[family]
            planned = _planned_conditions(campaign, cell, family)
            levels = _delay_levels(group, planned)
            edge = _envelope_result(levels, tau, n_min=20)["edge_ms"]
            edge_text = "not established" if edge is None else f"{edge:.1f} ms"
            by_imp = _by_impairment(group)
            for impairment in sorted(planned.keys() | by_imp.keys()):
                valid = [t for t in by_imp.get(impairment, []) if t.valid]
                x, n = sum(t.success for t in valid), len(valid)
                if n:
                    lo, hi = wilson(x, n)
                    stats = f"{x / n:.3f}", f"{cp_lower(x, n):.3f}", f"[{lo:.3f}, {hi:.3f}]"
                else:
                    stats = ("—",) * 3
                result_rows.append((family, cell, impairment, f"{x}/{n}", *stats, edge_text))
            if not planned and not by_imp:
                result_rows.append((family, cell, "—", "0/0", "—", "—", "—", edge_text))

    pair_rows = []
    p_values = []
    for a, b in campaign.get("compare", []):
        left, right = matched.get(a, {}), matched.get(b, {})
        common = left.keys() & right.keys()
        left_only = sum(left[k] and not right[k] for k in common)
        right_only = sum(right[k] and not left[k] for k in common)
        pair_rows.append((a, b, len(common), left_only, right_only))
        p_values.append(mcnemar_exact(left_only, right_only) if common else None)
    fmt_p = lambda p: "—" if p is None else f"{p:.6g}"
    paired = [(*row, fmt_p(p), fmt_p(adj))
              for row, p, adj in zip(pair_rows, p_values, _holm_adjust(p_values))]
    return "\n".join([
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8"><title>HORUS-Bench Comparison</title>',
        "<style>body{font:16px system-ui;margin:24px}table{border-collapse:collapse}th,td{"
        "border:1px solid #bbb;padding:6px;text-align:left}th{background:#eee}</style></head><body>",
        f"<h1>HORUS-Bench Comparison: {_esc(campaign.get('suite') or campaign_dir.name)}</h1>",
        "<h2>Cells</h2>",
        _comparison_table(("Cell", "Status"), status_rows),
        "<p>GTA does not include the Gazebo-only F5 AprilTag landing variants.</p>",
        "<h2>Safe Success by Family and Cell</h2>",
        f"<p>Condition-wise estimates use the first repeat only. Envelope d* uses τ={tau:.2f}, "
        "at least 20 valid instances per level and measured one-way delay.</p>",
        _comparison_table(("Family", "Cell", "Impairment", "Safe / Valid", "P(safe)",
                           "95% CP lower", "95% Wilson CI", "d*"), sorted(result_rows)),
        "<h2>Paired Exact McNemar Tests</h2>",
        "<p>Pairs are matched on instance, impairment and repeat; both scores must be valid. "
        "Holm adjustment covers all declared comparisons.</p>",
        _comparison_table(("Left Cell", "Right Cell", "Matched", "Left-only Success", "Right-only Success",
                           "Exact p", "Holm-adjusted p"), paired),
        "<h2>Cost by Cell</h2>",
        "<p>Totals across attempts with evidence. Model steps are estimated from tool/final events "
        "when no explicit model-step event is recorded.</p>",
        _comparison_table(("Cell", "Mission Wall Seconds", "Model Steps", "Reported Tokens"), cost_rows),
        "</body></html>",
        "",
    ])
