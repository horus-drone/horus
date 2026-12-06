"""One-page human-only objective paper generator (Markdown + printable HTML with SVG map)."""

from __future__ import annotations

import html
import math
from pathlib import Path

from .schema import ObjectiveSpec, PlacedActorRecord, SeededMission


def _motion_label(motion: str) -> str:
    if motion in ("route", "wander"):
        return f"dynamic ({motion})"
    return f"static ({motion})"


def _env_summary(seeded: SeededMission) -> str:
    env = seeded.mission.environment
    weather = env.weather or "game default"
    hour = f"{env.hour:02d}:00" if env.hour is not None else "game default"
    frozen = " (clock frozen)" if env.freeze_time and env.hour is not None else ""
    return f"weather: {weather}, time: {hour}{frozen}, ambient: {env.ambient}"


def _timing_summary(seeded: SeededMission) -> str:
    t = seeded.mission.timing
    if t.timed and t.budget_sim_s is not None:
        return f"timed ({t.budget_sim_s:g} s sim budget; unfound objectives count as missed when time expires)"
    return "untimed (runs until the drone says done)"


def render_map_ascii(seeded: SeededMission, *, width: int = 33, height: int = 17) -> str:
    """Small text map of home (H), objectives (1..9/O), and look-alikes (x) in local N/E."""
    radius = max(seeded.mission.place.radius_m, 20.0)
    grid = [[" " for _ in range(width)] for _ in range(height)]
    cx, cy = width // 2, height // 2

    # Draw subtle axes.
    for x in range(width):
        grid[cy][x] = "-"
    for y in range(height):
        grid[y][cx] = "|"
    grid[cy][cx] = "H"

    def to_cell(north_m: float, east_m: float) -> tuple[int, int]:
        gx = int(round(cx + (east_m / radius) * (width // 2 - 1)))
        gy = int(round(cy - (north_m / radius) * (height // 2 - 1)))
        return max(0, min(width - 1, gx)), max(0, min(height - 1, gy))

    for la in seeded.look_alikes:
        x, y = to_cell(la.north_m, la.east_m)
        if grid[y][x] in (" ", "-", "|"):
            grid[y][x] = "x"

    for idx, obj in enumerate(seeded.objectives, 1):
        x, y = to_cell(obj.north_m, obj.east_m)
        grid[y][x] = str(idx) if idx <= 9 else "O"

    border = "+" + "-" * width + "+"
    lines = [
        f"North (+{radius:g} m)",
        border,
        *("|" + "".join(row) + "|" for row in grid),
        border,
        "Legend: H = Home, 1..9 = Objectives, x = Look-alikes",
    ]
    return "\n".join(lines)


def render_map_svg(seeded: SeededMission, *, size: int = 440) -> str:
    """Self-contained SVG tactical map of the seeded mission area."""
    pad = 44.0
    radius = max(seeded.mission.place.radius_m, 20.0)
    # Expand view slightly if any route waypoint reaches near boundary.
    max_extent = radius
    for actor in seeded.all_actors:
        max_extent = max(max_extent, abs(actor.north_m) + 8.0, abs(actor.east_m) + 8.0)
        for wn, we in actor.route:
            max_extent = max(max_extent, abs(wn) + 8.0, abs(we) + 8.0)

    usable = size - 2.0 * pad
    scale = usable / (2.0 * max_extent)
    cx = size / 2.0
    cy = size / 2.0

    def pt(north_m: float, east_m: float) -> tuple[float, float]:
        return cx + east_m * scale, cy - north_m * scale

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'width="{size}" height="{size}" role="img" aria-label="Mission map">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
    ]

    # Grid lines and search radius circle.
    step = 25.0 if max_extent <= 120.0 else 50.0
    k = step
    while k < max_extent:
        for sign in (-1.0, 1.0):
            gx, _ = pt(0.0, sign * k)
            _, gy = pt(sign * k, 0.0)
            parts.append(f'<line x1="{gx:.1f}" y1="{pad:.1f}" x2="{gx:.1f}" y2="{size - pad:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            parts.append(f'<line x1="{pad:.1f}" y1="{gy:.1f}" x2="{size - pad:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        k += step
    parts.append(f'<line x1="{cx:.1f}" y1="{pad:.1f}" x2="{cx:.1f}" y2="{size - pad:.1f}" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append(f'<line x1="{pad:.1f}" y1="{cy:.1f}" x2="{size - pad:.1f}" y2="{cy:.1f}" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius * scale:.1f}" '
        'fill="none" stroke="#64748b" stroke-width="1.2" stroke-dasharray="6,4"/>'
    )

    # Compass & scale labels.
    parts.append(f'<text x="{cx:.1f}" y="20" text-anchor="middle" font-family="sans-serif" font-size="12" font-weight="bold" fill="#334155">N</text>')
    parts.append(f'<text x="{size - 16}" y="{cy + 4:.1f}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#64748b">E</text>')
    bar_m = 50.0 if max_extent >= 80.0 else 20.0
    bar_px = bar_m * scale
    parts.append(f'<line x1="{pad:.1f}" y1="{size - 18:.1f}" x2="{pad + bar_px:.1f}" y2="{size - 18:.1f}" stroke="#334155" stroke-width="2"/>')
    parts.append(
        f'<text x="{pad + bar_px + 6:.1f}" y="{size - 14:.1f}" font-family="sans-serif" font-size="11" fill="#334155">'
        f'{bar_m:g} m (radius {radius:g} m)</text>'
    )

    obj_coords: dict[str, tuple[float, float]] = {}

    # Draw routes & wander zones behind markers.
    for actor in seeded.all_actors:
        ax, ay = pt(actor.north_m, actor.east_m)
        if actor.role == "objective":
            obj_coords[actor.id] = (ax, ay)
        color = "#dc2626" if actor.role == "objective" else "#d97706"
        if actor.motion == "route" and actor.route:
            poly_pts = [(ax, ay), *(pt(wn, we) for wn, we in actor.route)]
            points_attr = " ".join(f"{x:.1f},{y:.1f}" for x, y in poly_pts)
            parts.append(
                f'<polyline points="{points_attr}" fill="none" stroke="{color}" '
                'stroke-width="1.6" stroke-dasharray="4,3" opacity="0.8"/>'
            )
            for wx, wy in poly_pts[1:]:
                parts.append(f'<circle cx="{wx:.1f}" cy="{wy:.1f}" r="2.3" fill="{color}" opacity="0.7"/>')
        elif actor.motion == "wander":
            parts.append(
                f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="{15.0 * scale:.1f}" '
                f'fill="{color}" fill-opacity="0.08" stroke="{color}" stroke-width="1" stroke-dasharray="2,3"/>'
            )

    # Dashed links from look-alikes to their anchored objective.
    for la in seeded.look_alikes:
        if la.near_objective and la.near_objective in obj_coords:
            lx, ly = pt(la.north_m, la.east_m)
            ox, oy = obj_coords[la.near_objective]
            parts.append(
                f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{ox:.1f}" y2="{oy:.1f}" '
                'stroke="#f59e0b" stroke-width="1" stroke-dasharray="2,3" opacity="0.65"/>'
            )

    # Home marker.
    parts.append(f'<rect x="{cx - 6:.1f}" y="{cy - 6:.1f}" width="12" height="12" fill="#2563eb" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'<text x="{cx + 9:.1f}" y="{cy + 4:.1f}" font-family="sans-serif" font-size="11" font-weight="bold" fill="#1d4ed8">HOME</text>')

    # Look-alike markers (amber triangles).
    for idx, la in enumerate(seeded.look_alikes, 1):
        lx, ly = pt(la.north_m, la.east_m)
        tri = f"{lx:.1f},{ly - 6:.1f} {lx - 5.5:.1f},{ly + 5:.1f} {lx + 5.5:.1f},{ly + 5:.1f}"
        parts.append(f'<polygon points="{tri}" fill="#f59e0b" stroke="#78350f" stroke-width="1"/>')
        parts.append(
            f'<text x="{lx + 7:.1f}" y="{ly + 4:.1f}" font-family="sans-serif" font-size="10" fill="#92400e">'
            f'L{idx}</text>'
        )

    # Objective markers (red circles with white number).
    for idx, obj in enumerate(seeded.objectives, 1):
        ox, oy = pt(obj.north_m, obj.east_m)
        parts.append(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="8" fill="#dc2626" stroke="#ffffff" stroke-width="1.5"/>')
        parts.append(
            f'<text x="{ox:.1f}" y="{oy + 3.5:.1f}" text-anchor="middle" font-family="sans-serif" '
            f'font-size="10" font-weight="bold" fill="#ffffff">{idx}</text>'
        )
        label = html.escape(obj.id)
        parts.append(
            f'<text x="{ox + 11:.1f}" y="{oy + 4:.1f}" font-family="sans-serif" font-size="10" font-weight="bold" fill="#991b1b">'
            f'{label}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def render_objective_paper_md(seeded: SeededMission) -> str:
    """Render a one-page Markdown objective paper for human reviewers (never shown to the drone)."""
    m = seeded.mission
    la_by_obj: dict[str | None, list[PlacedActorRecord]] = {}
    for la in seeded.look_alikes:
        la_by_obj.setdefault(la.near_objective, []).append(la)
    spec_by_id: dict[str, ObjectiveSpec] = {obj.id: obj for obj in m.objectives}

    lines: list[str] = [
        f"# Objective Paper: {m.id}",
        "",
        "> **For people only. Never show this sheet to the drone.**",
        "",
        "## Overview",
        "",
        f"- **Prompt:** {m.prompt}",
        f"- **Place:** {m.place.name} (GTA x={m.place.x:g}, y={m.place.y:g}, radius {m.place.radius_m:g} m) - {m.place.description}",
        f"- **Difficulty:** `{m.difficulty}` ({', '.join(m.difficulty_factors) if m.difficulty_factors else 'standard'})",
        f"- **Seed:** `{seeded.seed}` (terrain check: `{seeded.terrain_source}`)",
        f"- **Environment:** {_env_summary(seeded)}",
        f"- **Mission timing:** {_timing_summary(seeded)}",
        "",
        "## Objectives and Success Rules",
        "",
    ]

    for idx, placed in enumerate(seeded.objectives, 1):
        spec = spec_by_id[placed.id]
        dist_home = math.hypot(placed.north_m, placed.east_m)
        lines.append(f"### {idx}. `{placed.id}`: {placed.description}")
        lines.append(f"- **Type:** {_motion_label(placed.motion)} ({placed.actor.kind}: `{placed.actor.model}`)")
        lines.append(
            f"- **Start position:** north {placed.north_m:.1f} m, east {placed.east_m:.1f} m "
            f"({dist_home:.1f} m from home, heading {placed.heading_deg:.0f} deg)"
        )
        if placed.route:
            pts = ", ".join(f"(N {n:.1f}, E {e:.1f})" for n, e in placed.route)
            lines.append(f"- **Route waypoints:** {pts}")
        lines.append(f"- **What counts as success:** {spec.success.plain_summary()}")
        attached = la_by_obj.get(placed.id, [])
        if attached:
            lines.append("- **Look-alikes nearby:**")
            for la in attached:
                sep = math.hypot(la.north_m - placed.north_m, la.east_m - placed.east_m)
                lines.append(
                    f"  - `{la.id}`: {la.description} ({_motion_label(la.motion)}, "
                    f"N {la.north_m:.1f} m, E {la.east_m:.1f} m, {sep:.1f} m from objective)"
                )
        else:
            lines.append("- **Look-alikes nearby:** none")
        lines.append("")

    unattached = la_by_obj.get(None, [])
    if unattached:
        lines.append("## Other Look-Alikes")
        lines.append("")
        for la in unattached:
            lines.append(
                f"- `{la.id}`: {la.description} ({_motion_label(la.motion)}, N {la.north_m:.1f} m, E {la.east_m:.1f} m)"
            )
        lines.append("")

    lines.extend([
        "## Map",
        "",
        "```text",
        render_map_ascii(seeded),
        "```",
        "",
        "## Task Given to the Drone",
        "",
        m.task,
        "",
    ])
    return "\n".join(lines)


def render_objective_paper_html(seeded: SeededMission) -> str:
    """Render a printable one-page HTML objective paper with inline SVG map."""
    m = seeded.mission
    esc = html.escape
    spec_by_id = {obj.id: obj for obj in m.objectives}
    la_by_obj: dict[str | None, list[PlacedActorRecord]] = {}
    for la in seeded.look_alikes:
        la_by_obj.setdefault(la.near_objective, []).append(la)

    diff_color = {"easy": "#16a34a", "medium": "#d97706", "hard": "#dc2626"}.get(m.difficulty, "#334155")

    obj_rows: list[str] = []
    for idx, placed in enumerate(seeded.objectives, 1):
        spec = spec_by_id[placed.id]
        attached = la_by_obj.get(placed.id, [])
        if attached:
            la_html = "<ul>" + "".join(
                f"<li><strong>{esc(la.id)}</strong>: {esc(la.description)} "
                f"({esc(_motion_label(la.motion))}, N {la.north_m:.1f} m, E {la.east_m:.1f} m)</li>"
                for la in attached
            ) + "</ul>"
        else:
            la_html = "<span>None</span>"
        obj_rows.append(
            "<tr>"
            f"<td><strong>{idx}. {esc(placed.id)}</strong><br/>{esc(placed.description)}</td>"
            f"<td>{esc(_motion_label(placed.motion))}<br/><code>{esc(placed.actor.kind)}:{esc(placed.actor.model)}</code></td>"
            f"<td>N {placed.north_m:.1f} m, E {placed.east_m:.1f} m</td>"
            f"<td>{esc(spec.success.plain_summary())}</td>"
            f"<td>{la_html}</td>"
            "</tr>"
        )

    svg = render_map_svg(seeded)
    factors = ", ".join(m.difficulty_factors) if m.difficulty_factors else "standard"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Objective Paper - {esc(m.id)} (seed {seeded.seed})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; margin: 24px; max-width: 1080px; }}
  .banner {{ background: #fef2f2; border: 1px solid #fecaca; color: #991b1b; padding: 8px 12px; border-radius: 6px; font-weight: 600; margin-bottom: 16px; }}
  .header {{ display: flex; justify-content: space-between; align-items: baseline; gap: 16px; border-bottom: 2px solid #e2e8f0; padding-bottom: 10px; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; color: #ffffff; background: {diff_color}; font-weight: 700; text-transform: uppercase; font-size: 12px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 450px; gap: 20px; margin-top: 16px; align-items: start; }}
  .meta dt {{ font-weight: 700; color: #475569; font-size: 12px; text-transform: uppercase; margin-top: 8px; }}
  .meta dd {{ margin: 2px 0 0 0; font-size: 14px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 18px; font-size: 13px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; }}
  ul {{ margin: 0; padding-left: 16px; }}
  .task-box {{ background: #eff6ff; border: 1px solid #bfdbfe; padding: 10px 14px; border-radius: 6px; margin-top: 16px; font-size: 14px; }}
  @media print {{ body {{ margin: 8mm; }} }}
</style>
</head>
<body>
  <div class="banner">Human-only Objective Paper: never show this sheet to the drone.</div>
  <div class="header">
    <div>
      <h1 style="margin:0; font-size:22px;">Objective Paper: {esc(m.id)}</h1>
      <div style="color:#475569; font-size:13px;">Seed: <code>{seeded.seed}</code> | Terrain check: <code>{esc(seeded.terrain_source)}</code></div>
    </div>
    <span class="badge">{esc(m.difficulty)}</span>
  </div>

  <div class="grid">
    <div>
      <dl class="meta">
        <dt>Prompt</dt>
        <dd>{esc(m.prompt)}</dd>
        <dt>Place</dt>
        <dd><strong>{esc(m.place.name)}</strong> (GTA x={m.place.x:g}, y={m.place.y:g}, radius {m.place.radius_m:g} m) - {esc(m.place.description)}</dd>
        <dt>Difficulty Factors</dt>
        <dd>{esc(factors)}</dd>
        <dt>Environment</dt>
        <dd>{esc(_env_summary(seeded))}</dd>
        <dt>Mission Timing</dt>
        <dd>{esc(_timing_summary(seeded))}</dd>
      </dl>
      <div class="task-box">
        <strong>Task given to the drone:</strong><br/>
        {esc(m.task)}
      </div>
    </div>
    <div>
      {svg}
      <div style="font-size:12px; color:#475569; margin-top:4px;">
        Blue square: Home | Red circles: Objectives | Amber triangles: Look-alikes | Dashed lines: Routes
      </div>
    </div>
  </div>

  <table>
    <thead>
      <tr>
        <th>Objective</th>
        <th>Motion &amp; Model</th>
        <th>Start Position</th>
        <th>Success Rules (Proof, Timing, Accuracy)</th>
        <th>Look-alikes Nearby</th>
      </tr>
    </thead>
    <tbody>
      {"".join(obj_rows)}
    </tbody>
  </table>
</body>
</html>
"""


def write_objective_paper(seeded: SeededMission, out_dir: Path) -> tuple[Path, Path]:
    """Write objective_paper.md and objective_paper.html into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "objective_paper.md"
    html_path = out_dir / "objective_paper.html"
    md_path.write_text(render_objective_paper_md(seeded), encoding="utf-8")
    html_path.write_text(render_objective_paper_html(seeded), encoding="utf-8")
    return md_path, html_path
