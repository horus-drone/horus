"""Aggregate objective-generator results across seeds and report performance by difficulty."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence

from .schema import DIFFICULTIES


def discover_results(roots: Sequence[Path]) -> list[dict[str, Any]]:
    """Find every result.json under one or more mission/campaign directories."""
    records: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for root in roots:
        root = Path(root)
        candidates: Iterable[Path]
        if root.is_file() and root.name == "result.json":
            candidates = (root,)
        elif root.is_dir():
            candidates = sorted(root.rglob("result.json"))
        else:
            raise FileNotFoundError(f"result path not found: {root}")
        for path in candidates:
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            row = json.loads(resolved.read_text(encoding="utf-8"))
            if isinstance(row, dict) and "objectives_total" in row and "score" in row:
                row = dict(row)
                row["_path"] = str(resolved)
                records.append(row)
    return records


def _bucket_stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in rows if r.get("valid") is True]
    scores = [float(r["score"]) for r in valid]
    found = sum(int(r.get("objectives_found", 0)) for r in valid)
    total = sum(int(r.get("objectives_total", 0)) for r in valid)
    full = sum(1 for s in scores if s >= 1.0 - 1e-9)
    return {
        "missions": len({r.get("mission_id") for r in rows}),
        "runs_total": len(rows),
        "runs_valid": len(valid),
        "runs_invalid": len(rows) - len(valid),
        "mean_score": round(mean(scores), 4) if scores else None,
        "min_score": round(min(scores), 4) if scores else None,
        "max_score": round(max(scores), 4) if scores else None,
        "full_success_rate": round(full / len(valid), 4) if valid else None,
        "objectives_found": found,
        "objectives_total": total,
        "objective_find_rate": round(found / total, 4) if total else None,
        "timed_runs": sum(1 for r in valid if r.get("timed") is True),
        "untimed_runs": sum(1 for r in valid if r.get("timed") is False),
        "wrong_picks_total": sum(int(r.get("wrong_picks", 0)) for r in valid),
    }


def summarize_results(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Build aggregate summary overall, by difficulty (easy/medium/hard), and per mission."""
    by_difficulty: dict[str, Any] = {}
    for diff in DIFFICULTIES:
        bucket = [r for r in rows if r.get("difficulty") == diff]
        if bucket:
            by_difficulty[diff] = _bucket_stats(bucket)

    by_mission: dict[str, Any] = {}
    for mission_id in sorted({str(r.get("mission_id", "unknown")) for r in rows}):
        m_rows = [r for r in rows if str(r.get("mission_id", "unknown")) == mission_id]
        stats = _bucket_stats(m_rows)
        stats["difficulty"] = m_rows[0].get("difficulty")
        stats["seeds"] = [
            {
                "seed": r.get("seed"),
                "valid": r.get("valid"),
                "score": r.get("score"),
                "objectives_found": r.get("objectives_found"),
                "objectives_total": r.get("objectives_total"),
                "wrong_picks": r.get("wrong_picks"),
                "timed_out": r.get("timed_out"),
            }
            for r in sorted(m_rows, key=lambda x: (x.get("seed") is None, x.get("seed") or 0))
        ]
        by_mission[mission_id] = stats

    return {
        "overall": _bucket_stats(rows),
        "by_difficulty": by_difficulty,
        "by_mission": by_mission,
    }


def _fmt_pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def render_summary_md(summary: dict[str, Any]) -> str:
    """Render a clean Markdown report grouped by difficulty and mission."""
    ov = summary["overall"]
    lines: list[str] = [
        "# Objective Generator Results Summary",
        "",
        f"- **Missions:** {ov['missions']}",
        f"- **Runs:** {ov['runs_valid']} valid / {ov['runs_total']} total ({ov['runs_invalid']} invalid)",
        f"- **Mean score:** {_fmt_pct(ov['mean_score'])}",
        f"- **Objectives found:** {ov['objectives_found']} / {ov['objectives_total']} ({_fmt_pct(ov['objective_find_rate'])})",
        f"- **Wrong picks (no penalty):** {ov['wrong_picks_total']}",
        "",
        "## Results by Difficulty",
        "",
        "| Difficulty | Missions | Valid Runs | Mean Score | Min | Max | Full Success | Objectives Found |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for diff in DIFFICULTIES:
        bucket = summary["by_difficulty"].get(diff)
        if not bucket:
            continue
        lines.append(
            f"| {diff} | {bucket['missions']} | {bucket['runs_valid']} | "
            f"{_fmt_pct(bucket['mean_score'])} | {_fmt_pct(bucket['min_score'])} | "
            f"{_fmt_pct(bucket['max_score'])} | {_fmt_pct(bucket['full_success_rate'])} | "
            f"{bucket['objectives_found']}/{bucket['objectives_total']} |"
        )

    lines.extend([
        "",
        "## Per Mission",
        "",
        "| Mission | Difficulty | Valid Runs | Mean Score | Objectives Found |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for mid, stats in summary["by_mission"].items():
        lines.append(
            f"| `{mid}` | {stats['difficulty']} | {stats['runs_valid']}/{stats['runs_total']} | "
            f"{_fmt_pct(stats['mean_score'])} | {stats['objectives_found']}/{stats['objectives_total']} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_summary(roots: Sequence[Path], out_dir: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Discover result.json files under roots and write summary.json and summary.md to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = discover_results(roots)
    summary = summarize_results(rows)
    json_path = out_dir / "summary.json"
    md_path = out_dir / "summary.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_summary_md(summary), encoding="utf-8")
    return json_path, md_path, summary
