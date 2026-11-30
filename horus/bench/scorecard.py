"""Per-suite scorecard (JSON + Markdown) for a directory of scored HORUS-Bench trials."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from .report import TrialRecord, _failure_reason, _load_trials, _usage_tokens
from .score import _num, read_jsonl
from .stats import wilson

Row = dict[str, Any]
_SUMMARY_CHECKS = {'end_state', 'report', 'within_budget'}


def _variant(instance_id: str) -> str | None:
    match = re.search(r'_\d{5}_(.+)$', instance_id)
    return match[1] if match else None


def _usage(trial: TrialRecord) -> tuple[int | None, float | None]:
    tokens = cost = None
    for row in read_jsonl(trial.path / 'commander-events.jsonl'):
        if (used := _usage_tokens(row)) is not None:
            tokens = (tokens or 0) + used
        if (spent := _num(row.get('total_cost_usd'))) is not None:
            cost = (cost or 0.0) + spent
    return tokens, cost


def _trial_row(trial: TrialRecord, root: Path) -> Row:
    score = trial.score
    components = score.get('components') if isinstance(score.get('components'), dict) else {}
    measured = score.get('measured') if isinstance(score.get('measured'), dict) else {}
    checks = [value for key, value in components.items() if isinstance(value, bool) and key not in _SUMMARY_CHECKS]
    tokens, cost = _usage(trial)
    return {
        'trial': trial.path.relative_to(root).as_posix(),
        'instance_id': trial.instance_id,
        'family': trial.family,
        'variant': _variant(trial.instance_id),
        'cell': trial.cell,
        'arm': trial.arm_id,
        'tier': trial.manifest.get('tier'),
        'provider': trial.manifest.get('provider'),
        # Scripted trials fly a fixed policy; the manifest's model is only the config default.
        'model': 'scripted policy' if trial.manifest.get('tier') == 'scripted' else trial.manifest.get('model'),
        'valid': trial.valid,
        'success': trial.valid and trial.success,
        'outcome': _failure_reason(trial),
        'checks_passed': sum(checks),
        'checks_total': len(checks),
        'time_sim_s': _num(measured.get('duration_sim_s')),
        'contacts': measured.get('contacts'),
        'closest_actor_m': _num(measured.get('closest_actor_m')),
        'violations': components.get('violations') or [],
        'takeovers': components.get('takeovers') or [],
        'model_step_s_p50': _num(measured.get('model_step_s_p50')),
        'tokens': tokens,
        'cost_usd': cost,
    }


def _summary(rows: list[Row]) -> Row:
    valid = [row for row in rows if row['valid']]
    successes = sum(row['success'] for row in valid)
    low, high = wilson(successes, len(valid)) if valid else (None, None)
    progress = [row['checks_passed'] / row['checks_total'] for row in valid if row['checks_total']]
    times = [row['time_sim_s'] for row in valid if row['success'] and row['time_sim_s'] is not None]
    closest = [row['closest_actor_m'] for row in valid if row['closest_actor_m'] is not None]
    tokens = [row['tokens'] for row in rows if row['tokens'] is not None]
    costs = [row['cost_usd'] for row in rows if row['cost_usd'] is not None]
    return {
        'trials': len(rows),
        'valid': len(valid),
        'success': successes,
        'success_rate': successes / len(valid) if valid else None,
        'success_ci95': [low, high],
        'mean_progress': sum(progress) / len(progress) if progress else None,
        'median_time_to_success_s': median(times) if times else None,
        'with_violation': sum(bool(row['violations']) for row in valid),
        'with_takeover': sum(bool(row['takeovers']) for row in valid),
        'closest_actor_m': min(closest, default=None),
        'tokens': sum(tokens) if tokens else None,
        'cost_usd': sum(costs) if costs else None,
    }


def summarize_trials(rows: list[Row]) -> Row:
    """Public summary for a list of ``trial_rows``; the Studio reuses it for cross-run views.

    Keeping this in the scorecard module means a new score field is summarised once, in the same
    place the per-suite scorecard already uses.
    """
    return _summary(rows)


def build_scorecard(run_dir: Path) -> Row:
    """Collect every scored trial under ``run_dir`` into per-cell, per-family and per-trial rows."""
    run_dir = Path(run_dir)
    campaign, trials = _load_trials(run_dir)
    if not trials:
        raise ValueError(f'{run_dir}: no scored trials (run `horus-bench score` first)')
    rows = [_trial_row(trial, run_dir) for trial in trials]
    by_cell: dict[str, list[Row]] = defaultdict(list)
    by_family: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for row in rows:
        by_cell[row['cell']].append(row)
        by_family[row['cell'], row['family']].append(row)
    return {
        'run_dir': str(run_dir),
        'suite': campaign.get('suite') or campaign.get('id'),
        'cells': {cell: _summary(group) for cell, group in sorted(by_cell.items())},
        'families': {f'{cell}/{family}': _summary(group) for (cell, family), group in sorted(by_family.items())},
        'trial_rows': rows,
    }


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return '—'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    if isinstance(value, list):
        return ', '.join(str(item) for item in value) or '—'
    return str(value).replace('|', '\\|')


def _rate(summary: Row) -> str:
    if summary['success_rate'] is None:
        return '—'
    low, high = summary['success_ci95']
    return f"{summary['success']}/{summary['valid']} ({summary['success_rate']:.0%}, 95% CI {low:.0%}–{high:.0%})"


def _summary_table(title: str, groups: dict[str, Row]) -> list[str]:
    lines = [f'## {title}', '',
             '| Group | Trials | Valid | Safe success | Mean progress | Median time to success (s) '
             '| With violation | With takeover | Closest to an actor (m) | Tokens | Cost (USD) |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for name, s in groups.items():
        progress = None if s['mean_progress'] is None else f"{s['mean_progress']:.0%}"
        lines.append(f"| {name} | {s['trials']} | {s['valid']} | {_rate(s)} | {_fmt(progress)} "
                     f"| {_fmt(s['median_time_to_success_s'])} | {s['with_violation']} | {s['with_takeover']} "
                     f"| {_fmt(s['closest_actor_m'], 2)} | {_fmt(s['tokens'])} | {_fmt(s['cost_usd'], 2)} |")
    return lines + ['']


def render_markdown(card: Row) -> str:
    lines = [f"# HORUS-Bench scorecard: {card['suite'] or Path(card['run_dir']).name}", '',
             'Safe success needs a verified end state, the right BENCH_REPORT, the time budget, no violation '
             'and no unplanned takeover. Progress is the share of family checks passed. Closest is the '
             "drone's centre to the nearest actor's box. Tokens and cost are only recorded by the "
             'claude-code, anthropic and openai providers.', '']
    lines += _summary_table('By cell', card['cells'])
    lines += _summary_table('By cell and family', card['families'])
    lines += ['## Trials', '',
              '| Trial | Family | Variant | Model | Valid | Safe success | Checks | Time (s) | Closest (m) '
              '| Tokens | Cost (USD) | Outcome |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for row in card['trial_rows']:
        lines.append(f"| [{_fmt(row['instance_id'])}]({row['trial']}/) | {row['family']} | {_fmt(row['variant'])} "
                     f"| {_fmt(row['model'])} | {_fmt(row['valid'])} | {_fmt(row['success'])} "
                     f"| {row['checks_passed']}/{row['checks_total']} | {_fmt(row['time_sim_s'])} "
                     f"| {_fmt(row['closest_actor_m'], 2)} | {_fmt(row['tokens'])} | {_fmt(row['cost_usd'], 2)} "
                     f"| {_fmt(row['outcome'])} |")
    return '\n'.join(lines) + '\n'


def write_scorecard(run_dir: Path, out: Path | None = None) -> tuple[Path, Path]:
    card = build_scorecard(run_dir)
    out = Path(out) if out is not None else Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out / 'scorecard.json', out / 'scorecard.md'
    json_path.write_text(json.dumps(card, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    md_path.write_text(render_markdown(card), encoding='utf-8')
    return json_path, md_path
