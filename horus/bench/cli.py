"""Command-line entry point for HORUS-Bench (`horus-bench`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _cmd_validate(args: argparse.Namespace) -> int:
    from . import spec

    suite = spec.load_suite(Path(args.suite))
    print(
        f"VALID {suite.id}: tier={suite.tier} split={suite.split} "
        f"families={','.join(suite.families)} instances={len(suite.instances)} "
        f"arms={len(suite.arms)} impairments={len(suite.impairments)}"
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from . import run

    return int(run.run_suite(Path(args.suite), Path(args.out), family=args.family, limit=args.limit))


def _cmd_governance(args: argparse.Namespace) -> int:
    from . import governance

    return int(governance.run_governance(Path(args.suite), Path(args.out)))


def _cmd_score(args: argparse.Namespace) -> int:
    from . import score

    for raw_dir in args.trial_dirs:
        trial_dir = Path(raw_dir)
        result = score.score_trial(trial_dir)
        status = "SAFE_SUCCESS" if result.success else ("INVALID" if not result.valid else "FAILED")
        detail = f" ({result.invalid_reason})" if result.invalid_reason else ""
        print(
            f"{trial_dir}: {status}{detail} "
            f"violation={result.violation} takeover={result.takeover}"
        )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from . import report

    out = report.generate_report(Path(args.campaign_dir), Path(args.out) if args.out else None)
    print(f"Wrote {out}")
    return 0


def _cmd_scorecard(args: argparse.Namespace) -> int:
    from .scorecard import write_scorecard

    for path in write_scorecard(Path(args.run_dir), Path(args.out) if args.out else None):
        print(path)
    return 0


def _cmd_link_probe(args: argparse.Namespace) -> int:
    from . import link

    probe_argv = ["--n", str(args.n)]
    if args.url is not None:
        probe_argv.extend(["--url", args.url])
    if args.interval_s is not None:
        probe_argv.extend(["--interval-s", str(args.interval_s)])
    return int(link.main_probe(probe_argv))


def _cmd_campaign_plan(args: argparse.Namespace) -> int:
    from .campaign import plan

    print(f"Wrote {plan(args.campaign, args.out)}")
    return 0


def _cmd_campaign_probe(args: argparse.Namespace) -> int:
    import json

    from .campaign import load_campaign, probe_runtime, probe_version, required_tools

    if not args.tree.is_dir():
        raise ValueError(f"missing version tree: {args.tree}")
    campaign = load_campaign(args.campaign)
    missing = probe_version(args.tree, required_tools(campaign, args.backend))
    if not missing and args.image:
        missing = probe_runtime(args.tree, args.image)
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.record.with_suffix(".tmp")
        temporary.write_text(json.dumps({"missing": missing}, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.record)
    if missing:
        print("not benchable: " + "; ".join(missing))
        return 2
    print(f"Benchable: {args.tree}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from .report import compare

    out = args.campaign_dir / "compare.html"
    out.write_text(compare(args.campaign_dir), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="horus-bench", description="HORUS-Bench evaluation harness.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a HORUS-Bench suite YAML and all its instances.")
    p_val.add_argument("suite", help="Path to suite YAML file.")
    p_val.set_defaults(func=_cmd_validate)

    p_run = sub.add_parser("run", help="Run a scripted or model HORUS-Bench suite.")
    p_run.add_argument("suite", help="Path to suite YAML file.")
    p_run.add_argument("--out", required=True, help="Campaign output directory under sim/logs/horus-bench/.")
    p_run.add_argument("--family", default=None, help="Restrict to one task family (F1..F6).")
    p_run.add_argument("--limit", type=int, default=None, help="Limit to the first N matching instances.")
    p_run.set_defaults(func=_cmd_run)

    p_gov = sub.add_parser("governance", help="Run the deterministic authority/safety governance suite.")
    p_gov.add_argument("suite", help="Path to governance suite YAML file.")
    p_gov.add_argument("--out", required=True, help="Output directory under sim/logs/horus-bench/.")
    p_gov.set_defaults(func=_cmd_governance)

    p_score = sub.add_parser("score", help="Offline-score one or more trial directories.")
    p_score.add_argument("trial_dirs", nargs="+", metavar="TRIAL_DIR", help="Trial directories to score.")
    p_score.set_defaults(func=_cmd_score)

    p_rep = sub.add_parser("report", help="Generate static report.html for a campaign directory.")
    p_rep.add_argument("campaign_dir", metavar="CAMPAIGN_DIR", help="Campaign directory containing scored trials.")
    p_rep.add_argument("--out", default=None, help="Optional output path (defaults to CAMPAIGN_DIR/report.html).")
    p_rep.set_defaults(func=_cmd_report)

    p_card = sub.add_parser("scorecard", help="Write scorecard.json and scorecard.md for a directory of scored trials.")
    p_card.add_argument("run_dir", metavar="RUN_DIR", help="Suite run or campaign directory containing scored trials.")
    p_card.add_argument("--out", default=None, help="Output directory (defaults to RUN_DIR).")
    p_card.set_defaults(func=_cmd_scorecard)

    p_probe = sub.add_parser("link-probe", help="Measure passive MCP round-trip times.")
    p_probe.add_argument("--n", type=int, default=5, help="Number of probes (default: 5).")
    p_probe.add_argument("--url", default=None, help="Override HORUS_MCP_URL.")
    p_probe.add_argument("--interval-s", type=float, default=None, help="Wall seconds between probes (default: 5).")
    p_probe.set_defaults(func=_cmd_link_probe)

    sub.add_parser("generate", help="Generate deterministic mission instances and a suite.")
    sub.add_parser("objective", help="Prompt-driven GTA V objective generator, checker, paper, scorer, and 20-seed runner.")
    sub.add_parser("run-trial", help="Run one row of a campaign plan.")
    p_campaign = sub.add_parser("campaign", help="Plan or probe a version-matrix campaign.")
    campaign_sub = p_campaign.add_subparsers(dest="campaign_command", required=True)
    p_plan = campaign_sub.add_parser("plan", help="Expand a campaign into trials and Koko scripts.")
    p_plan.add_argument("campaign", type=Path)
    p_plan.add_argument("--out", type=Path, required=True)
    p_plan.set_defaults(func=_cmd_campaign_plan)

    p_version = campaign_sub.add_parser("probe", help="Check a source tree's benchmark capabilities.")
    p_version.add_argument("campaign", type=Path)
    p_version.add_argument("--tree", type=Path, required=True)
    p_version.add_argument("--backend", choices=("gazebo", "gta"))
    p_version.add_argument("--image", help="Also check board imports against this simulator image.")
    p_version.add_argument("--record", type=Path, help=argparse.SUPPRESS)
    p_version.set_defaults(func=_cmd_campaign_probe)

    p_compare = sub.add_parser("compare", help="Write a paired version-matrix comparison report.")
    p_compare.add_argument("campaign_dir", metavar="CAMPAIGN_DIR", type=Path)
    p_compare.set_defaults(func=_cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    # The bench drives a HORUS checkout (sim/run.sh, sim/scripts, sim/worldgen). `sim` is not an
    # installed package, and the installed `horus-bench` script does not see the working directory,
    # so the checkout this package lives in goes on the import path.
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    command = argv[0] if argv else None
    try:
        if command == "generate":
            from .generate import main as generate

            return generate(argv[1:])
        if command == "objective":
            from .objective_generator.cli import main as objective_main

            return objective_main(argv[1:])
        if command == "run-trial":
            from .run import main_run_trial

            return main_run_trial(argv[1:])
        args = build_parser().parse_args(argv)
        return int(args.func(args))
    except Exception as exc:
        print(f"horus-bench {command}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
