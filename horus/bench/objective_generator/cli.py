"""CLI subcommands for `horus-bench objective`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import HeuristicMissionAgent, LlmMissionAgent, generate_mission
from .checker import check_mission
from .geo import TerrainOracle
from .paper import write_objective_paper
from .realize import realize_mission
from .report import write_summary
from .runner import DEFAULT_RUNS, DEFAULT_SEED_BASE, replay_saved_mission, run_mission_batch
from .schema import dump_yaml, load_mission, save_mission
from .scoring import score_objective_run


def _parse_seeds(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    parts = [item.strip() for item in raw.split(",") if item.strip()]
    return [int(item) for item in parts]


def _cmd_generate(args: argparse.Namespace) -> int:
    terrain = TerrainOracle.from_dir(args.heights_dir)
    if args.provider == "heuristic":
        agent = HeuristicMissionAgent()
    else:
        agent = LlmMissionAgent(
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
        )
    check_seeds = _parse_seeds(args.check_seeds) or [args.seed]
    result = generate_mission(
        args.prompt,
        agent=agent,
        terrain=terrain,
        max_rounds=args.max_rounds,
        check_seeds=check_seeds,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    mission_path = save_mission(result.mission, out_dir / "mission.yaml")
    (out_dir / "prompt.txt").write_text(result.mission.prompt + "\n", encoding="utf-8")
    (out_dir / "check_report.json").write_text(
        json.dumps(
            {"rounds": result.rounds, "history": list(result.history), "report": result.report.to_dict()},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    seeded = realize_mission(result.mission, args.seed, terrain=terrain)
    (out_dir / "seeded_mission.yaml").write_text(dump_yaml(seeded.to_dict()), encoding="utf-8")
    md_path, html_path = write_objective_paper(seeded, out_dir)
    gta_req = seeded.to_gta_request(f"{result.mission.id}-seed-{args.seed}")
    (out_dir / "gta_request.json").write_text(json.dumps(gta_req, indent=2) + "\n", encoding="utf-8")

    print(
        f"APPROVED {result.mission.id}: difficulty={result.mission.difficulty} "
        f"objectives={len(result.mission.objectives)} look_alikes={len(result.mission.look_alikes)} "
        f"rounds={result.rounds}"
    )
    print(f"Wrote {mission_path}, {md_path}, {html_path}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    mission = load_mission(Path(args.mission))
    terrain = TerrainOracle.from_dir(args.heights_dir)
    seeds = _parse_seeds(args.seeds) or [1]
    report = check_mission(mission, terrain=terrain, check_seeds=seeds)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "APPROVED" if report.approved else "REJECTED"
        print(
            f"{status} {mission.id}: difficulty={mission.difficulty} "
            f"errors={len(report.errors)} warnings={len(report.warnings)} "
            f"terrain={report.terrain_source}"
        )
        for issue in report.issues:
            print(f"  [{issue.severity}] {issue.code} ({issue.field}): {issue.message}")
    return 0 if report.approved else 2


def _cmd_paper(args: argparse.Namespace) -> int:
    mission = load_mission(Path(args.mission))
    terrain = TerrainOracle.from_dir(args.heights_dir)
    seeded = realize_mission(mission, args.seed, terrain=terrain)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "seeded_mission.yaml").write_text(dump_yaml(seeded.to_dict()), encoding="utf-8")
    md_path, html_path = write_objective_paper(seeded, out_dir)
    req_path = out_dir / "gta_request.json"
    req_path.write_text(json.dumps(seeded.to_gta_request(f"{mission.id}-seed-{args.seed}"), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {md_path}, {html_path}, {req_path}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    mission = load_mission(Path(args.mission))
    terrain = TerrainOracle.from_dir(args.heights_dir)
    seeds = _parse_seeds(args.seeds)
    outcome = run_mission_batch(
        mission,
        Path(args.out),
        runs=args.runs,
        seed_base=args.seed_base,
        seeds=seeds,
        mode=args.mode,
        terrain=terrain,
    )
    print(
        f"Completed {len(outcome.run_dirs)} run(s) for {mission.id} "
        f"(difficulty={mission.difficulty}, mode={args.mode}) in {outcome.out_dir}"
    )
    if outcome.summary_md is not None:
        print(f"Summary: {outcome.summary_md}")
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    terrain = TerrainOracle.from_dir(args.heights_dir)
    seeds = _parse_seeds(args.seeds)
    outcome = replay_saved_mission(
        Path(args.saved),
        Path(args.out),
        seeds=seeds,
        runs=args.runs,
        seed_base=args.seed_base,
        mode=args.mode,
        terrain=terrain,
    )
    print(
        f"Replayed {len(outcome.run_dirs)} run(s) for {outcome.mission.id} "
        f"(difficulty={outcome.mission.difficulty}, mode={args.mode}) in {outcome.out_dir}"
    )
    if outcome.summary_md is not None:
        print(f"Summary: {outcome.summary_md}")
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    mission = load_mission(Path(args.mission)) if args.mission else None
    for raw_dir in args.run_dirs:
        result = score_objective_run(Path(raw_dir), mission=mission, write_result=True)
        print(
            f"{raw_dir}: score={result.score:.2f} ({result.objectives_found}/{result.objectives_total}) "
            f"difficulty={result.difficulty} valid={result.valid} wrong_picks={result.wrong_picks}"
        )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    roots = [Path(p) for p in args.dirs]
    out_dir = Path(args.out) if args.out else roots[0]
    json_path, md_path, summary = write_summary(roots, out_dir)
    ov = summary["overall"]
    print(f"Wrote {json_path} and {md_path} ({ov['runs_valid']}/{ov['runs_total']} valid runs)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="horus-bench objective",
        description="Prompt-driven GTA V objective generator, checker, paper, scorer, and 20-seed runner.",
    )
    sub = parser.add_subparsers(dest="objective_command", required=True)

    p_gen = sub.add_parser("generate", help="Turn a plain-language prompt into a checked GTA V mission file.")
    p_gen.add_argument("prompt", help="Plain-language description of what to test.")
    p_gen.add_argument("--out", required=True, help="Output directory for mission.yaml and objective paper.")
    p_gen.add_argument("--provider", choices=("heuristic", "openai", "anthropic"), default="heuristic")
    p_gen.add_argument("--model", default=None, help="LLM model name when using openai or anthropic.")
    p_gen.add_argument("--base-url", default=None, help="Optional OpenAI-compatible base URL.")
    p_gen.add_argument("--seed", type=int, default=1, help="Preview seed for the generated objective paper.")
    p_gen.add_argument("--check-seeds", default=None, help="Comma-separated seeds tested by the checker.")
    p_gen.add_argument("--max-rounds", type=int, default=4, help="Maximum agent/checker revision rounds.")
    p_gen.add_argument("--heights-dir", default=None, help="Optional GTA height map directory (index.json).")
    p_gen.set_defaults(func=_cmd_generate)

    p_chk = sub.add_parser("check", help="Run the automatic checker on a mission file.")
    p_chk.add_argument("mission", help="Path to mission.yaml.")
    p_chk.add_argument("--seeds", default=None, help="Comma-separated seeds to verify (default: 1).")
    p_chk.add_argument("--heights-dir", default=None, help="Optional GTA height map directory.")
    p_chk.add_argument("--json", action="store_true", help="Print full check report as JSON.")
    p_chk.set_defaults(func=_cmd_check)

    p_pap = sub.add_parser("paper", help="Realize one seed and write the human-only objective paper.")
    p_pap.add_argument("mission", help="Path to mission.yaml.")
    p_pap.add_argument("--seed", type=int, required=True, help="Seed for deterministic placement.")
    p_pap.add_argument("--out", required=True, help="Output directory.")
    p_pap.add_argument("--heights-dir", default=None, help="Optional GTA height map directory.")
    p_pap.set_defaults(func=_cmd_paper)

    p_run = sub.add_parser("run", help="Run a saved mission with 20 distinct seeds and save all artifacts.")
    p_run.add_argument("mission", help="Path to mission.yaml.")
    p_run.add_argument("--out", required=True, help="Output directory for runs and summary.")
    p_run.add_argument("--runs", type=int, default=DEFAULT_RUNS, help=f"Number of distinct-seed runs (default: {DEFAULT_RUNS}).")
    p_run.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE, help=f"First seed (default: {DEFAULT_SEED_BASE}).")
    p_run.add_argument("--seeds", default=None, help="Optional comma-separated explicit distinct seeds.")
    p_run.add_argument("--mode", choices=("dry-run", "gta"), default="dry-run")
    p_run.add_argument("--heights-dir", default=None, help="Optional GTA height map directory.")
    p_run.set_defaults(func=_cmd_run)

    p_rep = sub.add_parser("replay", help="Replay a saved mission or batch directory without re-calling the agent.")
    p_rep.add_argument("saved", help="Path to saved mission.yaml or previous batch directory.")
    p_rep.add_argument("--out", required=True, help="Output directory for the replay.")
    p_rep.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    p_rep.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE)
    p_rep.add_argument("--seeds", default=None, help="Optional override comma-separated distinct seeds.")
    p_rep.add_argument("--mode", choices=("dry-run", "gta"), default="dry-run")
    p_rep.add_argument("--heights-dir", default=None, help="Optional GTA height map directory.")
    p_rep.set_defaults(func=_cmd_replay)

    p_sco = sub.add_parser("score", help="Offline-score one or more objective run directories.")
    p_sco.add_argument("run_dirs", nargs="+", metavar="RUN_DIR")
    p_sco.add_argument("--mission", default=None, help="Optional override mission.yaml path.")
    p_sco.set_defaults(func=_cmd_score)

    p_sum = sub.add_parser("report", help="Summarize objective results by difficulty (easy/medium/hard).")
    p_sum.add_argument("dirs", nargs="+", metavar="DIR", help="One or more run/campaign directories.")
    p_sum.add_argument("--out", default=None, help="Output directory for summary.json and summary.md.")
    p_sum.set_defaults(func=_cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    return int(args.func(args))
