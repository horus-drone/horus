"""20-seed objective mission runner and deterministic replay (never re-invokes the agent)."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from horus.bench.spec import Arm, Impairment, Instance

from .geo import TerrainOracle
from .paper import write_objective_paper
from .realize import realize_mission
from .report import write_summary
from .schema import MissionSpec, SeededMission, dump_yaml, load_mission, save_mission
from .scoring import OBJECTIVE_REPORT_SUFFIX, ObjectiveScore, score_objective_run

DEFAULT_RUNS = 20
DEFAULT_SEED_BASE = 1000

RunExecutor = Callable[[Path, SeededMission, str], None]


@dataclass(frozen=True, slots=True)
class BatchRunOutcome:
    """Result of running or replaying a mission across distinct seeds."""

    mission: MissionSpec
    out_dir: Path
    seeds: tuple[int, ...]
    run_dirs: tuple[Path, ...]
    scores: tuple[ObjectiveScore, ...]
    summary_json: Path | None
    summary_md: Path | None


def resolve_seeds(
    *,
    runs: int = DEFAULT_RUNS,
    seed_base: int = DEFAULT_SEED_BASE,
    seeds: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Validate and return distinct integer seeds (defaults to 20 distinct seeds)."""
    if seeds is not None:
        out = tuple(int(s) for s in seeds)
        if not out:
            raise ValueError("seeds must not be empty")
        if len(set(out)) != len(out):
            raise ValueError("every run must use a distinct seed")
        return out
    if runs < 1:
        raise ValueError("runs must be >= 1")
    return tuple(seed_base + i for i in range(runs))


def drone_prompt_for(mission: MissionSpec) -> str:
    """Build the exact text sent to the drone: task in plain words plus report format only.

    The drone never sees the objective paper, ground-truth coordinates, or look-alike list.
    """
    return mission.task.rstrip() + "\n\n" + OBJECTIVE_REPORT_SUFFIX


def _build_gta_instance(seeded: SeededMission, run_dir: Path) -> Instance:
    """Wrap a SeededMission as a HORUS-Bench Instance for GtaWorld and board orchestration."""
    m = seeded.mission
    gta_world: dict[str, Any] = {
        "ambient": m.environment.ambient,
        "scene": m.environment.to_scene_dict(),
    }
    if m.place.spot is not None:
        gta_world["spot"] = m.place.spot
    else:
        gta_world["origin"] = {
            "x": m.place.x,
            "y": m.place.y,
            "heading_deg": m.place.heading_deg,
            "z": m.place.z,
            "radius_m": m.place.radius_m,
        }
        gta_world["name"] = m.id
        gta_world["description"] = m.place.description

    seeded_actors = [actor.to_gta_actor() for actor in seeded.all_actors]
    # Untimed missions pass a large sentinel to Instance while _execute_gta_run enforces timing.timed.
    budget = m.timing.budget_sim_s if (m.timing.timed and m.timing.budget_sim_s is not None) else 86400.0
    instance_path = run_dir / "instance.yaml"
    instance_path.write_text(
        dump_yaml({
            "id": f"{m.id}_s{seeded.seed}",
            "family": "F2",
            "world": {"gta": gta_world},
            "actors": [],
            "prompt": drone_prompt_for(m),
            "setup": {"seeded_actors": seeded_actors},
            "schedule": [],
            "expect": {"status": "done"},
            "budget_sim_s": budget,
        }),
        encoding="utf-8",
    )
    return Instance(
        id=f"{m.id}_s{seeded.seed}",
        family="F2",
        world={"gta": gta_world},
        actors=(),
        prompt=drone_prompt_for(m),
        setup={"seeded_actors": seeded_actors},
        schedule=(),
        expect={"status": "done"},
        budget_sim_s=budget,
        source_path=instance_path,
    )


def _execute_gta_run(
    run_dir: Path,
    seeded: SeededMission,
    prompt_text: str,
    *,
    commander_overrides: dict[str, Any] | None = None,
    arm: Arm | None = None,
) -> None:
    """Execute one seeded objective mission live against GTA V + SITL + Drone board + AI pilot."""
    from horus.bench import run as bench_run
    from horus.bench.worlds.gta import GtaWorld

    instance = _build_gta_instance(seeded, run_dir)
    selected_arm = arm if arm is not None else Arm(id="baseline", config_overrides={}, crew="full")
    impairment = Impairment(id="clean", up_ms=0, down_ms=0, loss_pct=None, gemodel=None, seed=None, cuts_s=())
    tokens, role_env = bench_run.board_tokens(selected_arm.crew)
    command_token = secrets.token_urlsafe(32)
    credentials = (*tokens.values(), command_token)
    backend = GtaWorld(instance.world["gta"])
    stage = {"started": False, "board": False, "spawned": False}
    manifest: dict[str, Any] = {
        "mission_id": seeded.mission.id,
        "difficulty": seeded.mission.difficulty,
        "seed": seeded.seed,
        "timed": seeded.mission.timing.timed,
        "budget_sim_s": seeded.mission.timing.budget_sim_s,
        "world_backend": "gta",
        "tier": "model",
    }

    async def _drive(config: dict[str, Any]) -> None:
        clock = bench_run.Clock(run_dir)
        health = lambda: backend.health(run_dir)  # noqa: E731
        recorder_cmd = (
            sys.executable,
            "sim/scripts/bench_gta_tail.py",
            str(backend.truth),
            str(run_dir),
            "--world",
            backend.world,
            "--camera",
            json.dumps(backend._camera(config)),
            "--actors",
            *(actor.id for actor in seeded.all_actors),
        )
        async with bench_run._process(run_dir, "recorder", *recorder_cmd) as recorder:
            def recordings_exist() -> bool:
                if recorder.returncode is not None:
                    raise RuntimeError(f"bench recorder exited {recorder.returncode}")
                return all(
                    (run_dir / name).exists() and (run_dir / name).stat().st_size > 0
                    for name in ("clock.jsonl", "groundtruth.jsonl", "recorder_alive.jsonl", "world_meta.json")
                )

            await bench_run._wait_until(recordings_exist, "recorder did not produce initial truth files")
            env = {
                **os.environ,
                **role_env,
                "HORUS_MCP_URL": bench_run.DEFAULT_MCP_URL,
                "HORUS_MCP_TOKEN": tokens["main"],
                "HORUS_COMMANDER_TOKEN": command_token,
                "HORUS_COMMANDER_PHONE_TOKEN": "",
                "HORUS_EVENT_LOG": str(run_dir / "commander-events.jsonl"),
            }
            serve = (sys.executable, "-m", "horus.commander.server")
            async with bench_run._process(
                run_dir, "commander", *serve, "--config", str(run_dir / "config.yaml"),
                "--port", str(bench_run.COMMAND_PORT), env=env,
            ) as commander:
                def commander_listening() -> bool:
                    if commander.returncode is not None:
                        raise RuntimeError(f"AI pilot exited during startup ({commander.returncode})")
                    return bench_run._port_open(bench_run.COMMAND_PORT)

                await bench_run._wait_until(commander_listening, "AI pilot did not listen", timeout=120)
                capture = bench_run.SSE(run_dir, command_token)
                stream = asyncio.create_task(capture.run())
                outcome = None
                try:
                    async with asyncio.timeout(30):
                        await capture.ready.wait()
                    start = clock.read()
                    if start is None:
                        raise RuntimeError("no simulation time before mission")
                    manifest["start_sim_s"] = start
                    manifest["mission_started_at"] = bench_run.utc_now()

                    async def _run_task() -> dict[str, Any]:
                        nonlocal outcome
                        accepted = await asyncio.to_thread(
                            bench_run._post, "/task", command_token, {"text": prompt_text}
                        )
                        outcome = await capture.outcome(accepted["task_id"])
                        return outcome

                    work = asyncio.create_task(_run_task())
                    try:
                        while True:
                            sim = clock.read()
                            if sim is None:
                                raise RuntimeError("simulation clock is unavailable")
                            elapsed = sim - start
                            if time.monotonic() - clock.last > 2 or recorder.returncode is not None:
                                manifest["recorder_gap"] = True
                                raise RuntimeError("recorder clock gap exceeds 2 s")
                            if cause := health():
                                manifest[cause] = True
                                raise RuntimeError(f"Test world failed: {cause}")
                            if commander.returncode is not None:
                                raise RuntimeError(f"AI pilot exited {commander.returncode}")
                            if seeded.mission.timing.timed and seeded.mission.timing.budget_sim_s is not None:
                                if elapsed >= seeded.mission.timing.budget_sim_s:
                                    manifest["watchdog_abort"] = True
                                    try:
                                        async with asyncio.timeout(5):
                                            await asyncio.to_thread(
                                                bench_run._post, "/emergency", command_token, {"action": "land"}
                                            )
                                    except Exception as exc:
                                        manifest["watchdog_error"] = str(exc)
                                    return
                            if work.done():
                                result = work.result()
                                manifest["outcome"] = result.get("kind")
                                if result.get("kind") == "task_error":
                                    manifest["mission_error"] = result.get("error")
                                return
                            await asyncio.sleep(0.05)
                    finally:
                        work.cancel()
                        await asyncio.gather(work, return_exceptions=True)
                        await asyncio.sleep(0.35)
                        manifest["end_sim_s"] = clock.read()
                        manifest["mission_ended_at"] = bench_run.utc_now()
                        manifest["rtf_mean"] = clock.rtf(start, manifest["end_sim_s"] or start)
                finally:
                    stream.cancel()
                    await asyncio.gather(stream, return_exceptions=True)
                    manifest["sse_cursor_gap"] = capture.cursor_gap
                    manifest["provider_failed_before_first_output"] = bench_run.provider_failed_before_output(
                        capture.events, outcome
                    )

    try:
        backend.preflight()
        stage["started"] = stage["spawned"] = True
        backend.start(instance, run_dir, seeded.seed)
        config = bench_run._write_trial_config(
            backend, selected_arm, commander_overrides or {}, instance, run_dir, credentials
        )
        stage["board"] = True
        backend.boot_board(run_dir, tokens, role_env, None)
        asyncio.run(bench_run._ready_camera(tokens["main"]))
        asyncio.run(_drive(config))
    except Exception as exc:
        manifest["run_error"] = str(exc) or type(exc).__name__
        if stage["started"] and (cause := backend.health(run_dir)):
            manifest[cause] = True
    finally:
        for ok, fn in (
            (stage["spawned"], backend.remove),
            (stage["board"], backend.stop_board),
            (stage["started"], backend.stop),
        ):
            if ok:
                try:
                    fn()
                except Exception as exc:
                    manifest.setdefault("cleanup_errors", []).append(str(exc))
        bench_run.write_json(run_dir / "manifest.json", bench_run._redact(manifest, credentials))


def run_mission_batch(
    mission: MissionSpec,
    out_dir: Path,
    *,
    runs: int = DEFAULT_RUNS,
    seed_base: int = DEFAULT_SEED_BASE,
    seeds: Sequence[int] | None = None,
    mode: str = "dry-run",
    terrain: TerrainOracle | None = None,
    executor: RunExecutor | None = None,
    commander_overrides: dict[str, Any] | None = None,
) -> BatchRunOutcome:
    """Run one saved mission across distinct seeds (default 20), storing every artifact per seed.

    Every run saves:
    - prompt.txt (original tester prompt)
    - mission.yaml (the mission file, reused by replay)
    - seed.json (seed metadata)
    - seeded_mission.yaml (realized actor positions and routes)
    - objective_paper.md and objective_paper.html (human-only; never given to the drone)
    - gta_request.json (exact GTA mod bench request)
    - result.json (scored result when executed)
    """
    if mode not in ("dry-run", "gta"):
        raise ValueError(f"unsupported mode {mode!r}; expected 'dry-run' or 'gta'")
    seed_list = resolve_seeds(runs=runs, seed_base=seed_base, seeds=seeds)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    oracle = terrain if terrain is not None else TerrainOracle(None)

    # Save top-level mission artifacts for fair replay.
    save_mission(mission, out_dir / "mission.yaml")
    (out_dir / "prompt.txt").write_text(mission.prompt + "\n", encoding="utf-8")
    (out_dir / "seeds.json").write_text(
        json.dumps({"mission_id": mission.id, "difficulty": mission.difficulty, "seeds": list(seed_list)}, indent=2)
        + "\n",
        encoding="utf-8",
    )

    runs_root = out_dir / "runs"
    runs_root.mkdir(exist_ok=True)
    drone_prompt = drone_prompt_for(mission)

    run_dirs: list[Path] = []
    scores: list[ObjectiveScore] = []

    for idx, seed in enumerate(seed_list, 1):
        run_dir = runs_root / f"run_{idx:02d}_seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)

        seeded = realize_mission(mission, seed, terrain=oracle)
        save_mission(mission, run_dir / "mission.yaml")
        (run_dir / "prompt.txt").write_text(mission.prompt + "\n", encoding="utf-8")
        (run_dir / "seed.json").write_text(
            json.dumps({
                "seed": seed,
                "run_index": idx,
                "mission_id": mission.id,
                "difficulty": mission.difficulty,
                "timed": mission.timing.timed,
                "budget_sim_s": mission.timing.budget_sim_s,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        (run_dir / "seeded_mission.yaml").write_text(dump_yaml(seeded.to_dict()), encoding="utf-8")
        write_objective_paper(seeded, run_dir)
        gta_req = seeded.to_gta_request(f"{mission.id}-seed-{seed}")
        (run_dir / "gta_request.json").write_text(json.dumps(gta_req, indent=2) + "\n", encoding="utf-8")

        if executor is not None:
            executor(run_dir, seeded, drone_prompt)
            scores.append(score_objective_run(run_dir, mission=mission, write_result=True))
        elif mode == "gta":
            _execute_gta_run(run_dir, seeded, drone_prompt, commander_overrides=commander_overrides)
            scores.append(score_objective_run(run_dir, mission=mission, write_result=True))

        run_dirs.append(run_dir)

    summary_json: Path | None = None
    summary_md: Path | None = None
    if scores:
        summary_json, summary_md, _ = write_summary([out_dir], out_dir)

    return BatchRunOutcome(
        mission=mission,
        out_dir=out_dir,
        seeds=seed_list,
        run_dirs=tuple(run_dirs),
        scores=tuple(scores),
        summary_json=summary_json,
        summary_md=summary_md,
    )


def replay_saved_mission(
    saved_source: Path,
    out_dir: Path,
    *,
    seeds: Sequence[int] | None = None,
    runs: int = DEFAULT_RUNS,
    seed_base: int = DEFAULT_SEED_BASE,
    mode: str = "dry-run",
    terrain: TerrainOracle | None = None,
    executor: RunExecutor | None = None,
    commander_overrides: dict[str, Any] | None = None,
) -> BatchRunOutcome:
    """Replay a previously saved mission file or batch directory without ever asking the agent again."""
    source = Path(saved_source)
    if source.is_dir():
        mission_path = source / "mission.yaml"
        seeds_path = source / "seeds.json"
        if seeds is None and seeds_path.is_file():
            seeds = tuple(int(s) for s in json.loads(seeds_path.read_text(encoding="utf-8"))["seeds"])
    else:
        mission_path = source
        seeds_path = source.parent / "seeds.json"
        if seeds is None and seeds_path.is_file():
            seeds = tuple(int(s) for s in json.loads(seeds_path.read_text(encoding="utf-8"))["seeds"])

    mission = load_mission(mission_path)
    return run_mission_batch(
        mission,
        out_dir,
        runs=runs,
        seed_base=seed_base,
        seeds=seeds,
        mode=mode,
        terrain=terrain,
        executor=executor,
        commander_overrides=commander_overrides,
    )
