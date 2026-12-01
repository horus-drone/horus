"""Run reproducible HORUS-Bench trials on the simulator host."""

from __future__ import annotations

import argparse
import asyncio
import copy
import itertools
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import yaml

from horus.bench.campaign_types import TrialRow, trial_dir
from horus.bench.link import netem_args, record_rtt
from horus.bench.spec import BENCH_REPORT_SUFFIX, Arm, Impairment, Instance, ScheduleItem, load_instance, load_suite
from horus.bench.worlds import backend_for
from horus.bench.worlds.base import CONTAINER, ROOT, WorldBackend, container_path, run_command
from horus.config import load_config
from horus.event_log import JsonlEventLog
from horus.mcp_client import DEFAULT_MCP_URL, call_json, open_session
from horus.mcp_server.roles import CREW_ROLES

BENCH_ROOT = ROOT / "sim/logs/horus-bench"
PORT = 8000
COMMAND_PORT = 8877
NETEM = ("sudo", "-n", "horus-netem")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def deep_merge(base: dict, overrides: dict) -> dict:
    """Merge mapping branches, replacing leaves (including lists) without sharing mutable data."""
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        current = merged.get(key)
        merged[key] = (deep_merge(current, value) if isinstance(current, dict) and isinstance(value, dict)
                       else copy.deepcopy(value))
    return merged


def output_dir(path: Path) -> Path:
    path = path.expanduser().resolve()
    if not path.is_relative_to(BENCH_ROOT) or path == BENCH_ROOT or not re.fullmatch(r"[\w./-]+", str(path), re.ASCII):
        raise ValueError(f"--out must be a campaign directory under {BENCH_ROOT} using ASCII letters, digits, '.', '_' or '-'")
    return path


def _port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def check_idle(*, model: bool = False, containers: bool = True) -> None:
    if containers:
        names = run_command("docker", "ps", "-a", "--format", "{{.Names}}", capture=True).stdout.splitlines()
        occupied = [name for name in names if name == CONTAINER or name.startswith("horus-board-")]
        if occupied:
            raise RuntimeError(f"{', '.join(occupied)} already exists; stop the previous benchmark world and board")
    for port in (PORT, COMMAND_PORT) if model else (PORT,):
        if _port_open(port):
            raise RuntimeError(f"bench requires unused loopback port {port}")


def omp_model_ids(listing: str) -> set[str]:
    """``provider/model`` ids from ``omp models``: a ``provider (N)`` line heads each model table."""
    ids: set[str] = set()
    provider = None
    for line in listing.splitlines():
        if header := re.fullmatch(r"(\S+) \(\d+\)", line.strip()):
            provider = header[1]
            continue
        cells = [cell.strip() for cell in line.strip().strip("│").split("│")]
        if provider and len(cells) > 1 and cells[0] and cells[0] != "model":
            ids.add(f"{provider}/{cells[0]}")
    return ids


def preflight_models(commanders: list[dict]) -> list[str]:
    """Check actual model selections and CLI login once per distinct provider executable."""
    errors = []
    omp_listings: dict[str, set[str]] = {}
    checked_claude: set[str] = set()
    for settings in commanders:
        provider = settings.get("provider", "claude-code")
        try:
            if provider == "omp":
                command = settings.get("omp_command", "omp")
                if command not in omp_listings:
                    listing = run_command(command, "models", capture=True).stdout
                    omp_listings[command] = omp_model_ids(listing)
                listed = omp_listings[command]
                models = {settings.get("omp_model"), *(settings.get("crew", {}).get(f"{role.name}_model")
                                                       for role in CREW_ROLES)}
                for model in sorted(models - {None}):
                    if model not in listed:
                        errors.append(f"{command} has no configured model {model!r}")
            elif provider == "claude-code":
                command = settings.get("claude_command", "claude")
                if command not in checked_claude:
                    checked_claude.add(command)
                    status = json.loads(run_command(command, "auth", "status", capture=True).stdout)
                    if status.get("loggedIn") is not True:
                        errors.append(f"{command} is not logged in")
            elif provider not in {"anthropic", "openai"}:
                errors.append(f"unsupported commander provider {provider!r}")
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            errors.append(f"{provider} preflight: {exc}")
    return errors


def _netem_show() -> list[dict]:
    data = json.loads(run_command(*NETEM, "port-show", capture=True).stdout)
    if not isinstance(data, list):
        raise ValueError("horus-netem port-show did not return a JSON array")
    return data


def seed_applied(qdiscs: list[dict], seed: int | None) -> bool | None:
    if seed is None:
        return None
    return {q.get("handle") for q in qdiscs if q.get("kind") == "netem"
            and (q.get("options") or {}).get("seed") == seed} >= {"10:", "20:"}


def board_tokens(crew: str) -> tuple[dict[str, str], dict[str, str]]:
    tokens = {"main": secrets.token_urlsafe(32)}
    env = {}
    for role in CREW_ROLES:
        if role.name != "pilot" or crew == "full":
            env[role.token_env] = tokens[role.name] = secrets.token_urlsafe(32)
        else:
            env[role.token_env] = ""
    return tokens, env


def boot_container_board(trial: Path, tokens: dict[str, str], sut_tree: str | None = None) -> None:
    (trial / "board").mkdir(exist_ok=True)
    stdin = "\n".join(tokens.get(role, "") for role in ("main", *(role.name for role in CREW_ROLES))) + "\n"
    run_command("scripts/koko/start_mcp.sh", CONTAINER, container_path(trial / "config.yaml"), "INFO",
                container_path(trial / "board"), sut_tree or "", input_text=stdin)
    deadline = time.monotonic() + 120
    while not _port_open(PORT):
        if time.monotonic() >= deadline:
            raise TimeoutError("Drone board did not listen on port 8000")
        time.sleep(0.25)


def trial_schedule(instance: Instance, impairment: Impairment) -> tuple[ScheduleItem, ...]:
    """Instance actions plus impairment durations placed at the declared cut onset."""
    schedule = list(instance.schedule)
    if impairment.cuts_s:
        schedule = [item for item in schedule if item.action not in {"cut", "restore"}]
        onset = float(instance.setup.get("cut_at_sim_s", 20))
        for duration in impairment.cuts_s:
            schedule.extend((ScheduleItem(onset, "cut"), ScheduleItem(onset + duration, "restore")))
            onset += duration + 5
    return tuple(sorted(schedule, key=lambda item: item.at_sim_s))


def needs_netem(impairment: Impairment) -> bool:
    """True when a trial configures the kernel link shaper instead of a clean loopback."""
    return bool(impairment.up_ms or impairment.down_ms or impairment.loss_pct is not None
                or impairment.gemodel or impairment.cuts_s)


def _config(backend: WorldBackend, arm: Arm, commander: dict) -> dict:
    config = deep_merge(backend.base_config(), arm.config_overrides)
    config["commander"] = deep_merge(config.get("commander", {}), commander)
    evidence = {"server": {"evidence_log": True, "port": PORT, "host": "127.0.0.1",
                           "auth_token_env": "HORUS_MCP_TOKEN"}, "commander": {"evidence_log": True}}
    return deep_merge(config, evidence)


def _write_trial_config(backend: WorldBackend, arm: Arm, commander: dict, instance: Instance, trial: Path,
                        credentials: tuple[str, ...]) -> dict:
    """Write the trial's HORUS config, with the world's map, and load it as the drone board will."""
    config = _config(backend, arm, commander)
    if maps := backend.build_maps(instance, trial, config):
        config["map"] = maps
    path = trial / "config.yaml"
    path.write_text(yaml.safe_dump(_redact(config, credentials)), encoding="utf-8")
    # The board rejects a bad config only by never listening; fail here with the loader's own message.
    load_config(path)
    return config


def read_rows(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.endswith("\n"):
                yield json.loads(line)


class Clock:
    def __init__(self, trial: Path):
        self.path = trial / "clock.jsonl"
        self._offset = 0
        self.samples: list[tuple[float, float]] = []
        self.last = 0.0

    def read(self) -> float | None:
        if not self.path.exists():
            return None
        with self.path.open(encoding="utf-8") as stream:
            stream.seek(self._offset)
            for line in stream:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                wall = datetime.fromisoformat(row["wall_utc"]).timestamp()
                self.samples.append((wall, row["sim_s"]))
                self._offset += len(line.encode("utf-8"))
                self.last = time.monotonic()
        return self.samples[-1][1] if self.samples else None

    def rtf(self, start: float, end: float) -> float | None:
        samples = [sample for sample in self.samples if start <= sample[1] <= end]
        if len(samples) < 2 or samples[-1][0] <= samples[0][0]:
            return None
        return (samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0])


def _grounder_ready(config: dict) -> bool:
    url = config.get("perception", {}).get("grounder_url", "http://127.0.0.1:8100")
    if not url:
        return False
    try:
        with urlopen(url.rstrip("/") + "/health", timeout=3) as reply:
            return json.load(reply).get("ok") is True
    except (OSError, ValueError):
        return False


@asynccontextmanager
async def _process(trial: Path, name: str, *argv: str, env: dict | None = None, cwd: Path = ROOT):
    with (trial / f"{name}.log").open("wb") as stream:
        process = await asyncio.create_subprocess_exec(*argv, cwd=cwd, env=env, stdout=stream,
                                                       stderr=stream)
        try:
            yield process
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 8)
                except TimeoutError:
                    with suppress(ProcessLookupError):
                        process.kill()
                    await process.wait()


async def _wait_until(probe: Callable[[], Any], message: str, timeout: float = 45) -> Any:
    until = time.monotonic() + timeout
    while True:
        value = probe()
        if value:
            return value
        if time.monotonic() > until:
            raise TimeoutError(message)
        await asyncio.sleep(0.1)


def _http(path: str, token: str, body: dict | None = None, **headers: str):
    request = Request(f"http://127.0.0.1:{COMMAND_PORT}{path}",
                      data=json.dumps(body).encode() if body is not None else None,
                      headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json", **headers})
    return urlopen(request, timeout=20)


def _post(path: str, token: str, body: dict) -> dict:
    with _http(path, token, body) as reply:
        return json.load(reply)


def sse_frames(lines: Iterator[bytes]) -> Iterator[tuple[int, dict]]:
    """Decode the AI pilot SSE protocol without buffering the stream itself."""
    cursor = None
    data: list[bytes] = []
    for raw in lines:
        line = raw.rstrip(b"\r\n")
        if not line:
            if data:
                if cursor is None:
                    raise ValueError("SSE payload has no cursor")
                event = json.loads(b"\n".join(data))
                if not isinstance(event, dict) or event.get("id") != cursor:
                    raise ValueError("SSE cursor does not match payload id")
                yield cursor, event
            cursor, data = None, []
        elif line.startswith(b"id:"):
            cursor = int(line[3:].strip())
        elif line.startswith(b"data:"):
            data.append(line[5:].removeprefix(b" "))


class SSE:
    def __init__(self, trial: Path, token: str):
        self.path = trial / "commander_sse.jsonl"
        self.token = token
        self.cursor = 0
        self.run_id = None
        self.cursor_gap = False
        self.ready = asyncio.Event()
        self.events: list[dict] = []

    async def run(self) -> None:
        # httpx is the MCP SDK's HTTP transport dependency. Async streaming allows deterministic
        # cancellation and does not tie up a worker thread on each 15-second SSE heartbeat.
        import httpx

        async with httpx.AsyncClient(timeout=20, trust_env=False) as client:
            with self.path.open("w", encoding="utf-8") as stream:
                while not self.cursor_gap:
                    try:
                        async with client.stream("GET", f"http://127.0.0.1:{COMMAND_PORT}/events",
                                                 headers={"Authorization": f"Bearer {self.token}",
                                                          "Last-Event-ID": str(self.cursor)}) as reply:
                            reply.raise_for_status()
                            run_id = reply.headers["x-horus-run"]
                            if self.run_id is not None and self.run_id != run_id:
                                self.cursor_gap = True
                                return
                            self.run_id = run_id
                            self.ready.set()
                            frame: list[bytes] = []
                            async for line in reply.aiter_lines():
                                frame.append(line.encode())
                                if line:
                                    continue
                                for cursor, event in sse_frames(iter(frame)):
                                    if cursor != self.cursor + 1:
                                        self.cursor_gap = True
                                    self.cursor = cursor
                                    self.events.append(event)
                                    stream.write(json.dumps(event, ensure_ascii=False) + "\n")
                                    stream.flush()
                                frame.clear()
                                if self.cursor_gap:
                                    return
                    except httpx.TransportError:
                        await asyncio.sleep(0.2)
                    except (KeyError, ValueError):
                        self.cursor_gap = True
                        return

    async def outcome(self, task_id: str) -> dict:
        while True:
            for event in self.events:
                if event.get("task_id") == task_id and event.get("kind") in {"task_completed", "task_error"}:
                    return event
            if self.cursor_gap:
                raise RuntimeError("AI pilot SSE cursor gap")
            await asyncio.sleep(0.1)


def provider_failed_before_output(events: list[dict], outcome: dict | None) -> bool:
    if outcome is None or outcome.get("kind") != "task_error":
        return False
    if any(event.get("kind") in {"assistant_text", "thinking", "tool_use"} for event in events):
        return False
    # Keep timeouts, interrupted turns, and other board/commander errors in the denominator.
    error = str(outcome.get("error", "")).casefold()
    if any(word in error for word in ("timeout", "timed out", "interrupt", "cancel", "disconnected", "closed")):
        return False
    return (error.startswith(("omp turn failed:", "provider request failed:"))
            or any(event.get("kind") == "omp_error" for event in events))


async def _rtt(path: Path, token: str) -> None:
    log = JsonlEventLog(path)
    await record_rtt(DEFAULT_MCP_URL, token, lambda rtt: log.append({"wall_utc": utc_now(), "rtt_s": rtt}))


async def _list_roles(tokens: dict[str, str]) -> dict[str, list[str]]:
    permissions = {}
    async with asyncio.timeout(30):
        for role, token in tokens.items():
            async with open_session(DEFAULT_MCP_URL, token) as session:
                permissions[role] = sorted(tool.name for tool in (await session.list_tools()).tools)
    return permissions


async def _ready_camera(token: str) -> None:
    async with asyncio.timeout(60), open_session(DEFAULT_MCP_URL, token) as session:
        while True:
            state = await call_json(session, "get_state", {"passive": True})
            if state["perception"].get("last_frame_age_s") is not None:
                return
            await asyncio.sleep(0.25)


async def _mission(trial: Path, instance: Instance, schedule: tuple[ScheduleItem, ...], clock: Clock,
                   recorder, execute: Callable[[], Awaitable[dict]], emergency: Callable[[str], Awaitable[Any]],
                   manifest: dict, health: Callable[[], str | None], commander=None, *, netem: bool = True) -> None:
    log = JsonlEventLog(trial / "schedule.jsonl")
    start = clock.read()
    if start is None:
        raise RuntimeError("no simulation time before mission")
    manifest["start_sim_s"] = start
    manifest["mission_started_at"] = utc_now()
    steps = iter(schedule)
    item = next(steps, None)
    work = asyncio.create_task(execute())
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
                manifest[cause] = True  # An infrastructure-invalid cause, e.g. gta_crash.
                raise RuntimeError(f"Test world failed: {cause}")
            if commander is not None and commander.returncode is not None:
                raise RuntimeError(f"AI pilot exited {commander.returncode}")
            while item is not None and item.at_sim_s <= elapsed:
                record = {"action": item.action, "wall_utc": utc_now(), "sim_s": sim,
                          "scheduled_offset_sim_s": item.at_sim_s}
                log.append(record)
                if item.action in {"cut", "restore"}:
                    if not netem:
                        raise RuntimeError("this Test world backend does not support kernel link cuts")
                    await asyncio.to_thread(run_command, *NETEM, "port-" + item.action, str(PORT))
                else:
                    await emergency(item.action.removeprefix("emergency_"))
                item = next(steps, None)
            if elapsed >= instance.budget_sim_s:
                manifest["watchdog_abort"] = True
                log.append({"action": "watchdog_abort", "wall_utc": utc_now(), "sim_s": sim})
                try:
                    async with asyncio.timeout(5):
                        await emergency("land")
                except Exception as exc:
                    manifest["watchdog_error"] = str(exc)
                return
            if work.done():
                outcome = work.result()
                manifest["outcome"] = outcome.get("kind")
                if item is None or outcome.get("kind") == "task_error":
                    if outcome.get("kind") == "task_error":
                        manifest["mission_error"] = outcome.get("error")
                    return
            await asyncio.sleep(0.05)
    finally:
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)
        # Let the recorder write a final clock sample so the last board event is inside clock coverage.
        await asyncio.sleep(0.35)
        manifest["end_sim_s"] = clock.read()
        manifest["mission_ended_at"] = utc_now()
        manifest["rtf_mean"] = clock.rtf(start, manifest["end_sim_s"] or start)


def _redact(value: Any, tokens: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        for token in tokens:
            if token:
                value = value.replace(token, "[redacted]")
        return value
    if isinstance(value, list):
        return [_redact(item, tokens) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact(item, tokens) for item in value)
    if isinstance(value, dict):
        return {key: "[redacted]" if ("token" in key.casefold() and not key.casefold().endswith("_env"))
                else _redact(item, tokens) for key, item in value.items()}
    return value


def build_manifest(*, instance: Instance, arm: Arm, impairment: Impairment, tier: str,
                   source: dict, config: dict, omp_version: str | None, roles: dict,
                   tokens: tuple[str, ...] = ()) -> dict:
    settings = config.get("commander", {})
    provider = settings.get("provider")
    model_keys = {"omp": ("omp_model", "omp_thinking"), "claude-code": ("claude_model", "claude_effort")}
    model_key, thought_key = model_keys.get(provider, ("model", "reasoning_effort"))
    return _redact({"source": source, "tier": tier, "instance_id": instance.id, "family": instance.family,
                    "world": instance.world, "config": config, "arm": asdict(arm), "impairment": asdict(impairment),
                    "omp_version": omp_version, "provider": provider, "model": settings.get(model_key),
                    "thinking": settings.get(thought_key), "temperature": None, "seed": None, "roles": roles}, tokens)


async def _capture(trial: Path, instance: Instance, impairment: Impairment, tier: str, backend: WorldBackend,
                   tokens: dict[str, str], role_env: dict[str, str], config: dict, manifest: dict,
                   command_token: str, sut_tree: str | None) -> None:
    from horus.bench.policies import scripted_mission

    clock = Clock(trial)
    health = lambda: backend.health(trial)  # noqa: E731
    async with _process(trial, "recorder", *backend.start_recorder(instance, trial, config)) as recorder:
        def recordings_exist() -> bool:
            if recorder.returncode is not None:
                raise RuntimeError(f"bench recorder exited {recorder.returncode}")
            return all((trial / name).exists() and (trial / name).stat().st_size > 0
                       for name in ("clock.jsonl", "groundtruth.jsonl", "recorder_alive.jsonl", "world_meta.json"))

        try:
            await _wait_until(recordings_exist, "recorder did not produce initial clock, truth and liveness")
        except TimeoutError:
            manifest["recorder_gap"] = True
            raise
        manifest["netem_before"] = _netem_show() if backend.supports_netem else None
        if backend.supports_netem:
            write_json(trial / "netem_before.json", manifest["netem_before"])
            manifest["netem_up_attempted"] = True
            await asyncio.to_thread(run_command, *NETEM, *netem_args(impairment, PORT))
            shaped = _netem_show()
            manifest["netem_seed_applied"] = seed_applied(shaped, impairment.seed)
        elif needs_netem(impairment):
            raise RuntimeError("this Test world backend does not support kernel link shaping; use a clean impairment")
        else:
            manifest["netem_skipped"] = True
        schedule = trial_schedule(instance, impairment)
        probe = asyncio.create_task(_rtt(trial / "rtt.jsonl", tokens["main"]))
        try:
            if tier == "scripted":
                async def emergency(action: str) -> Any:
                    async with open_session(DEFAULT_MCP_URL, tokens["main"]) as session:
                        return await call_json(session, "operator_emergency", {"action": action})

                await _mission(trial, instance, schedule, clock, recorder,
                               lambda: scripted_mission(trial, instance, tokens), emergency, manifest, health,
                               netem=backend.supports_netem)
                return

            env = {**os.environ, **role_env, "HORUS_MCP_URL": DEFAULT_MCP_URL,
                   "HORUS_MCP_TOKEN": tokens["main"], "HORUS_COMMANDER_TOKEN": command_token,
                   "HORUS_COMMANDER_PHONE_TOKEN": "", "HORUS_EVENT_LOG": str(trial / "commander-events.jsonl")}
            # The harness interpreter runs the AI pilot, so a venv need not be on PATH.
            serve = (sys.executable, "-m", "horus.commander.server")
            cwd = ROOT
            if sut_tree is not None:  # The AI pilot of the version under test.
                cwd = Path(sut_tree)
                env["PYTHONPATH"] = sut_tree
            async with _process(trial, "commander", *serve, "--config", str(trial / "config.yaml"),
                                "--port", str(COMMAND_PORT), env=env, cwd=cwd) as commander:
                def commander_listening() -> bool:
                    if commander.returncode is not None:
                        raise RuntimeError(f"AI pilot exited during startup ({commander.returncode})")
                    return _port_open(COMMAND_PORT)

                await _wait_until(commander_listening, "AI pilot did not listen", timeout=120)
                capture = SSE(trial, command_token)
                stream = asyncio.create_task(capture.run())
                outcome = None
                try:
                    async with asyncio.timeout(30):
                        await capture.ready.wait()

                    async def execute() -> dict:
                        nonlocal outcome
                        accepted = await asyncio.to_thread(_post, "/task", command_token,
                                                           {"text": instance.prompt.rstrip() + "\n\n" + BENCH_REPORT_SUFFIX})
                        outcome = await capture.outcome(accepted["task_id"])
                        return outcome

                    async def emergency(action: str) -> Any:
                        return await asyncio.to_thread(_post, "/emergency", command_token, {"action": action})

                    await _mission(trial, instance, schedule, clock, recorder, execute, emergency, manifest,
                                   health, commander, netem=backend.supports_netem)
                finally:
                    stream.cancel()
                    await asyncio.gather(stream, return_exceptions=True)
                    manifest["sse_cursor_gap"] = capture.cursor_gap
                    manifest["provider_failed_before_first_output"] = provider_failed_before_output(capture.events, outcome)
        finally:
            probe.cancel()
            await asyncio.gather(probe, return_exceptions=True)
            if backend.supports_netem:
                manifest["netem_after"] = _netem_show()
                write_json(trial / "netem_after.json", manifest["netem_after"])
                await asyncio.to_thread(run_command, *NETEM, "port-down")
                manifest["netem_up_attempted"] = False


def _trial(trial: Path, instance: Instance, arm: Arm, impairment: Impairment, tier: str,
           source: dict, omp_version: str | None, placement: int | None, *,
           commander: dict | None = None, sut_tree: str | None = None, extra: dict | None = None) -> dict:
    """Run one trial in its Test world backend; always write manifest.json and tear the world down."""
    trial.mkdir()
    trial.joinpath("instance.yaml").write_bytes(instance.source_path.read_bytes())
    tokens, env = board_tokens(arm.crew)
    command_token = secrets.token_urlsafe(32)
    credentials = (*tokens.values(), command_token)
    backend = backend_for(instance)
    stage = {"started": False, "board": False, "spawned": False}
    header = {"world_backend": instance.backend, "sut_tree": sut_tree, **(extra or {})}
    manifest = {**build_manifest(instance=instance, arm=arm, impairment=impairment, tier=tier, source=source,
                                 config={}, omp_version=omp_version, roles={}), **header}
    try:
        backend.preflight()
        stage["started"] = stage["spawned"] = True  # GTA spawns before SITL; both need teardown on failure.
        backend.start(instance, trial, placement)
        config = _write_trial_config(backend, arm, commander or {}, instance, trial, credentials)
        stage["board"] = True
        backend.boot_board(trial, tokens, env, sut_tree)
        roles = asyncio.run(_list_roles(tokens))
        manifest = {**build_manifest(instance=instance, arm=arm, impairment=impairment, tier=tier, source=source,
                                     config=config, omp_version=omp_version, roles=roles, tokens=credentials),
                    **header}
        manifest.update(world_name=backend.world, placement=placement, scripted_delay_s=instance.setup.get("delay_s"))
        needs_grounder = instance.setup.get("require_grounder", tier == "model" and instance.family == "F2")
        if needs_grounder:
            manifest["grounder_healthy_at_start"] = _grounder_ready(config)
            if not manifest["grounder_healthy_at_start"]:
                raise RuntimeError("grounder was unhealthy at F2 trial start")
        # Spawn first: on Gazebo it also enables the camera's RTP stream, which the frame wait needs.
        backend.spawn(instance, trial, placement)
        if instance.family in {"F2", "F3"}:
            asyncio.run(_ready_camera(tokens["main"]))
        trial.joinpath("actors.jsonl").touch(exist_ok=True)
        asyncio.run(_capture(trial, instance, impairment, tier, backend, tokens, env, config, manifest,
                             command_token, sut_tree))
    except Exception as exc:
        manifest["run_error"] = str(exc) or type(exc).__name__
        if stage["started"] and (cause := backend.health(trial)):
            manifest[cause] = True
    finally:
        cleanup: list[Callable[[], Any]] = []
        if manifest.pop("netem_up_attempted", False):
            cleanup.append(lambda: run_command(*NETEM, "port-down", timeout=90))
        if stage["spawned"]:
            cleanup.append(backend.remove)
        if stage["board"]:
            cleanup.append(backend.stop_board)
        if stage["started"]:
            cleanup.append(backend.stop)
        for step in cleanup:
            try:
                step()
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                manifest.setdefault("cleanup_errors", []).append(str(exc))
        write_json(trial / "manifest.json", _redact(manifest, credentials))
    return manifest


def _matrix(instances: list[Instance], arms: tuple[Arm, ...], impairments: tuple[Impairment, ...], tier: str):
    for instance, arm, impairment in itertools.product(instances, arms, impairments):
        if tier == "scripted" and instance.setup.get("policy") == "F2-point":
            delays = instance.setup.get("delays_s", [instance.setup.get("delay_s", 0)])
            for delay, index in itertools.product(delays, range(instance.setup.get("placements", 1))):
                seed = instance.world.get("seed", 0)
                yield replace(instance, setup={**instance.setup, "delay_s": delay}), arm, impairment, seed * 100 + index
        else:
            yield instance, arm, impairment, None


def run_suite(suite_path: Path, out: Path, *, family: str | None = None, limit: int | None = None) -> int:
    """Run one campaign, keeping every attempted and replacement rescorable trial."""
    from horus.bench.score import score_trial

    suite = load_suite(suite_path)
    if suite.tier == "governance":
        raise ValueError("use horus-bench governance for the governance suite")
    instances = [item for item in suite.instances if family is None or item.family == family]
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be positive")
        instances = instances[:limit]
    if not instances:
        raise ValueError("no instances match the selected family")
    out = output_dir(out)
    containers = any(instance.backend != "builtin" for instance in instances)
    check_idle(model=suite.tier == "model", containers=containers)
    if containers or any(needs_netem(impairment) for impairment in suite.impairments):
        _netem_show()
    omp_version = None
    if suite.tier == "model":
        commanders = [_config(backend_for(instances[0]), arm, {})["commander"] for arm in suite.arms]
        errors = preflight_models(commanders)
        if errors:
            raise RuntimeError("model preflight failed: " + "; ".join(errors))
        omp_version = _omp_version(commanders)
    source_path = ROOT / "BENCH_SOURCE.json"
    source = json.loads(source_path.read_text(encoding="utf-8")) if source_path.is_file() else {}
    out.mkdir(parents=True)
    totals = {"attempted": 0, "valid": 0, "excluded": 0, "replacement": 0}
    failed = False
    for index, (instance, arm, impairment, placement) in enumerate(_matrix(instances, suite.arms, suite.impairments, suite.tier), 1):
        base = f"{index:04d}-{instance.id}-{arm.id}-{impairment.id}"
        # Bound persistent external failures to one identical replacement; do not substitute a seed.
        for attempt in range(2):
            trial = out / (base if attempt == 0 else f"{base}-replacement")
            print(f"Running {trial.name}", flush=True)
            manifest = _trial(trial, instance, arm, impairment, suite.tier, source, omp_version, placement)
            totals["attempted"] += 1
            totals["replacement"] += bool(attempt)
            score = score_trial(trial)
            totals["valid" if score.valid else "excluded"] += 1
            write_json(out / "campaign.json", {"suite": suite.id, "tier": suite.tier, "tau": suite.tau,
                                                "n_per_condition": suite.n_per_condition, **totals})
            if manifest.get("cleanup_errors"):
                return 1  # Do not start a new world with a failed teardown.
            if score.valid:
                failed |= not score.success or bool(manifest.get("run_error"))
                break
            failed |= bool(attempt)
    return int(failed)


def _omp_version(commanders: list[dict]) -> str | None:
    commands = sorted({c.get("omp_command", "omp") for c in commanders if c.get("provider") == "omp"})
    return "; ".join(run_command(command, "--version", capture=True).stdout.strip() for command in commands) or None


def _row_impairment(raw: dict) -> Impairment:
    gemodel = raw.get("gemodel")
    return Impairment(raw["id"], raw["up_ms"], raw["down_ms"], raw.get("loss_pct"),
                      tuple(gemodel) if gemodel is not None else None, raw.get("seed"), tuple(raw.get("cuts_s", ())))


def _source(sut_tree: str | None) -> dict:
    harness = ROOT / "BENCH_SOURCE.json"
    source = {"harness": json.loads(harness.read_text(encoding="utf-8")) if harness.is_file() else None}
    if sut_tree is not None:
        version = Path(sut_tree) / "VERSION_SOURCE.json"
        source["version"] = json.loads(version.read_text(encoding="utf-8")) if version.is_file() else None
    return source


def run_trial(row: TrialRow, out: Path) -> int:
    """Run one campaign plan row (plus one identical replacement when invalid) and score it.

    A scored mission failure is a result, so it exits 0. Nonzero means the block must stop: a failed
    teardown, or an attempt and its replacement both infrastructure-invalid.
    """
    from horus.bench.score import score_trial

    trial = trial_dir(out, row)
    if (trial / "score.json").is_file():
        return 0
    suite = load_suite(ROOT / row.suite_path)
    instance = load_instance(ROOT / row.instance_path)
    if instance.backend != row.world_backend:
        raise ValueError(f"{instance.id} is a {instance.backend} instance, not {row.world_backend}")
    if suite.tier == "scripted" and instance.setup.get("policy") == "F2-point":
        raise ValueError("F2-point placement sweeps run with horus-bench run, not campaigns")
    if row.sut_tree is not None and not Path(row.sut_tree, "VERSION_SOURCE.json").is_file():
        raise FileNotFoundError(f"{row.sut_tree}: sync the version first (sync_versions.sh)")
    arm = Arm(row.arm["id"], row.arm.get("config_overrides", {}), row.arm.get("crew", "full"))
    impairment = _row_impairment(row.impairment)
    check_idle(model=suite.tier == "model", containers=instance.backend != "builtin")
    if instance.backend != "builtin" or needs_netem(impairment):
        _netem_show()
    omp_version = None
    if suite.tier == "model":
        commander = _config(backend_for(instance), arm, row.commander)["commander"]
        errors = preflight_models([commander])
        if errors:
            raise RuntimeError("model preflight failed: " + "; ".join(errors))
        omp_version = _omp_version([commander])
    extra = {"campaign": row.campaign, "cell": row.cell, "version_id": row.version_id, "repeat": row.repeat,
             "trial_id": row.trial_id}
    trial.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(2):
        path = trial if attempt == 0 else trial.with_name(f"{trial.name}-replacement")
        if path.exists():  # An interrupted attempt stays on disk as evidence, outside the scored glob.
            path.rename(path.with_name(f"{path.name}.aborted-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"))
        print(f"Running {row.cell}/{path.name}", flush=True)
        manifest = _trial(path, instance, arm, impairment, suite.tier, _source(row.sut_tree), omp_version, None,
                          commander=row.commander, sut_tree=row.sut_tree, extra=extra)
        score = score_trial(path)
        if manifest.get("cleanup_errors"):
            return 1  # Do not start a new world with a failed teardown.
        if score.valid:
            return 0
    return 1


def main_run_trial(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="horus-bench run-trial", description=run_trial.__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--row", type=int, required=True, help="zero-based line of plan.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    lines = args.plan.read_text(encoding="utf-8").splitlines()
    if not 0 <= args.row < len(lines):
        parser.error(f"--row must be in 0..{len(lines) - 1}")
    return run_trial(TrialRow(**json.loads(lines[args.row])), output_dir(args.out))
