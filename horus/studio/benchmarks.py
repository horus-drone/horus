"""Studio adapter for HORUS-Bench: discover suites and runs, launch headless jobs, serve scorecards.

This module is the only place the Studio learns about the benchmark. It reads the public HORUS-Bench
surface (suite YAML via :func:`horus.bench.spec.load_suite`, scorecards via
:func:`horus.bench.scorecard.build_scorecard`, comparisons via :func:`horus.bench.report.compare`) and
never mirrors suite ids, families, score columns or tiers. A new suite or a new score field therefore
shows up in HORUS Studio without a UI change.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from horus.bench.report import compare
from horus.bench.scorecard import build_scorecard, render_markdown, summarize_trials
from horus.bench.spec import load_suite
from horus.bench.worlds.base import ROOT
from horus.studio.proc import ManagedProcess

BENCH_ROOT = ROOT / "sim" / "logs" / "horus-bench"
SUITES_ROOT = ROOT / "bench" / "suites"
_PROTOCOL_URL = "https://github.com/horus-drone/horus/blob/main/bench/README.md"
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SECRET_LINE = re.compile(r"(?i)\b(token|api[_-]?key|secret|authorization)(\s*[=:]\s*)\S+")
_MEDIA_TYPES = {
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".log": "text/plain; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".yaml": "text/yaml; charset=utf-8",
    ".yml": "text/yaml; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
_ACTIVE = {"running", "stopping"}
ARTIFACT_MAX_BYTES = 8 * 1024 * 1024


class BenchProcess(Protocol):
    """The small part of ``horus.studio.proc.ManagedProcess`` this adapter needs."""

    def poll(self) -> int | None: ...

    def stop(self, timeout_s: float = 4.0) -> None: ...


ProcessFactory = Callable[[str, Sequence[str], Path], BenchProcess]


@dataclass
class BenchJob:
    id: str
    suite: str
    tier: str
    out: Path
    planned: int | None
    log_path: Path
    status: str = "running"  # running | stopping | done | failed | stopped
    completed: int = 0
    started_at: str = ""
    finished_at: str | None = None
    returncode: int | None = None
    error: str | None = None
    process: BenchProcess | None = field(default=None, repr=False)
    task: asyncio.Task[Any] | None = field(default=None, repr=False)
    spectator: dict[str, Any] | None = field(default=None, repr=False)
    spectator_task: asyncio.Task[Any] | None = field(default=None, repr=False)
    spectator_error: str | None = field(default=None, repr=False)

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "suite": self.suite,
            "tier": self.tier,
            "out": self.out.name,
            "status": self.status,
            "completed": self.completed,
            "planned": self.planned,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "returncode": self.returncode,
            "error": self.error,
            "log_tail": _tail(self.log_path),
            "spectator": self.spectator,
            "spectator_error": self.spectator_error,
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tail(path: Path, *, lines: int = 14, limit: int = 16_384) -> list[str]:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - limit))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    return [_SECRET_LINE.sub(r"\1\2***", line) for line in text.splitlines()[-lines:]]


def _media_type(path: Path) -> str:
    return _MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")


def _planned_trials(suite: Any) -> int | None:
    """Best-effort count of trials the CLI will attempt; ``None`` when the tier does not use trials."""
    if suite.tier == "governance":
        return None
    total = 0
    for instance in suite.instances:
        factor = 1
        if suite.tier == "scripted" and instance.setup.get("policy") == "F2-point":
            delays = instance.setup.get("delays_s", [instance.setup.get("delay_s", 0)])
            factor = len(delays) * int(instance.setup.get("placements", 1))
        total += len(suite.arms) * len(suite.impairments) * factor
    return total


def _count_trials(out: Path) -> int:
    """Count attempted trials, including replacements, without trusting CLI stdout."""
    if not out.is_dir():
        return 0
    return sum(1 for _ in out.rglob("manifest.json"))


def _trial_spectator(out: Path) -> dict[str, Any] | None:
    """Read the newest trial's ``spectator.json``; built-in trials publish their MJPEG endpoint there."""
    if not out.is_dir():
        return None
    newest: tuple[float, Path] | None = None
    for path in out.rglob("spectator.json"):
        try:
            stamp = path.stat().st_mtime
        except OSError:
            continue
        if newest is None or stamp > newest[0]:
            newest = (stamp, path)
    if newest is None:
        return None
    data = _read_json(newest[1])
    if not isinstance(data, dict) or not isinstance(data.get("url"), str):
        return None
    return {"trial": newest[1].parent.name, **data}


class BenchmarkStudio:
    """Read and launch the benchmark for HORUS Studio. One job at a time, no model knowledge."""

    def __init__(
        self,
        *,
        bench_root: Path | None = None,
        suites_root: Path | None = None,
        publish: Callable[[Mapping[str, Any]], Any] | None = None,
        session_active: Callable[[], bool] | None = None,
        process_factory: ProcessFactory | None = None,
        poll_interval_s: float = 1.0,
    ) -> None:
        self.bench_root = Path(bench_root) if bench_root is not None else BENCH_ROOT
        self.suites_root = Path(suites_root) if suites_root is not None else SUITES_ROOT
        self.publish = publish
        self.session_active = session_active or (lambda: False)
        self._process_factory = process_factory or self._default_process
        self._poll_interval_s = poll_interval_s
        self._job: BenchJob | None = None

    # ------------------------------------------------------------------ discovery

    @property
    def available(self) -> bool:
        return self.suites_root.is_dir()

    def suites(self) -> list[dict[str, Any]]:
        if not self.suites_root.is_dir():
            return []
        result: list[dict[str, Any]] = []
        for path in sorted(self.suites_root.rglob("*.yaml")):
            try:
                suite = load_suite(path)
            except Exception as exc:  # a broken suite must not break the page
                result.append({"id": path.stem, "path": path.relative_to(self.suites_root).as_posix(), "error": str(exc)})
                continue
            backends = sorted({instance.backend for instance in suite.instances})
            result.append({
                "id": suite.id,
                "path": path.relative_to(self.suites_root).as_posix(),
                "tier": suite.tier,
                "split": suite.split,
                "families": list(suite.families),
                "instances": len(suite.instances),
                "arms": [arm.id for arm in suite.arms],
                "impairments": [impairment.id for impairment in suite.impairments],
                "backend": backends[0] if len(backends) == 1 else ("mixed" if backends else "none"),
                "backends": backends,
                "n_per_condition": suite.n_per_condition,
                "tau": suite.tau,
                "planned_trials": _planned_trials(suite),
                "error": None,
            })
        return result

    def runs(self) -> list[dict[str, Any]]:
        if not self.bench_root.is_dir():
            return []
        entries: list[dict[str, Any]] = []
        for path in sorted(self.bench_root.iterdir(), key=lambda item: item.stat().st_mtime, reverse=True):
            if not path.is_dir() or path.name.startswith((".", "_")):
                continue
            has_campaign = (path / "campaign.json").is_file()
            has_plan = (path / "plan.jsonl").is_file()
            scored = sum(1 for _ in path.rglob("score.json"))
            if not (has_campaign or has_plan or scored or (path / "scorecard.json").is_file()):
                continue
            campaign = _read_json(path / "campaign.json") or {}
            entries.append({
                "id": path.name,
                "suite": campaign.get("suite"),
                "tier": campaign.get("tier"),
                "tau": campaign.get("tau"),
                "trials": scored,
                "attempted": campaign.get("attempted"),
                "valid": campaign.get("valid"),
                "excluded": campaign.get("excluded"),
                "has_scorecard": (path / "scorecard.json").is_file(),
                "has_compare": (path / "compare.html").is_file() or has_plan,
                "modified_utc": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
            })
        return entries

    def overview(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "bench_root": str(self.bench_root),
            "suites_root": str(self.suites_root),
            "protocol_url": _PROTOCOL_URL,
            "suites": self.suites(),
            "runs": self.runs(),
            "job": None if self._job is None else self._job.public(),
        }

    # ------------------------------------------------------------------ detail

    def run_detail(self, run_id: str) -> dict[str, Any]:
        run = self._run_dir(run_id)
        card = self._scorecard(run)
        return {
            "id": run.name,
            "scorecard": card,
            "markdown": render_markdown(card) if card is not None else None,
            "campaign": _read_json(run / "campaign.json"),
            "has_compare": (run / "compare.html").is_file() or (run / "plan.jsonl").is_file(),
            "has_report": (run / "report.html").is_file(),
        }

    def compare_html(self, run_id: str) -> str:
        run = self._run_dir(run_id)
        existing = run / "compare.html"
        if existing.is_file():
            return existing.read_text(encoding="utf-8")
        return compare(run)

    def compare_runs(self, run_ids: Sequence[str]) -> dict[str, Any]:
        """Side-by-side summary of past runs, using the same scorecard summary as a suite run."""
        unique = list(dict.fromkeys(run_id for run_id in run_ids if run_id))
        if not unique or len(unique) > 4:
            raise ValueError("choose between 1 and 4 runs")
        runs: list[dict[str, Any]] = []
        for run_id in unique:
            run = self._run_dir(run_id)
            card = self._scorecard(run)
            rows = card.get("trial_rows") if isinstance(card, dict) else None
            runs.append({
                "id": run.name,
                "suite": card.get("suite") if isinstance(card, dict) else None,
                "trials": len(rows) if isinstance(rows, list) else 0,
                "summary": summarize_trials(rows) if isinstance(rows, list) and rows else None,
                "cells": card.get("cells", {}) if isinstance(card, dict) else {},
            })
        return {"runs": runs}

    def artifact(self, run_id: str, relpath: str) -> tuple[bytes, str]:
        run = self._run_dir(run_id)
        relative = Path(relpath)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("artifact path must stay inside the run directory")
        target = (run / relative).resolve()
        if not target.is_relative_to(run.resolve()) or not target.is_file():
            raise ValueError("artifact not found")
        if target.stat().st_size > ARTIFACT_MAX_BYTES:
            raise ValueError("artifact is larger than 8 MiB")
        return target.read_bytes(), _media_type(target)

    # ------------------------------------------------------------------ job

    def job(self) -> dict[str, Any] | None:
        return None if self._job is None else self._job.public()

    def start(self, suite_id: str, *, family: str | None = None, limit: int | None = None) -> dict[str, Any]:
        if self._job is not None and self._job.status in _ACTIVE:
            raise ValueError("a benchmark run is already running")
        if self.session_active():
            raise ValueError("stop the active world session before running a benchmark")
        suite_path = self._suite_path(suite_id)
        suite = load_suite(suite_path)
        if limit is not None and limit <= 0:
            raise ValueError("limit must be a positive integer")

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        job_id = f"{suite.id}-{stamp}"
        out = self.bench_root / job_id
        suffix = 2
        while out.exists():
            out = self.bench_root / f"{job_id}-{suffix}"
            suffix += 1
        out = out.resolve()
        if not out.is_relative_to(self.bench_root.resolve()):
            raise ValueError("run directory must stay inside the benchmark root")

        argv = [sys.executable, "-m", "horus.bench.cli"]
        argv.append("governance" if suite.tier == "governance" else "run")
        argv.extend([str(suite_path), "--out", str(out)])
        # The governance command runs its enumerated cases; it has no family/limit flags.
        if suite.tier != "governance":
            if family:
                argv.extend(["--family", family])
            if limit is not None:
                argv.extend(["--limit", str(limit)])

        log_dir = self.bench_root / "_logs"
        log_path = log_dir / f"{out.name}.log"
        process = self._process_factory(f"horus-bench-{suite.id}", argv, log_path)
        job = BenchJob(
            id=out.name,
            suite=suite.id,
            tier=suite.tier,
            out=out,
            planned=_planned_trials(suite),
            log_path=log_path,
            started_at=_now(),
            process=process,
        )
        self._job = job
        self._publish({"kind": "bench_status", **job.public()})
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            job.task = loop.create_task(self._monitor(job))
            job.spectator_task = loop.create_task(self._watch_spectator(job))
        return job.public()

    def stop(self) -> dict[str, Any]:
        job = self._job
        if job is None or job.status not in _ACTIVE:
            return {"status": "idle"}
        job.status = "stopping"
        if job.spectator_task is not None:
            job.spectator_task.cancel()
            job.spectator_task = None
        self._publish({"kind": "bench_status", **job.public()})
        try:
            if job.process is not None:
                job.process.stop()
        finally:
            job.status = "stopped"
            job.spectator = None
            job.finished_at = _now()
            self._publish({"kind": "bench_status", **job.public()})
        return job.public()

    def close(self) -> None:
        if self._job is not None:
            for task in (self._job.spectator_task, self._job.task):
                if task is not None:
                    task.cancel()
            self._job.spectator_task = self._job.task = None
        if self._job is not None and self._job.status in _ACTIVE:
            self.stop()

    async def _watch_spectator(self, job: BenchJob) -> None:
        """Publish the current trial's built-in 3D MJPEG stream, when the backend has one."""
        try:
            while job.status in _ACTIVE:
                await asyncio.sleep(self._poll_interval_s)
                if job.status not in _ACTIVE:
                    continue
                found = _trial_spectator(job.out)
                if found is None or found == job.spectator:
                    continue
                job.spectator = found
                job.spectator_error = None
                self._publish({"kind": "bench_status", **job.public()})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            job.spectator_error = str(exc) or type(exc).__name__
            self._publish({"kind": "bench_status", **job.public()})

    def spectator_url(self) -> str:
        job = self._job
        if job is None or job.spectator is None or job.status not in _ACTIVE:
            return ""
        return str(job.spectator.get("url") or "")

    async def spectator_stream(self, *, fps: int = 25, view: str = ""):
        """Yield the active built-in bench spectator MJPEG chunks, if any; otherwise nothing."""
        url = self.spectator_url()
        if not url:
            return
        clamped = max(1, min(30, int(fps)))
        params = {"fps": str(clamped), "tof": "0"}
        if view:
            params["view"] = view
        import httpx

        try:
            async with httpx.AsyncClient(timeout=None, trust_env=False) as client:
                async with client.stream("GET", url, params=params) as reply:
                    if reply.status_code != 200:
                        return
                    async for chunk in reply.aiter_bytes():
                        if chunk:
                            yield chunk
        except (httpx.HTTPError, OSError):
            return

    async def _monitor(self, job: BenchJob) -> None:
        while job.status in _ACTIVE:
            await asyncio.sleep(self._poll_interval_s)
            self._refresh(job)
            if job.status not in _ACTIVE:
                return

    def _refresh(self, job: BenchJob) -> None:
        """Poll one job; separated from the loop so tests can drive it synchronously."""
        if job.process is None:
            return
        completed = _count_trials(job.out)
        changed = completed != job.completed
        job.completed = completed
        code = job.process.poll()
        if code is not None and job.status == "running":
            job.returncode = code
            job.status = "done" if code == 0 else "failed"
            job.spectator = None
            job.finished_at = _now()
            if code != 0 and job.error is None:
                tail = _tail(job.log_path, lines=3)
                job.error = tail[-1] if tail else f"horus-bench exited with {code}"
            self._publish({"kind": "bench_status", **job.public()})
        elif changed:
            self._publish({
                "kind": "bench_progress",
                "job_id": job.id,
                "completed": completed,
                "planned": job.planned,
                "status": job.status,
            })

    # ------------------------------------------------------------------ helpers

    def _default_process(self, name: str, argv: Sequence[str], log_path: Path) -> BenchProcess:
        process = ManagedProcess(name, argv, cwd=str(ROOT), log_path=log_path)
        process.start()
        return process

    def _publish(self, event: Mapping[str, Any]) -> None:
        if self.publish is None:
            return
        try:
            self.publish(dict(event))
        except Exception:
            pass

    def _suite_path(self, suite_id: str) -> Path:
        if not _ID_RE.fullmatch(suite_id):
            raise ValueError("invalid suite id")
        candidates = sorted(self.suites_root.rglob("*.yaml"))
        direct = [path for path in candidates if path.stem == suite_id]
        for path in direct:
            return path
        # Suite ids need not equal file names; fall back to the validated loader.
        for path in candidates:
            try:
                if load_suite(path).id == suite_id:
                    return path
            except Exception:
                continue
        raise ValueError(f"unknown suite {suite_id!r}")

    def _run_dir(self, run_id: str) -> Path:
        if not run_id or not _ID_RE.fullmatch(run_id):
            raise ValueError("invalid run id")
        path = self.bench_root / run_id
        if not path.is_dir():
            raise ValueError(f"unknown run {run_id!r}")
        return path.resolve()

    def _scorecard(self, run: Path) -> dict[str, Any] | None:
        stored = _read_json(run / "scorecard.json")
        if isinstance(stored, dict) and isinstance(stored.get("trial_rows"), list):
            return stored
        try:
            card = build_scorecard(run)
        except Exception:
            return None
        return card


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
