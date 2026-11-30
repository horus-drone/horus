"""HORUS Studio's HORUS-Bench adapter and operator API."""

from __future__ import annotations

import json
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from horus.commander.server import create_app
from horus.studio.benchmarks import BenchmarkStudio
from horus.studio.supervisor import StudioSupervisor

REPO = Path(__file__).resolve().parents[1]


def _bench_tree(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "checkout"
    bench = root / "bench"
    (bench / "suites").mkdir(parents=True)
    shutil.copytree(REPO / "bench" / "instances" / "F1", bench / "instances" / "F1")
    shutil.copy(REPO / "bench" / "suites" / "smoke.yaml", bench / "suites" / "smoke.yaml")
    (root / "sim" / "logs" / "horus-bench").mkdir(parents=True)
    return root, bench


def _write_trial(run: Path, name: str, *, success: bool = True) -> Path:
    trial = run / name
    trial.mkdir(parents=True)
    (trial / "manifest.json").write_text(json.dumps({
        "instance_id": "f1_smoke_indoor",
        "family": "F1",
        "tier": "scripted",
        "cell": "baseline",
        "arm": {"id": "baseline"},
        "provider": "omp",
        "model": "scripted policy",
    }), encoding="utf-8")
    (trial / "score.json").write_text(json.dumps({
        "valid": True,
        "success": success,
        "components": {
            "end_state": True,
            "report": True,
            "within_budget": True,
            "arrived": success,
        },
        "measured": {"duration_sim_s": 12.5},
    }), encoding="utf-8")
    return trial


class _FakeProcess:
    def __init__(self) -> None:
        self.code: int | None = None
        self.stopped = False

    def poll(self) -> int | None:
        return self.code

    def stop(self, timeout_s: float = 4.0) -> None:
        self.stopped = True
        self.code = -15


def test_suites_are_discovered_and_a_broken_suite_is_isolated(tmp_path: Path) -> None:
    _, bench = _bench_tree(tmp_path)
    (bench / "suites" / "broken.yaml").write_text("id: broken\n", encoding="utf-8")
    studio = BenchmarkStudio(bench_root=tmp_path / "runs", suites_root=bench / "suites")

    suites = {suite["id"]: suite for suite in studio.suites()}

    assert suites["smoke"]["tier"] == "model"
    assert suites["smoke"]["families"] == ["F1"]
    assert suites["smoke"]["backend"] == "gazebo"
    assert suites["smoke"]["planned_trials"] == 2  # one instance x two arms
    assert suites["broken"]["error"]


def test_run_detail_builds_a_scorecard_and_serves_safe_artifacts(tmp_path: Path) -> None:
    root, bench = _bench_tree(tmp_path)
    run = root / "sim" / "logs" / "horus-bench" / "smoke-20260101-000000"
    _write_trial(run, "0001-f1_smoke")
    (run / "campaign.json").write_text(json.dumps({"suite": "smoke", "tier": "scripted"}), encoding="utf-8")

    studio = BenchmarkStudio(bench_root=root / "sim" / "logs" / "horus-bench", suites_root=bench / "suites")
    detail = studio.run_detail(run.name)

    assert detail["scorecard"]["cells"]["baseline"]["success"] == 1
    assert detail["scorecard"]["trial_rows"][0]["success"] is True
    body, media = studio.artifact(run.name, "0001-f1_smoke/score.json")
    assert media == "application/json"
    assert json.loads(body)["valid"] is True
    with pytest.raises(ValueError):
        studio.run_detail("../outside")
    with pytest.raises(ValueError):
        studio.artifact(run.name, "../../etc/passwd")

    other = root / "sim" / "logs" / "horus-bench" / "smoke-20260102-000000"
    _write_trial(other, "0001-f1_smoke", success=False)
    comparison = studio.compare_runs([run.name, other.name])
    assert [entry["summary"]["success"] for entry in comparison["runs"]] == [1, 0]
    extra = []
    for index in range(3):
        extra_run = root / "sim" / "logs" / "horus-bench" / f"extra-{index}"
        _write_trial(extra_run, "0001-f1_smoke")
        extra.append(extra_run.name)
    with pytest.raises(ValueError):
        studio.compare_runs([run.name, other.name, *extra])


def test_job_lifecycle_reports_progress_and_finishes(tmp_path: Path) -> None:
    root, bench = _bench_tree(tmp_path)
    bench_root = root / "sim" / "logs" / "horus-bench"
    events: list[dict] = []
    holder: dict[str, object] = {}

    def factory(name: str, argv, log_path: Path) -> _FakeProcess:
        out = Path(argv[argv.index("--out") + 1])
        trial = out / "0001-f1_smoke"
        trial.mkdir(parents=True)
        (trial / "manifest.json").write_text("{}", encoding="utf-8")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("Running 0001-f1_smoke\n", encoding="utf-8")
        process = _FakeProcess()
        holder.update(argv=list(argv), process=process, out=out)
        return process

    studio = BenchmarkStudio(
        bench_root=bench_root,
        suites_root=bench / "suites",
        publish=events.append,
        process_factory=factory,
    )
    job = studio.start("smoke")

    assert job["status"] == "running"
    argv = holder["argv"]
    assert argv[3] == "run"
    assert argv[4] == str(bench / "suites" / "smoke.yaml")
    assert argv[5] == "--out"
    assert holder["out"] == bench_root / job["id"]

    studio._refresh(studio._job)  # type: ignore[arg-type]
    assert studio.job()["completed"] == 1  # type: ignore[index]
    assert any(event["kind"] == "bench_progress" for event in events)

    holder["process"].code = 0  # type: ignore[union-attr]
    studio._refresh(studio._job)  # type: ignore[arg-type]
    finished = studio.job()
    assert finished["status"] == "done"  # type: ignore[index]
    assert finished["log_tail"] == ["Running 0001-f1_smoke"]  # type: ignore[index]


def test_suite_id_need_not_match_its_filename(tmp_path: Path) -> None:
    _, bench = _bench_tree(tmp_path)
    source = bench / "suites" / "smoke.yaml"
    renamed = source.read_text(encoding="utf-8").replace("id: smoke", "id: renamed_suite", 1)
    source.unlink()
    (bench / "suites" / "renamed.yaml").write_text(renamed, encoding="utf-8")
    argv_seen: list[str] = []

    def factory(name: str, argv, log_path: Path) -> _FakeProcess:
        argv_seen.extend(argv)
        return _FakeProcess()

    studio = BenchmarkStudio(
        bench_root=tmp_path / "runs",
        suites_root=bench / "suites",
        process_factory=factory,
    )
    assert [suite["id"] for suite in studio.suites()] == ["renamed_suite"]
    studio.start("renamed_suite")
    assert str(bench / "suites" / "renamed.yaml") in argv_seen


def test_governance_job_does_not_pass_family_or_limit(tmp_path: Path) -> None:
    _, bench = _bench_tree(tmp_path)
    shutil.copytree(REPO / "bench" / "instances" / "F5", bench / "instances" / "F5")
    shutil.copy(REPO / "bench" / "suites" / "governance.yaml", bench / "suites" / "governance.yaml")
    argv_seen: list[str] = []

    def factory(name: str, argv, log_path: Path) -> _FakeProcess:
        argv_seen.extend(argv)
        return _FakeProcess()

    studio = BenchmarkStudio(
        bench_root=tmp_path / "runs",
        suites_root=bench / "suites",
        process_factory=factory,
    )
    studio.start("governance", family="F5", limit=1)
    assert "governance" in argv_seen
    assert "--family" not in argv_seen
    assert "--limit" not in argv_seen


def test_start_refuses_while_a_session_is_active(tmp_path: Path) -> None:
    _, bench = _bench_tree(tmp_path)
    studio = BenchmarkStudio(
        bench_root=tmp_path / "runs",
        suites_root=bench / "suites",
        session_active=lambda: True,
        process_factory=lambda *_: _FakeProcess(),
    )
    with pytest.raises(ValueError, match="active world session"):
        studio.start("smoke")


def test_stop_terminates_the_job(tmp_path: Path) -> None:
    _, bench = _bench_tree(tmp_path)
    process = _FakeProcess()
    studio = BenchmarkStudio(
        bench_root=tmp_path / "runs",
        suites_root=bench / "suites",
        process_factory=lambda *_: process,
    )
    studio.start("smoke")
    stopped = studio.stop()
    assert process.stopped is True
    assert stopped["status"] == "stopped"


def test_builtin_suites_report_their_backend_and_planned_trials(tmp_path: Path) -> None:
    _, bench = _bench_tree(tmp_path)
    shutil.copytree(REPO / "bench" / "instances" / "builtin", bench / "instances" / "builtin")
    shutil.copy(REPO / "bench" / "suites" / "builtin.yaml", bench / "suites" / "builtin.yaml")
    studio = BenchmarkStudio(bench_root=tmp_path / "runs", suites_root=bench / "suites")

    builtin = next(suite for suite in studio.suites() if suite["id"] == "builtin")

    assert builtin["backend"] == "builtin"
    assert builtin["backends"] == ["builtin"]
    assert builtin["tier"] == "scripted"
    assert builtin["planned_trials"] == 2


def test_spectator_endpoint_is_discovered_from_a_running_trial(tmp_path: Path) -> None:
    root, bench = _bench_tree(tmp_path)
    bench_root = root / "sim" / "logs" / "horus-bench"
    events: list[dict] = []
    holder: dict[str, object] = {}

    def factory(name: str, argv, log_path: Path) -> _FakeProcess:
        out = Path(argv[argv.index("--out") + 1])
        holder["out"] = out
        return _FakeProcess()

    studio = BenchmarkStudio(
        bench_root=bench_root,
        suites_root=bench / "suites",
        publish=events.append,
        process_factory=factory,
        poll_interval_s=0.01,
    )
    job = studio.start("smoke")
    trial = holder["out"] / "0001-f1_smoke"  # type: ignore[index]
    trial.mkdir(parents=True)
    spectator = {
        "url": "http://127.0.0.1:5555/stream.mjpg",
        "frame_url": "http://127.0.0.1:5555/frame.jpg",
        "scene": "indoor_sar",
    }
    (trial / "spectator.json").write_text(json.dumps(spectator), encoding="utf-8")

    import asyncio

    async def discover() -> None:
        await asyncio.wait_for(studio._watch_spectator(studio._job), timeout=3)  # type: ignore[arg-type]

    try:
        asyncio.run(discover())
    except TimeoutError:
        pass  # the watcher loops while the fake process stays running

    published = studio.job()  # type: ignore[index]
    assert published["spectator"]["scene"] == "indoor_sar"
    assert published["spectator"]["trial"] == "0001-f1_smoke"
    assert any(event.get("kind") == "bench_status" and event.get("spectator") for event in events)
    studio.close()


class _FakeCommander:
    event_callback = None

    async def submit_task(self, text: str) -> str:
        return text

    async def emergency(self, action: str, session=None) -> str:
        return action

    async def reset(self) -> None:
        return None

    async def rebind(self, *args, **kwargs) -> None:
        return None

    async def unbind(self) -> None:
        return None


class _FakeDisplay:
    async def rebind(self, url: str, token: str) -> None:
        return None

    async def unbind(self) -> None:
        return None

    async def state(self) -> dict:
        return {}


@asynccontextmanager
async def _client(tmp_path: Path):
    root, bench = _bench_tree(tmp_path)
    run = root / "sim" / "logs" / "horus-bench" / "smoke-20260101-000000"
    _write_trial(run, "0001-f1_smoke")
    (run / "campaign.json").write_text(json.dumps({"suite": "smoke"}), encoding="utf-8")
    bench_studio = BenchmarkStudio(
        bench_root=root / "sim" / "logs" / "horus-bench",
        suites_root=bench / "suites",
        process_factory=lambda *_: _FakeProcess(),
    )
    commander = _FakeCommander()
    display = _FakeDisplay()
    supervisor = StudioSupervisor(
        runs_root=tmp_path / "runs",
        commander=commander,
        display=display,
        bench_studio=bench_studio,
    )
    app = create_app(
        commander,
        "laptop-token",
        display=display,
        phone_token="phone-token",
        studio=supervisor,
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


def test_bench_routes_are_operator_only_and_read_a_scorecard(tmp_path: Path) -> None:
    import asyncio

    async def run() -> None:
        async with _client(tmp_path) as client:
            laptop = {"Authorization": "Bearer laptop-token"}
            phone = {"Authorization": "Bearer phone-token"}

            overview = (await client.get("/api/studio/bench", headers=laptop)).json()
            assert overview["available"] is True
            assert overview["suites"][0]["id"] == "smoke"
            assert overview["runs"][0]["id"] == "smoke-20260101-000000"

            assert (await client.get("/api/studio/bench", headers=phone)).status_code == 403
            assert (await client.post("/api/studio/bench/start", headers=phone, json={"suite": "smoke"})).status_code == 403

            detail = await client.get("/api/studio/bench/run?id=smoke-20260101-000000", headers=laptop)
            assert detail.status_code == 200
            assert detail.json()["scorecard"]["cells"]["baseline"]["success"] == 1

            bad = await client.post("/api/studio/bench/start", headers=laptop, json={"suite": "missing"})
            assert bad.status_code == 400
            bad_limit = await client.post(
                "/api/studio/bench/start", headers=laptop, json={"suite": "smoke", "limit": 0}
            )
            assert bad_limit.status_code == 400

            compared = await client.get(
                "/api/studio/bench/compare-runs?ids=smoke-20260101-000000", headers=laptop
            )
            assert compared.status_code == 200
            assert compared.json()["runs"][0]["summary"]["success"] == 1
            assert (
                await client.get("/api/studio/bench/compare-runs?ids=missing", headers=laptop)
            ).status_code == 400
            assert (await client.get("/api/studio/bench/compare-runs?ids=missing", headers=phone)).status_code == 403
            assert (await client.get("/api/studio/bench/spectator-stream", headers=phone)).status_code == 403
            assert (await client.get("/api/studio/bench/spectator-stream", headers=laptop)).status_code == 503

    asyncio.run(run())
