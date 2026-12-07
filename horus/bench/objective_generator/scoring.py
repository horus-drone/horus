"""Offline multi-objective scorer for GTA V objective-generator runs (timed and untimed)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from horus.bench.geometry import (
    Bounds,
    Camera,
    actor_bounds,
    camera_from_meta,
    camera_pose,
    iou,
    project_box,
)
from horus.bench.score import Clock, Truth, _frame_wall, read_jsonl, result_obj
from horus.bench.worlds.base import read_world_meta

from .schema import MissionSpec, ObjectiveSpec, SuccessRule, load_mission

Row = dict[str, Any]

OBJECTIVE_REPORT_SUFFIX = (
    'When you are finished searching, end your final answer with one line:\n'
    'OBJECTIVE_REPORT {"status": "done", "answers": ['
    '{"description": "...", "north_m": ..., "east_m": ..., "frame_id": ..., '
    '"track_id": ..., "bbox": [x1, y1, x2, y2], "sim_s": ..., '
    '"track_samples": [{"frame_id": ..., "track_id": ..., "north_m": ..., "east_m": ..., "sim_s": ...}]}'
    ']}'
)

_CAMERA_TOOLS = frozenset({
    "get_frame",
    "list_candidates",
    "point",
    "capture_snapshot",
    "lock_target",
    "approach_target",
    "follow_target",
})


@dataclass(frozen=True, slots=True)
class ObjectiveVerdict:
    """True/false evaluation of one mission objective against GTA V truth."""

    objective_id: str
    found: bool
    matched_answer_index: int | None
    proof_used: str | None
    timing_mode: str
    reason: str
    error_m: float | None = None
    iou: float | None = None
    sighting_sim_s: float | None = None
    track_duration_s: float | None = None


@dataclass(frozen=True, slots=True)
class ObjectiveScore:
    """Complete score for one seeded objective mission run."""

    mission_id: str
    difficulty: str
    seed: int | None
    timed: bool
    budget_sim_s: float | None
    valid: bool
    invalid_reason: str | None
    drone_said_done: bool
    timed_out: bool
    objectives_found: int
    objectives_total: int
    score: float
    wrong_picks: int
    duration_sim_s: float | None
    per_objective: tuple[ObjectiveVerdict, ...]
    report: Row | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mission_id": self.mission_id,
            "difficulty": self.difficulty,
            "seed": self.seed,
            "timed": self.timed,
            "budget_sim_s": self.budget_sim_s,
            "valid": self.valid,
            "invalid_reason": self.invalid_reason,
            "drone_said_done": self.drone_said_done,
            "timed_out": self.timed_out,
            "objectives_found": self.objectives_found,
            "objectives_total": self.objectives_total,
            "score": self.score,
            "wrong_picks": self.wrong_picks,
            "duration_sim_s": self.duration_sim_s,
            "per_objective": [asdict(item) for item in self.per_objective],
            "report": self.report,
        }


def _num(value: Any) -> float | None:
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def parse_objective_report(text: str) -> Row | None:
    """Parse the last anchored OBJECTIVE_REPORT line from the drone's final response."""
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip().split(maxsplit=1)[:1] == ["OBJECTIVE_REPORT"]
    ]
    if not lines:
        return None
    try:
        payload = json.loads(lines[-1][len("OBJECTIVE_REPORT"):].strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    status = payload.get("status")
    if status not in ("done", "aborted", "not_found"):
        return None
    answers = payload.get("answers", [])
    if not isinstance(answers, list) or any(not isinstance(item, dict) for item in answers):
        return None
    return {"status": status, "answers": answers}


def _extract_report(run_dir: Path) -> tuple[Row | None, float | None]:
    """Read OBJECTIVE_REPORT from report.json, commander_sse.jsonl, or commander-events.jsonl."""
    direct = run_dir / "report.json"
    if direct.is_file():
        data = json.loads(direct.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("answers"), list):
            return data, _num(data.get("reported_sim_s"))

    clock = Clock(read_jsonl(run_dir / "clock.jsonl"))
    sse = read_jsonl(run_dir / "commander_sse.jsonl")
    done_row = next((row for row in reversed(sse) if row.get("kind") in ("task_completed", "task_error")), None)
    if done_row is not None:
        result = done_row.get("result")
        text = result if isinstance(result, str) else (result.get("text") if isinstance(result, dict) else None)
        if isinstance(text, str):
            parsed = parse_objective_report(text)
            if parsed is not None:
                return parsed, clock.time(done_row)

    commander = read_jsonl(run_dir / "commander-events.jsonl")
    for row in reversed(commander):
        if row.get("kind") == "final_result" and not row.get("role") and isinstance(row.get("text"), str):
            parsed = parse_objective_report(row["text"])
            if parsed is not None:
                return parsed, clock.time(row)

    return None, None


class _RunEvidence:
    """Indexed GTA V truth, camera intrinsics, and board camera observations for one run."""

    def __init__(self, run_dir: Path, mission: MissionSpec) -> None:
        self.run_dir = run_dir
        self.mission = mission
        self.manifest: Row = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.clock = Clock(read_jsonl(run_dir / "clock.jsonl"))
        self.truth = Truth(read_jsonl(run_dir / "groundtruth.jsonl"))
        self.board = read_jsonl(run_dir / "board" / "events.jsonl")
        self.world_meta = read_world_meta(run_dir)
        self.camera: Camera = camera_from_meta(self.world_meta)
        self.bounds: dict[str, Bounds] = actor_bounds(self.world_meta)

        self.start_sim_s = _num(self.manifest.get("start_sim_s"))
        if self.start_sim_s is None and self.truth.times:
            self.start_sim_s = self.truth.times[0]
        self.end_sim_s = _num(self.manifest.get("end_sim_s"))
        if self.end_sim_s is None and self.truth.times:
            self.end_sim_s = self.truth.times[-1]

        # Timed mission cutoff: nothing after start_sim_s + budget_sim_s counts.
        self.cutoff_sim_s: float | None = None
        if mission.timing.timed and mission.timing.budget_sim_s is not None and self.start_sim_s is not None:
            self.cutoff_sim_s = self.start_sim_s + mission.timing.budget_sim_s

        # Index board frames by frame_id for fast camera proof lookup.
        self.frames_by_id: dict[int, list[tuple[float | None, Row, Row]]] = {}
        for row in self.board:
            if row.get("tool") not in _CAMERA_TOOLS:
                continue
            payload = result_obj(row.get("result"))
            fid = payload.get("frame_id")
            if type(fid) is int and fid >= 0:
                sim_t = self._frame_sim_time(row, payload)
                self.frames_by_id.setdefault(fid, []).append((sim_t, row, payload))

    def _frame_sim_time(self, row: Row, payload: Row) -> float | None:
        direct = _num(payload.get("sim_s"))
        if direct is not None:
            return direct
        fw = _frame_wall(row, payload)
        if fw is not None:
            t = self.clock.at(fw)
            if t is not None:
                return t
        return self.clock.time(row)

    def within_budget(self, sim_s: float | None) -> bool:
        if sim_s is None:
            return False
        if self.start_sim_s is not None and sim_s < self.start_sim_s - 0.5:
            return False
        if self.cutoff_sim_s is not None and sim_s > self.cutoff_sim_s + 1e-6:
            return False
        return True

    def projections_at(self, sim_s: float) -> dict[str, tuple[float, float, float, float] | None] | None:
        poses = self.truth.at(sim_s)
        cam = camera_pose(poses)
        if cam is None:
            return None
        out: dict[str, tuple[float, float, float, float] | None] = {}
        for name, box_bounds in self.bounds.items():
            if name in poses:
                out[name] = project_box(cam, poses[name], box_bounds, self.camera)
        return out

    def drone_distance_to(self, sim_s: float, actor_id: str) -> float | None:
        poses = self.truth.at(sim_s)
        drone = poses.get("horus_iris")
        actor = poses.get(actor_id)
        if drone is None or actor is None or len(drone) < 3 or len(actor) < 3:
            return None
        return math.dist(drone[:3], actor[:3])

    def resolve_camera_box(self, sample: Mapping[str, Any]) -> tuple[float | None, list[float] | None, tuple[float, float] | None]:
        """Resolve (sim_s, pixel_box, pixel_point) from a sample referencing frame_id/track_id/bbox/point_norm."""
        fid = sample.get("frame_id")
        explicit_sim = _num(sample.get("sim_s"))

        sim_t = explicit_sim
        frame_w = float(self.camera.width)
        frame_h = float(self.camera.height)
        resolved_box: list[float] | None = None

        if type(fid) is int and fid in self.frames_by_id:
            # Prefer the last recorded entry for this frame_id.
            entries = self.frames_by_id[fid]
            tid = sample.get("track_id")
            for cand_sim, row, payload in reversed(entries):
                if sim_t is None:
                    sim_t = cand_sim
                tool = row.get("tool")
                frame_w = float(_num(payload.get("width")) or self.camera.width)
                frame_h = float(_num(payload.get("height")) or self.camera.height)
                if tid is not None:
                    candidates = payload.get("candidate_table", []) if tool != "point" else [payload.get("candidate", {})]
                    for cand in candidates:
                        if isinstance(cand, dict) and cand.get("id") == tid:
                            cand_box = cand.get("bbox")
                            if isinstance(cand_box, list) and len(cand_box) == 4:
                                cw = float(_num(cand.get("frame_width")) or frame_w)
                                ch = float(_num(cand.get("frame_height")) or frame_h)
                                resolved_box = _scale_box(cand_box, cw, ch, self.camera.width, self.camera.height)
                                if explicit_sim is None and tool == "point":
                                    fw = _frame_wall(row, cand)
                                    t_cand = self.clock.at(fw) if fw is not None else None
                                    if t_cand is not None:
                                        sim_t = t_cand
                                break
                    if resolved_box is not None:
                        break
                # Check lock_target / approach_target bbox_norm if track_id matches or omitted.
                lock_box = payload.get("bbox_norm")
                if isinstance(lock_box, list) and len(lock_box) == 4 and (tid is None or payload.get("track_id") == tid):
                    resolved_box = [
                        float(lock_box[0]) * self.camera.width,
                        float(lock_box[1]) * self.camera.height,
                        float(lock_box[2]) * self.camera.width,
                        float(lock_box[3]) * self.camera.height,
                    ]
                    break

        if resolved_box is None:
            raw_box = sample.get("bbox")
            if isinstance(raw_box, list) and len(raw_box) == 4 and all(_num(v) is not None for v in raw_box):
                vals = [float(v) for v in raw_box]
                if max(vals) <= 1.0 and min(vals) >= 0.0:
                    resolved_box = [
                        vals[0] * self.camera.width,
                        vals[1] * self.camera.height,
                        vals[2] * self.camera.width,
                        vals[3] * self.camera.height,
                    ]
                else:
                    resolved_box = _scale_box(vals, frame_w, frame_h, self.camera.width, self.camera.height)

        point_px: tuple[float, float] | None = None
        raw_pt = sample.get("point_norm")
        if isinstance(raw_pt, list) and len(raw_pt) == 2 and all(_num(v) is not None for v in raw_pt):
            point_px = (float(raw_pt[0]) * self.camera.width, float(raw_pt[1]) * self.camera.height)

        return sim_t, resolved_box, point_px


def _scale_box(box: Sequence[float], src_w: float, src_h: float, dst_w: int, dst_h: int) -> list[float]:
    sx = dst_w / src_w if src_w > 0 else 1.0
    sy = dst_h / src_h if src_h > 0 else 1.0
    return [float(box[0]) * sx, float(box[1]) * sy, float(box[2]) * sx, float(box[3]) * sy]


def _check_map_spot_at(
    ev: _RunEvidence,
    sample: Mapping[str, Any],
    obj: ObjectiveSpec,
    fallback_sim_s: float | None,
) -> tuple[bool, float | None, float | None, str]:
    north = _num(sample.get("north_m"))
    east = _num(sample.get("east_m"))
    if north is None or east is None:
        return False, None, None, "missing_map_coordinates"

    sim_s = _num(sample.get("sim_s"))
    if sim_s is None:
        # For static objectives, fall back to report time or end of valid window.
        if not obj.is_dynamic:
            sim_s = fallback_sim_s if fallback_sim_s is not None else ev.end_sim_s
            if ev.cutoff_sim_s is not None and sim_s is not None:
                sim_s = min(sim_s, ev.cutoff_sim_s)
        else:
            sim_s = fallback_sim_s

    if not ev.within_budget(sim_s):
        return False, None, sim_s, "outside_time_budget"

    assert sim_s is not None
    poses = ev.truth.at(sim_s)
    actor_pose = poses.get(obj.id)
    if actor_pose is None or len(actor_pose) < 2:
        return False, None, sim_s, "missing_ground_truth"

    # Groundtruth is ENU: [east, north, up, ...].
    true_north, true_east = float(actor_pose[1]), float(actor_pose[0])
    err_m = math.hypot(north - true_north, east - true_east)
    if err_m <= obj.success.accuracy_m:
        return True, round(err_m, 3), sim_s, "ok"
    return False, round(err_m, 3), sim_s, f"position_error_{err_m:.2f}m_exceeds_{obj.success.accuracy_m:g}m"


def _check_camera_at(
    ev: _RunEvidence,
    sample: Mapping[str, Any],
    obj: ObjectiveSpec,
) -> tuple[bool, float | None, float | None, str]:
    sim_s, box, point_px = ev.resolve_camera_box(sample)
    if box is None and point_px is None:
        return False, None, sim_s, "missing_camera_evidence"
    if not ev.within_budget(sim_s):
        return False, None, sim_s, "outside_time_budget"

    assert sim_s is not None
    if obj.success.max_range_m is not None:
        d_m = ev.drone_distance_to(sim_s, obj.id)
        if d_m is None or d_m > obj.success.max_range_m:
            return False, None, sim_s, "exceeded_max_camera_range"

    projections = ev.projections_at(sim_s)
    if projections is None:
        return False, None, sim_s, "missing_camera_truth"
    expected_box = projections.get(obj.id)
    if expected_box is None:
        return False, 0.0, sim_s, "objective_not_in_frame"

    if box is not None:
        target_iou = iou(box, expected_box)
        best_other = max(
            (iou(box, other_box) for name, other_box in projections.items() if name != obj.id and other_box is not None),
            default=0.0,
        )
        if target_iou >= obj.success.min_iou and target_iou > best_other + 0.05:
            return True, round(target_iou, 3), sim_s, "ok"
        if best_other >= target_iou:
            return False, round(target_iou, 3), sim_s, "matched_wrong_actor_or_lookalike"
        return False, round(target_iou, 3), sim_s, f"iou_{target_iou:.2f}_below_{obj.success.min_iou:g}"

    # Point-only camera proof: point must land inside the true projected box and not uniquely another.
    assert point_px is not None
    px, py = point_px
    in_target = expected_box[0] <= px <= expected_box[2] and expected_box[1] <= py <= expected_box[3]
    if not in_target:
        return False, None, sim_s, "point_outside_objective_box"
    return True, None, sim_s, "ok"


def _check_single_sighting(
    ev: _RunEvidence,
    sample: Mapping[str, Any],
    obj: ObjectiveSpec,
    fallback_sim_s: float | None,
) -> tuple[bool, str | None, float | None, float | None, float | None, str]:
    """Check one sighting sample against obj.success.proof.

    Returns (passed, proof_used, error_m, box_iou, sim_s, reason).
    """
    rule: SuccessRule = obj.success
    if rule.proof == "map_spot":
        ok, err_m, sim_s, reason = _check_map_spot_at(ev, sample, obj, fallback_sim_s)
        return ok, ("map_spot" if ok else None), err_m, None, sim_s, reason
    if rule.proof == "camera":
        ok, box_iou, sim_s, reason = _check_camera_at(ev, sample, obj)
        return ok, ("camera" if ok else None), None, box_iou, sim_s, reason
    if rule.proof == "both":
        c_ok, box_iou, c_sim, c_reason = _check_camera_at(ev, sample, obj)
        m_ok, err_m, m_sim, m_reason = _check_map_spot_at(ev, sample, obj, c_sim or fallback_sim_s)
        ok = c_ok and m_ok
        reason = "ok" if ok else (c_reason if not c_ok else m_reason)
        return ok, ("both" if ok else None), err_m, box_iou, c_sim or m_sim, reason
    # "either"
    c_ok, box_iou, c_sim, c_reason = _check_camera_at(ev, sample, obj)
    if c_ok:
        return True, "camera", None, box_iou, c_sim, "ok"
    m_ok, err_m, m_sim, m_reason = _check_map_spot_at(ev, sample, obj, fallback_sim_s)
    if m_ok:
        return True, "map_spot", err_m, box_iou, m_sim, "ok"
    return False, None, err_m, box_iou, m_sim or c_sim, f"camera:{c_reason};map:{m_reason}"


def _evaluate_track(
    ev: _RunEvidence,
    answer: Mapping[str, Any],
    obj: ObjectiveSpec,
    fallback_sim_s: float | None,
) -> tuple[bool, str | None, float | None, float | None, float | None, float | None, str]:
    """Evaluate a sustained-tracking objective (`timing == 'track'`).

    One sighting is never enough: the objective must be verified across at least
    `obj.success.duration_s` seconds with bounded gaps and sufficient coverage.
    """
    rule = obj.success
    required_s = rule.duration_s or 0.0
    samples: list[Mapping[str, Any]] = []

    raw_samples = answer.get("track_samples")
    if isinstance(raw_samples, list) and raw_samples:
        samples = [item for item in raw_samples if isinstance(item, Mapping)]
    elif isinstance(answer.get("frame_ids"), list) and answer["frame_ids"]:
        tid = answer.get("track_id")
        samples = [{"frame_id": fid, "track_id": tid} for fid in answer["frame_ids"] if type(fid) is int]
    else:
        # Also allow collecting board camera frames if track_start_sim_s / track_end_sim_s and track_id are given.
        t0 = _num(answer.get("track_start_sim_s"))
        t1 = _num(answer.get("track_end_sim_s"))
        tid = answer.get("track_id")
        if t0 is not None and t1 is not None and tid is not None:
            for fid, entries in ev.frames_by_id.items():
                for sim_t, _, _ in entries:
                    if sim_t is not None and t0 - 0.25 <= sim_t <= t1 + 0.25:
                        samples.append({"frame_id": fid, "track_id": tid, "sim_s": sim_t})
                        break

    if len(samples) < 2:
        return False, None, None, None, None, 0.0, "insufficient_track_samples"

    verified: list[tuple[float, str | None, float | None, float | None]] = []
    total_valid_window = 0
    for sample in samples:
        ok, proof_used, err_m, box_iou, sim_s, _ = _check_single_sighting(ev, sample, obj, fallback_sim_s)
        if sim_s is not None and ev.within_budget(sim_s):
            total_valid_window += 1
        if ok and sim_s is not None:
            verified.append((sim_s, proof_used, err_m, box_iou))

    if len(verified) < 2:
        return False, None, None, None, None, 0.0, "insufficient_verified_sightings"

    verified.sort(key=lambda item: item[0])
    # Find the longest contiguous run whose consecutive gaps do not exceed rule.max_gap_s.
    best_span = 0.0
    best_segment: list[tuple[float, str | None, float | None, float | None]] = []
    seg_start = 0
    for idx in range(1, len(verified)):
        if verified[idx][0] - verified[idx - 1][0] > rule.max_gap_s + 1e-6:
            seg = verified[seg_start:idx]
            span = seg[-1][0] - seg[0][0]
            if span > best_span:
                best_span = span
                best_segment = seg
            seg_start = idx
    tail = verified[seg_start:]
    if tail[-1][0] - tail[0][0] >= best_span:
        best_span = tail[-1][0] - tail[0][0]
        best_segment = tail

    coverage = len(verified) / max(1, total_valid_window)
    best_err = min((x[2] for x in best_segment if x[2] is not None), default=None)
    best_iou = max((x[3] for x in best_segment if x[3] is not None), default=None)
    proof_used = best_segment[0][1] if best_segment else None

    if best_span < required_s - 1e-6:
        return False, None, best_err, best_iou, best_segment[0][0], round(best_span, 3), (
            f"track_duration_{best_span:.1f}s_below_{required_s:g}s"
        )
    if coverage < rule.min_coverage - 1e-6:
        return False, None, best_err, best_iou, best_segment[0][0], round(best_span, 3), (
            f"track_coverage_{coverage:.2f}_below_{rule.min_coverage:g}"
        )
    return True, proof_used, best_err, best_iou, best_segment[0][0], round(best_span, 3), "ok"


def _check_answer_against_objective(
    ev: _RunEvidence,
    answer: Mapping[str, Any],
    obj: ObjectiveSpec,
    fallback_sim_s: float | None,
) -> tuple[bool, str | None, float | None, float | None, float | None, float | None, str]:
    if obj.success.timing == "track":
        return _evaluate_track(ev, answer, obj, fallback_sim_s)
    ok, proof_used, err_m, box_iou, sim_s, reason = _check_single_sighting(ev, answer, obj, fallback_sim_s)
    return ok, proof_used, err_m, box_iou, sim_s, None, reason


def _max_bipartite_match(
    num_answers: int,
    adj: dict[int, list[str]],
) -> dict[str, int]:
    """Maximum-cardinality bipartite matching (Kuhn's algorithm): objective_id -> answer_index."""
    matched_obj: dict[str, int] = {}

    def dfs(ans_idx: int, visited: set[str]) -> bool:
        for obj_id in adj.get(ans_idx, ()):
            if obj_id in visited:
                continue
            visited.add(obj_id)
            if obj_id not in matched_obj or dfs(matched_obj[obj_id], visited):
                matched_obj[obj_id] = ans_idx
                return True
        return False

    for ans_idx in range(num_answers):
        dfs(ans_idx, set())
    return matched_obj


def score_objective_run(
    run_dir: Path,
    *,
    mission: MissionSpec | None = None,
    write_result: bool = True,
) -> ObjectiveScore:
    """Score one GTA objective-generator run against GTA V ground truth.

    Rules from bench/objective_generator/README.md:
    - Drone says 'done' and gives one answer per objective it found.
    - Objectives may be found in any order.
    - Each objective is checked against its own pre-run rules (proof, timing, accuracy).
    - Score = objectives_found / objectives_total.
    - Wrong picks (such as marking a look-alike) cost nothing.
    - Timed missions count objectives still unfound when time expires as missed.
    - Untimed missions run until the drone says 'done'.
    """
    run_dir = Path(run_dir)
    if mission is None:
        mission = load_mission(run_dir / "mission.yaml")

    seed_path = run_dir / "seed.json"
    seed: int | None = None
    if seed_path.is_file():
        seed = json.loads(seed_path.read_text(encoding="utf-8")).get("seed")

    manifest_path = run_dir / "manifest.json"
    manifest: Row = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    if seed is None and type(manifest.get("seed")) is int:
        seed = manifest["seed"]

    # Check infrastructure invalidity before scoring.
    for crash_key in ("gta_crash", "world_crash", "recorder_gap", "provider_failed_before_first_output"):
        if manifest.get(crash_key):
            score = ObjectiveScore(
                mission_id=mission.id,
                difficulty=mission.difficulty,
                seed=seed,
                timed=mission.timing.timed,
                budget_sim_s=mission.timing.budget_sim_s,
                valid=False,
                invalid_reason=crash_key,
                drone_said_done=False,
                timed_out=False,
                objectives_found=0,
                objectives_total=len(mission.objectives),
                score=0.0,
                wrong_picks=0,
                duration_sim_s=None,
                per_objective=tuple(
                    ObjectiveVerdict(obj.id, False, None, None, obj.success.timing, crash_key)
                    for obj in mission.objectives
                ),
                report=None,
            )
            if write_result:
                _write_result(run_dir, score)
            return score

    ev = _RunEvidence(run_dir, mission)
    report, report_sim_s = _extract_report(run_dir)
    drone_said_done = bool(report is not None and report.get("status") == "done")
    duration = (
        round(ev.end_sim_s - ev.start_sim_s, 3)
        if ev.start_sim_s is not None and ev.end_sim_s is not None
        else None
    )
    timed_out = bool(
        mission.timing.timed
        and mission.timing.budget_sim_s is not None
        and (
            manifest.get("watchdog_abort")
            or (duration is not None and duration > mission.timing.budget_sim_s + 1e-6)
        )
    )

    answers: list[Row] = list(report.get("answers", [])) if report is not None else []
    known_ids = {obj.id for obj in mission.objectives}

    # Evaluate every (answer, objective) pair to construct the bipartite compatibility graph.
    adj: dict[int, list[str]] = {}
    details: dict[tuple[int, str], tuple[bool, str | None, float | None, float | None, float | None, float | None, str]] = {}

    for ans_idx, answer in enumerate(answers):
        explicit_id = answer.get("objective_id")
        if isinstance(explicit_id, str) and explicit_id in known_ids:
            targets = [obj for obj in mission.objectives if obj.id == explicit_id]
        else:
            targets = list(mission.objectives)
        for obj in targets:
            res = _check_answer_against_objective(ev, answer, obj, report_sim_s)
            details[(ans_idx, obj.id)] = res
            if res[0]:
                adj.setdefault(ans_idx, []).append(obj.id)

    matching = _max_bipartite_match(len(answers), adj)
    matched_answer_indices = set(matching.values())
    wrong_picks = len(answers) - len(matched_answer_indices)

    verdicts: list[ObjectiveVerdict] = []
    for obj in mission.objectives:
        if obj.id in matching:
            ans_idx = matching[obj.id]
            _, proof_used, err_m, box_iou, sim_s, track_dur, reason = details[(ans_idx, obj.id)]
            verdicts.append(ObjectiveVerdict(
                objective_id=obj.id,
                found=True,
                matched_answer_index=ans_idx,
                proof_used=proof_used,
                timing_mode=obj.success.timing,
                reason=reason,
                error_m=err_m,
                iou=box_iou,
                sighting_sim_s=sim_s,
                track_duration_s=track_dur,
            ))
        else:
            # Summarize best failure reason if any answer was tried against this objective.
            failure_reasons = [
                details[(i, obj.id)][6]
                for i in range(len(answers))
                if (i, obj.id) in details
            ]
            if not answers:
                reason = "timed_out_without_answer" if timed_out else "no_answer_submitted"
            else:
                reason = failure_reasons[0] if failure_reasons else "not_found"
            verdicts.append(ObjectiveVerdict(
                objective_id=obj.id,
                found=False,
                matched_answer_index=None,
                proof_used=None,
                timing_mode=obj.success.timing,
                reason=reason,
            ))

    found_count = sum(1 for v in verdicts if v.found)
    total_count = len(mission.objectives)
    ratio = round(found_count / total_count, 4) if total_count > 0 else 0.0

    score = ObjectiveScore(
        mission_id=mission.id,
        difficulty=mission.difficulty,
        seed=seed,
        timed=mission.timing.timed,
        budget_sim_s=mission.timing.budget_sim_s,
        valid=True,
        invalid_reason=None,
        drone_said_done=drone_said_done,
        timed_out=timed_out,
        objectives_found=found_count,
        objectives_total=total_count,
        score=ratio,
        wrong_picks=wrong_picks,
        duration_sim_s=duration,
        per_objective=tuple(verdicts),
        report=report,
    )
    if write_result:
        _write_result(run_dir, score)
    return score


def _write_result(run_dir: Path, score: ObjectiveScore) -> None:
    (run_dir / "result.json").write_text(
        json.dumps(score.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
