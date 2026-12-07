"""Bounded skill executor; every autonomous translation is a closed-loop NED velocity command."""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Mapping

from horus.config import ExecutorSettings
from horus.executor.perception_port import PerceptionPort
from horus.executor.precision_landing import PrecisionLanding
from horus.executor.skills import (
    SkillContext,
    move_target,
    outcome_reason,
    parse_pose,
    prepare,
    require_above_home,
    require_within_envelope,
)
from horus.events import TERMINAL_TASK_STATUSES, EventBus
from horus.flight import FlightLink, Pose, Telemetry
from horus.flight.readiness import latest_takeoff_diagnostic, position_wait_reason
from horus.gimbal import Gimbal


logger = logging.getLogger(__name__)

class ExecutorState(str, Enum):
    IDLE = "IDLE"
    EXECUTING = "EXECUTING"
    HOLDING = "HOLDING"
    RTH = "RTH"
    # A flight-mode change HORUS did not command (pilot RC switch, autopilot failsafe) owns the
    # vehicle; HORUS sends nothing until the vehicle is back in GUIDED or disarmed.
    PILOT = "PILOT"


# The flight-link operation that commands each autopilot mode HORUS uses.
_MODE_SENDERS: dict[str, Callable[[FlightLink], None]] = {
    "GUIDED": lambda flight: flight.set_guided(),
    "RTL": lambda flight: flight.rth(),
    "LAND": lambda flight: flight.land(),
}
_ACTION_MODES = {"rth": "RTL", "land": "LAND"}

# MAV_SENSOR_ORIENTATION -> a face of the vehicle and a bearing relative to the nose, for the
# nearest-obstacle sentence in a ``blocked`` error. Only the faces a level ToF ring uses; an
# unknown orientation is still reported by number.
_SENSOR_DIRECTIONS: dict[int, str] = {
    0: "ahead",
    1: "ahead-right",
    2: "to the right",
    3: "behind-right",
    4: "behind",
    5: "behind-left",
    6: "to the left",
    7: "ahead-left",
    24: "above",
    25: "below",
    26: "behind",
}
_SENSOR_BEARINGS: dict[int, float] = {
    0: 0.0,
    1: 45.0,
    2: 90.0,
    3: 135.0,
    4: 180.0,
    5: 225.0,
    6: 270.0,
    7: 315.0,
}


class _Preempted(BaseException):
    """The controller tick was superseded before it could command the vehicle.

    A BaseException, like asyncio.CancelledError, so no step or precision-landing error handler
    can swallow it and fall back to its own hold/finish path.
    """


class _TaskBlocked(RuntimeError):
    """A goto/move made no progress toward its target; finish it as ``blocked``, not expired."""


@dataclass(slots=True)
class SkillTask:
    task_id: str
    skill: str
    arguments: dict[str, Any]
    requested_target: Any
    executed_target: Any
    clamp_reason: str | None
    created_at: str
    created_monotonic: float
    expires_monotonic: float
    status: str = "queued"
    result: dict[str, Any] | None = None
    error: str | None = None
    # Short outcome code once terminal (skills.outcome_reason), reported as the task's ``reason``.
    reason: str | None = None
    wait_reason: str | None = None
    cancel_requested: bool = False
    _phase: str = "start"
    _target_pose: Pose | None = None
    _arm_requested_monotonic: float = 0.0
    _takeoff_phase_started: float = 0.0
    _takeoff_cmd_monotonic: float = 0.0
    _takeoff_retries: int = 0
    # Turn: the heading at the start, the signed sweep to turn through (deg, + = clockwise), how
    # much of it the yaw setpoint has covered, and the (monotonic, autopilot) clock of the last tick.
    _turn_from_deg: float = 0.0
    _turn_sweep_deg: float = 0.0
    _turn_progress_deg: float = 0.0
    _turn_clock: tuple[float, float | None] | None = None
    _finished_event_published: bool = False
    # Move: the heading at the start, held through the transit so a lateral/diagonal move does
    # not yaw the nose into the travel direction (ArduCopter otherwise follows the velocity).
    _yaw_hold_deg: float | None = None
    # Goto/move progress: the best remaining distance seen and when it last improved. A leg that
    # stops closing on its target is obstructed; try a bounded sidestep, then report ``blocked``.
    _progress_best_m: float | None = None
    _progress_at: float | None = None
    # Goto/move detour: the caller's goal (``_target_pose`` is temporarily a sidestep/altitude
    # pose while a detour runs), the detour pose being flown to, and how many detours this leg
    # has used. Bounded so a leg cannot sidestep forever through a forest.
    _goal_pose: Pose | None = None
    _detour_target: Pose | None = None
    _detours_used: int = 0
    # Goto/move velocity shaping: the last velocity actually commanded and when, so each tick
    # ramps toward the desired velocity instead of stepping it. A step velocity commands an
    # instant tilt change; the return tilt at the target then swings the vehicle back through
    # the target (the slow porpoising seen on short manual moves and goto arrivals).
    _shaped_vn: float = 0.0
    _shaped_ve: float = 0.0
    _shaped_vu: float = 0.0
    _shaped_at: float | None = None

    def terminate(self, status: str, error: str | None) -> None:
        """Enter a terminal status and freeze the caller-visible result."""
        self.status = status
        self.error = error
        self.wait_reason = None
        self.reason = outcome_reason(status, self.clamp_reason is not None)
        self.result = {
            "success": status == "succeeded",
            "status": status,
            "reason": self.reason,
            "requested_target": self.requested_target,
            "executed_target": self.executed_target,
            "clamp_reason": self.clamp_reason,
            "error": error,
        }


class HorusExecutor:
    """Serialize skills and continuously command velocity setpoints from current telemetry."""

    SKILLS = {"take_off", "goto", "move", "turn"}
    ARM_RETRY_INTERVAL_S = 0.4
    TAKEOFF_RETRY_INTERVAL_S = 1.5
    HEADING_TOLERANCE_DEG = 5.0
    # Velocity shaping for goto/move/take_off legs (mirrors the autonomy controller): commanded
    # velocity ramps at these accelerations instead of stepping, so tilt changes are gradual
    # and accel/brake reversals do not swing the vehicle through its target.
    SHAPED_ACCEL_XY_M_S2 = 1.5
    SHAPED_DECEL_XY_M_S2 = 2.5
    SHAPED_ACCEL_Z_M_S2 = 1.0
    SHAPED_DECEL_Z_M_S2 = 1.5
    # Turn setpoint braking: the yaw setpoint eases out over the last degrees (like the goto
    # braking curve) instead of sweeping to the final heading at full rate and stopping dead
    # while the nose is still lagging behind it, which overshoots and swings back.
    TURN_BRAKE_ACCEL_DEG_S2 = 120.0
    # A goto/move that has not closed on its target by this much for this long is obstructed.
    BLOCKED_STALL_S = 6.0
    BLOCKED_PROGRESS_M = 0.2
    # Bounded automatic detour for an obstructed leg: sidestep toward the side with the most
    # measured beam room (or change altitude when no level beam sees the obstruction), then
    # resume the goal. At most this many per leg; afterwards the leg reports ``blocked``.
    MAX_DETOURS_PER_LEG = 2
    DETOUR_MIN_STEP_M = 2.5
    DETOUR_MAX_STEP_M = 5.0
    DETOUR_ALT_STEP_M = 2.0
    # Default goto/move TTLs follow the leg's flight time and the measured wall-per-sim second
    # ratio: a SITL at RTF 0.18 needs ~5.5 s of wall time per second of flight. The margin covers
    # acceleration, braking and an imprecise speed estimate; the no-progress check still ends a
    # genuinely obstructed leg in BLOCKED_STALL_S.
    LEG_TTL_MARGIN = 2.0
    LEG_TTL_GRACE_S = 10.0
    SIM_RATE_MIN_WALL_S = 0.5
    SIM_RATE_MAX_WALL_FACTOR = 10.0
    LINK_EVENT_DEBOUNCE_S = 5.0
    # A mode HORUS commanded counts as its own once the autopilot reports it. HEARTBEAT is 1 Hz in
    # autopilot time (~5.5 s wall at sim RTF 0.18), so an unconfirmed request is dropped after
    # this long; a rejected request must not later mask a pilot's switch to the same mode.
    MODE_CHANGE_CONFIRM_S = 6.0

    def __init__(
        self,
        flight: FlightLink,
        settings: ExecutorSettings,
        perception: PerceptionPort | None = None,
        *,
        event_bus: EventBus | None = None,
        gimbal: Gimbal | None = None,
        autostart: bool = True,
    ):
        self.flight = flight
        self.settings = settings
        self.perception = perception
        self.event_bus = event_bus
        # The camera gimbal HORUS drives directly; None is a fixed camera.
        self.gimbal = gimbal
        self._skill_context = SkillContext(settings)
        self._lock = threading.RLock()
        # Lock order: _command_lock, then _lock. _command_lock covers only autopilot command
        # operations, never perception or model work, so an emergency waits at most for one
        # guarded command operation in progress (a hold is Guided plus a zero-velocity setpoint).
        self._command_lock = threading.Lock()
        # Bumped on preemption; a worker command is sent only if the epoch its tick
        # snapshotted (kept per thread in _tick_context) is still current.
        self._command_epoch = 0
        self._tick_context = threading.local()
        self._state = ExecutorState.IDLE
        self._tasks: dict[str, SkillTask] = {}
        self._queue: deque[str] = deque()
        self._active_id: str | None = None
        self._stop = threading.Event()
        self._holding_since: float | None = None
        self._auto_rth_after_hold = False
        self._external_control = False
        # Any MCP call (including the commander's event long-poll) proves the supervisory link.
        self._last_supervisor_contact = time.monotonic()
        self._heartbeat_state: bool | None = None
        self._heartbeat_change_since: float | None = None
        self._previous_armed: bool | None = None
        # Last SYSTEM_TIME pair and the measured wall-time per autopilot-second factor; a real
        # vehicle stays at 1.0, a slow SITL grows it so default leg TTLs cover the wall duration.
        self._sim_clock_sample: tuple[float, float] | None = None
        self._sim_wall_factor: float | None = None
        # Last autopilot mode seen in telemetry, the mode HORUS last requested and when (until
        # telemetry confirms it), and the mode a pilot/failsafe took over in (None = HORUS owns).
        self._observed_mode: str | None = None
        self._pending_mode: tuple[str, float] | None = None
        self._pilot_override: str | None = None
        # The operator's last emergency (hold/rth/land) while it keeps control: the AI's flight
        # tools are refused until the operator's next mission releases it (operator_release).
        self._operator_lock: str | None = None
        # Earth-frame camera pitch and nose-relative yaw HORUS keeps the gimbal at outside
        # precision landing (look).
        self._look_pitch_deg = float(settings.default_gimbal_pitch_deg)
        self._look_yaw_deg = 0.0
        self._precision = PrecisionLanding(self)
        self._worker: threading.Thread | None = None
        if autostart:
            self.start()

    @property
    def state(self) -> ExecutorState:
        with self._lock:
            return self._state

    def set_external_control(self, active: bool) -> None:
        """Yield or resume HorusExecutor HOLDING velocity stream around an external controller."""
        want = bool(active)
        preempted: list[SkillTask] = []
        with self._command_lock:
            with self._lock:
                self._external_control = want
                if want:
                    self._command_epoch += 1
                    for tid in list(self._queue):
                        queued = self._tasks.get(tid)
                        if queued is not None and queued.status == "queued":
                            queued.terminate("cancelled", "yielded to external flight controller")
                            preempted.append(queued)
                    self._queue.clear()
                    if self._active_id is not None:
                        active_task = self._tasks.get(self._active_id)
                        if active_task is not None and active_task.skill != "take_off":
                            active_task.terminate("cancelled", "yielded to external flight controller")
                            preempted.append(active_task)
                            self._active_id = None
                else:
                    if self._active_id is None and self._state not in (ExecutorState.PILOT, ExecutorState.RTH):
                        if self._telemetry().armed:
                            self._enter_hold_locked()
                        else:
                            self._enter_idle_locked()
        for old_task in preempted:
            self._publish_task_finished(old_task)

    def start(self) -> None:
        with self._lock:
            if self._worker and self._worker.is_alive():
                return
            self._stop.clear()
            self._worker = threading.Thread(target=self._run, name="horus-executor", daemon=True)
            self._worker.start()

    def update_settings(self, new_settings: ExecutorSettings) -> None:
        """Apply updated executor tuning live without restarting the Drone board."""
        with self._lock:
            self.settings = new_settings
            self._skill_context = SkillContext(new_settings)

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            self.tick()
            period = 1.0 / self.settings.control_hz
            self._stop.wait(max(0.0, period - (time.monotonic() - started)))

    def close(self) -> None:
        self._stop.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=1.5)
        if self.state in (ExecutorState.EXECUTING, ExecutorState.HOLDING) or self._precision.active:
            with self._command_lock:
                self._flight_hold()
            self._precision.active = False

    def _telemetry(self) -> Telemetry:
        return self.flight.telemetry()

    def _fresh(self, updated_monotonic: float | None) -> bool:
        """Whether a sample is recent enough to drive the vehicle.

        Pose, heading, range and frame samples older than ``telemetry_max_age_s`` never drive
        translation; None (never received) is never fresh.
        """
        if updated_monotonic is None:
            return False
        age = time.monotonic() - float(updated_monotonic)
        return math.isfinite(age) and age <= self.settings.telemetry_max_age_s

    def get_state(self) -> dict[str, Any]:
        telemetry = self._telemetry()
        with self._lock:
            active = None if self._active_id is None else self._tasks[self._active_id]
            snapshot = {
                "state": self._state.value,
                "active_task_id": None if active is None else active.task_id,
                "active_skill": None if active is None else active.skill,
                "observed_at": telemetry.observed_at,
                "precision_landing": {
                    "active": self._precision.active,
                    # The camera is HORUS's for precision landing: no role may point it (look).
                    "camera_lock": (
                        self._precision.fallback_mode is not None
                        or self._precision.gimbal_requested_at is not None
                    ),
                    **self._precision.stats,
                },
                "pilot_override": self._pilot_override,
                "operator_lock": self._operator_lock,
                "camera_pitch_deg": self._look_pitch_deg,
                "camera_yaw_deg": self._look_yaw_deg,
            }
        attitude = None if self.gimbal is None else self.gimbal.attitude()
        snapshot["gimbal"] = None if attitude is None else attitude.as_dict()
        snapshot["vehicle"] = telemetry.as_dict()
        return snapshot

    def submit_skill(
        self,
        skill: str,
        arguments: Mapping[str, Any] | None = None,
        ttl_s: float | None = None,
        *,
        expected_epoch: int | None = None,
        replace: bool = False,
    ) -> dict[str, Any]:
        """Queue a skill. Control apps can replace all existing work with a base move."""
        if not replace:
            if skill == "hold":
                return self.hold()
            if skill == "rth":
                return self.rth()
            if skill == "land":
                return self.land()
        if skill not in self.SKILLS:
            raise ValueError(f"unknown skill {skill!r}")
        explicit_ttl = None if ttl_s is None else float(ttl_s)
        ttl = self.settings.command_ttl_s if explicit_ttl is None else explicit_ttl
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("ttl_s must be a finite positive number")
        args = dict(arguments or {})
        requested, executed, reason = prepare(skill, args, self._skill_context)
        if explicit_ttl is None:
            # A fixed 30 s wall-clock TTL expires a normal leg mid-flight on a slow SITL. Size the
            # default goto/move lease from its flight time and the measured sim slowdown instead.
            ttl = max(ttl, self._default_leg_ttl_s(skill, executed))
        now = time.monotonic()
        task_id = uuid.uuid4().hex[:12]
        task = SkillTask(
            task_id=task_id,
            skill=skill,
            arguments=args,
            requested_target=requested,
            executed_target=executed,
            clamp_reason=reason,
            created_at=datetime.now(timezone.utc).isoformat(),
            created_monotonic=now,
            expires_monotonic=now + ttl,
        )
        preempted: list[SkillTask] = []
        with (self._command_lock if replace else nullcontext()), self._lock:
            if self._pilot_override is not None:
                raise RuntimeError(self._pilot_override_message())
            if self._operator_lock is not None:
                raise RuntimeError(self._operator_lock_message())
            if expected_epoch is not None and expected_epoch != self._command_epoch:
                raise RuntimeError("a preemption superseded this request")
            if replace:
                # Wait for any send in progress, then invalidate the old tick before it can send
                # again. The new task is queued in the same critical section as the cancellation.
                self._command_epoch += 1
                preempted = self._cancel_all_tasks_locked("replaced by operator command")
            self._tasks[task_id] = task
            self._holding_since = None
            self._queue.append(task_id)
            result = self._task_dict(task)
        for old_task in preempted:
            self._publish_task_finished(old_task)
        return result

    def _publish_event(self, kind: str, summary: str, **data: Any) -> None:
        if self.event_bus is not None:
            self.event_bus.publish(kind, summary, **data)

    def _current_pose(self) -> Pose | None:
        return self._telemetry().pose

    def _observe_vehicle_events(self) -> None:
        try:
            heartbeat_ok: bool | None = bool(self.flight.heartbeat_ok())
        except Exception:
            heartbeat_ok = None
        if heartbeat_ok is not None:
            now = time.monotonic()
            if self._heartbeat_state is None:
                self._heartbeat_state = heartbeat_ok
            elif heartbeat_ok == self._heartbeat_state:
                self._heartbeat_change_since = None
            elif self._heartbeat_change_since is None:
                self._heartbeat_change_since = now
            elif now - self._heartbeat_change_since >= self.LINK_EVENT_DEBOUNCE_S:
                # Only a change that persists is an event; a slow sim or bursty link must
                # not flap link_lost/link_restored at the commander every few seconds.
                self._heartbeat_state = heartbeat_ok
                self._heartbeat_change_since = None
                kind = "link_restored" if heartbeat_ok else "link_lost"
                summary = "Autopilot heartbeat restored" if heartbeat_ok else "Autopilot heartbeat lost"
                self._publish_event(kind, summary)

        telemetry = self._telemetry()
        self._observe_sim_rate(telemetry)
        armed = telemetry.armed
        self._observe_mode(telemetry.mode, armed)
        if self._previous_armed is True and not armed:
            pose = telemetry.pose
            if (
                pose is not None
                and math.isfinite(pose.up_m)
                and pose.up_m <= PrecisionLanding.HANDOFF_ALTITUDE_M
            ):
                self._publish_event(
                    "landed",
                    "Vehicle disarmed at low altitude",
                    position=pose.as_dict(),
                )
            self._release_pilot_override("vehicle disarmed", airborne=False)
        self._previous_armed = armed

    def _observe_mode(self, mode: str, armed: bool) -> None:
        """Yield to any armed flight-mode change HORUS did not command.

        A pilot's RC mode switch or an autopilot failsafe (battery, EKF) owns the vehicle
        from then on: HORUS cancels its work and refuses flight commands instead of re-commanding
        GUIDED at the next task start, hold or command-TTL expiry. Switching back to GUIDED, or
        disarming, returns authority to HORUS.
        """
        mode = mode.strip().upper()
        if not mode or mode == "UNKNOWN":
            return
        now = time.monotonic()
        with self._lock:
            previous, self._observed_mode = self._observed_mode, mode
            pending = self._pending_mode
            commanded = pending is not None and pending[0] == mode
            if commanded or (
                pending is not None and now - pending[1] > self.MODE_CHANGE_CONFIRM_S
            ):
                self._pending_mode = None
            if previous is None or mode == previous or commanded:
                return
            if not armed:
                task = None if self._active_id is None else self._tasks[self._active_id]
                if mode != "GUIDED" and task and task._phase in ("guiding", "arming"):
                    # A disarmed mode switch does not latch PILOT, but it ends this take-off
                    # so a retry cannot reverse the switch or arm in the new mode.
                    self._pending_mode = None
                    self._finish(task, "cancelled", f"vehicle switched {previous} -> {mode} outside HORUS")
                return
            overridden = self._pilot_override is not None
            if overridden and mode != "GUIDED":
                # The pilot moved between their own modes; HORUS stays out.
                self._pilot_override = mode
                return
        if overridden:
            self._release_pilot_override(f"vehicle switched {previous} -> GUIDED", airborne=True)
        elif mode != "GUIDED":
            self._yield_to_pilot(previous, mode)

    def _yield_to_pilot(self, previous: str, mode: str) -> None:
        reason = f"vehicle switched {previous} -> {mode} outside HORUS"
        with self._command_lock:
            with self._lock:
                # Supersede any tick already past its epoch snapshot, like an emergency.
                self._command_epoch += 1
                preempted = self._cancel_all_tasks_locked(f"pilot override: {reason}")
                self._pilot_override = mode
                self._pending_mode = None
                self._state = ExecutorState.PILOT
                self._holding_since = None
                self._auto_rth_after_hold = False
                # The camera stays recorded as nadir so the next skill restores its pitch.
                self._precision.reset(unavailable=False, release_gimbal=False)
        for task in preempted:
            self._publish_task_finished(task)
        logger.warning("pilot override: %s; HORUS flight commands suspended", reason)
        self._publish_event(
            "pilot_override",
            f"Pilot or autopilot took control ({reason}); HORUS refuses flight commands until "
            "the vehicle is switched back to GUIDED",
            mode=mode,
            previous_mode=previous,
        )

    def _release_pilot_override(self, summary: str, *, airborne: bool) -> None:
        with self._lock:
            if self._pilot_override is None:
                return
            self._pilot_override = None
            if airborne:
                # Same footing as after any task: GUIDED zero-velocity hold, link-loss RTH armed.
                self._enter_hold_locked()
            else:
                self._enter_idle_locked()
        logger.info("pilot override released: %s", summary)
        self._publish_event("pilot_released", f"HORUS control restored: {summary}")

    def _enter_hold_locked(self) -> None:
        """Hold with link-loss RTH armed; call with _lock held."""
        self._state = ExecutorState.HOLDING
        self._holding_since = time.monotonic()
        self._auto_rth_after_hold = True

    def _enter_idle_locked(self) -> None:
        """Nothing to hold: no zero-velocity stream and no link-loss RTH; call with _lock held."""
        self._state = ExecutorState.IDLE
        self._holding_since = None
        self._auto_rth_after_hold = False

    def _pilot_override_message(self) -> str:
        return (
            f"pilot override active (vehicle in {self._pilot_override}); HORUS sends no flight "
            "commands until the pilot switches the vehicle back to GUIDED"
        )

    def _mode_confirmed(self, mode: str) -> bool:
        """True when telemetry reports ``mode`` and no other HORUS mode request is outstanding."""
        with self._lock:
            return self._observed_mode == mode and self._pending_mode is None

    def _send_mode(self, mode: str) -> None:
        """Request an autopilot mode; callers hold _command_lock (directly or via _command)."""
        with self._lock:
            self._pending_mode = (mode, time.monotonic())
        _MODE_SENDERS[mode](self.flight)

    def _command_mode(self, mode: str) -> None:
        """Worker-thread mode request, skipped once the autopilot already reports that mode.

        Re-sending GUIDED on a GUIDED report that predates a pilot's switch would undo the switch
        before the next heartbeat could show it.
        """
        if not self._mode_confirmed(mode):
            self._command(self._send_mode, mode)

    def tick(self) -> None:
        """Perform one controller step; public for deterministic tests and embedded loops."""
        self._observe_vehicle_events()
        restore_default_pitch = False
        with self._lock:
            if self._pilot_override is not None:
                return
            if self._active_id is None:
                while self._queue:
                    task_id = self._queue.popleft()
                    task = self._tasks[task_id]
                    if task.status != "queued":
                        continue
                    if time.monotonic() >= task.expires_monotonic:
                        self._finish(task, "expired", "command TTL expired before execution")
                        continue
                    self._active_id = task_id
                    task.status = "running"
                    self._state = ExecutorState.EXECUTING
                    self._holding_since = None
                    # A skill preempting RTH/LAND precision landing must get the camera back.
                    restore_default_pitch = self._precision.reset(unavailable=False, release_gimbal=False)
                    break
            task = None if self._active_id is None else self._tasks[self._active_id]
            rth_due = (
                task is None
                and self._state == ExecutorState.HOLDING
                and self._auto_rth_after_hold
                and self._holding_since is not None
                and time.monotonic() - max(self._holding_since, self._last_supervisor_contact)
                >= self.settings.link_loss_rth_delay_s
            )
            precision_mode = self._precision.fallback_mode
            holding = self._state == ExecutorState.HOLDING
            external_control = self._external_control
            rth_due = rth_due and not external_control
            epoch = self._command_epoch
            self._tick_context.epoch = epoch
        try:
            if restore_default_pitch:
                self._command(self._restore_precision_camera)
            if task is None:
                if external_control:
                    return
                if precision_mode is not None:
                    self._precision.step(precision_mode)
                elif rth_due:
                    if self._emergency("rth", source=None, expected_epoch=epoch) is not None:
                        self._publish_event("auto_rth", "Automatic return-to-home triggered")
                elif holding:
                    self._command_zero_velocity()
                return
            if task.cancel_requested:
                if task._phase != "guiding" or self._mode_confirmed("GUIDED"):
                    self._safe_hold()
                self._finish_running(task, "cancelled", "task cancelled")
                return
            if time.monotonic() >= task.expires_monotonic:
                if task._phase in ("guiding", "arming"):
                    telemetry = self._telemetry()
                    reason = self._takeoff_wait_reason(task, telemetry, report_confirmation=False)
                    reason = reason or task.wait_reason or self._takeoff_confirmation_wait(task)
                    if self._mode_confirmed("GUIDED"):
                        self._safe_hold()
                    error = f"take-off expired {reason}"
                else:
                    self._safe_hold()
                    error = "command TTL expired; executor entered GUIDED hold"
                self._finish_running(task, "expired", error)
                return
            try:
                completed = self._step(task)
            except _TaskBlocked as exc:
                self._safe_hold()
                self._finish_running(task, "blocked", str(exc))
                return
            except Exception as exc:
                self._safe_hold()
                self._finish_running(task, "failed", str(exc))
                return
            if completed:
                self._safe_hold()
                self._finish_running(task, "succeeded", None)
        except _Preempted:
            logger.info("controller tick superseded by a preemption")
        finally:
            self._tick_context.epoch = None

    def _command(self, send: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Send a worker-thread autopilot command if this tick is still current."""
        with self._command_lock:
            epoch = getattr(self._tick_context, "epoch", None)
            if epoch is None:
                raise RuntimeError("executor flight commands must be issued from a controller tick")
            if epoch != self._command_epoch:
                raise _Preempted
            return send(*args, **kwargs)

    def _require_current_tick(self) -> None:
        """Refuse a superseded worker state write; call with _lock held."""
        if getattr(self._tick_context, "epoch", None) != self._command_epoch:
            raise _Preempted

    def _finish_running(self, task: SkillTask, status: str, error: str | None) -> None:
        with self._lock:
            # A preemption may have cancelled this task after its tick started.
            if task.status == "running":
                self._finish(task, status, error)

    def _retry_takeoff_guided(self) -> None:
        """Retry a timed-out GUIDED request only from the same observed disarmed mode."""
        telemetry = self._telemetry()
        mode = telemetry.mode.strip().upper()
        with self._lock:
            if (
                telemetry.armed
                or mode in ("", "UNKNOWN", "GUIDED")
                or mode != self._observed_mode
                or self._pending_mode is not None
                or not self.flight.heartbeat_ok(max_age_s=self.MODE_CHANGE_CONFIRM_S)
            ):
                return
        self._send_mode("GUIDED")

    @staticmethod
    def _takeoff_confirmation_wait(task: SkillTask) -> str:
        return "waiting for GUIDED mode" if task._phase == "guiding" else "waiting for ArduPilot to arm"

    @staticmethod
    def _takeoff_wait_reason(
        task: SkillTask, telemetry: Telemetry, *, report_confirmation: bool
    ) -> str | None:
        guiding = task._phase == "guiding"
        vehicle = telemetry.as_dict()
        diagnostic = latest_takeoff_diagnostic(vehicle, guiding=guiding)
        reason = position_wait_reason(vehicle, diagnostic)
        if reason is None:
            if diagnostic is None and not report_confirmation:
                return None
            reason = HorusExecutor._takeoff_confirmation_wait(task)
        if diagnostic is not None:
            reason += f": {diagnostic[0]}"
        return reason

    def _record_takeoff_wait(self, task: SkillTask, telemetry: Telemetry) -> None:
        reason = self._takeoff_wait_reason(
            task, telemetry,
            report_confirmation=time.monotonic() - task._takeoff_phase_started >= self.ARM_RETRY_INTERVAL_S,
        )
        if reason is None:
            return
        with self._lock:
            self._require_current_tick()
            first_wait = task.wait_reason is None
            task.wait_reason = reason
            if first_wait:
                self._publish_event(
                    "task_waiting", f"Take-off {reason}", task_id=task.task_id,
                    skill=task.skill, wait_reason=reason,
                )

    def _step(self, task: SkillTask) -> bool:
        if task._phase == "start":
            self._command_mode("GUIDED")
            if task.skill == "take_off":
                # Aim the camera at the commanded pitch again after any prior precision landing.
                self._command(self._aim_camera)
                altitude = float(task.executed_target["altitude_m"])
                telemetry = self._telemetry()
                pose = telemetry.pose
                task._target_pose = Pose(
                    0.0 if pose is None else pose.north_m,
                    0.0 if pose is None else pose.east_m,
                    altitude,
                )
                if (
                    telemetry.armed
                    and telemetry.mode.strip().upper() == "GUIDED"
                    and pose is not None
                    and pose.up_m >= 0.4
                    and self._fresh(telemetry.pose_updated_monotonic)
                ):
                    # Already airborne: fly smoothly to the requested altitude via GUIDED velocity control.
                    task._phase = "control"
                elif telemetry.mode.strip().upper() == "GUIDED" and self._mode_confirmed("GUIDED"):
                    now = time.monotonic()
                    if telemetry.armed:
                        self._command(self.flight.takeoff, altitude)
                        with self._lock:
                            self._require_current_tick()
                            task.wait_reason = None
                            task._takeoff_cmd_monotonic = now
                            task._takeoff_retries = 0
                            task._phase = "takeoff"
                    else:
                        self._command(self.flight.arm)
                        task._arm_requested_monotonic = now
                        task._takeoff_phase_started = now
                        task._phase = "arming"
                        self._record_takeoff_wait(task, telemetry)
                else:
                    task._phase = "guiding"
                    task._takeoff_phase_started = time.monotonic()
                    if not self._mode_confirmed("GUIDED"):
                        self._record_takeoff_wait(task, telemetry)
                return False
            elif task.skill == "goto":
                task._target_pose = parse_pose(task.executed_target)
            elif task.skill == "move":
                self._start_move(task)
            elif task.skill == "turn":
                self._start_turn(task)
            if task.skill in ("goto", "move"):
                task._goal_pose = task._target_pose
            task._phase = "control"
        if task.skill == "take_off" and task._phase == "guiding":
            telemetry = self._telemetry()
            if not self._mode_confirmed("GUIDED") or telemetry.mode.strip().upper() != "GUIDED":
                self._record_takeoff_wait(task, telemetry)
                self._command(self._retry_takeoff_guided)
                return False
            now = time.monotonic()
            if telemetry.armed:
                self._command(self.flight.takeoff, float(task.executed_target["altitude_m"]))
                with self._lock:
                    self._require_current_tick()
                    task.wait_reason = None
                    task._takeoff_cmd_monotonic = now
                    task._takeoff_retries = 0
                    task._phase = "takeoff"
                return False
            self._command(self.flight.arm)
            task._arm_requested_monotonic = now
            task._takeoff_phase_started = now
            task._phase = "arming"
            self._record_takeoff_wait(task, telemetry)
            return False
        if task.skill == "take_off" and task._phase == "arming":
            telemetry = self._telemetry()
            if not self._mode_confirmed("GUIDED") or telemetry.mode.strip().upper() != "GUIDED":
                return False
            if not telemetry.armed:
                self._record_takeoff_wait(task, telemetry)
                # ArduPilot rejects arming while pre-arm checks settle (e.g. "Accels inconsistent"
                # after a cold start); keep asking until armed or the task TTL expires.
                now = time.monotonic()
                if now - task._arm_requested_monotonic >= self.ARM_RETRY_INTERVAL_S:
                    self._command(self.flight.arm)
                    task._arm_requested_monotonic = now
                return False
            self._command(self.flight.takeoff, float(task.executed_target["altitude_m"]))
            with self._lock:
                self._require_current_tick()
                task.wait_reason = None
                task._takeoff_cmd_monotonic = time.monotonic()
                task._takeoff_retries = 0
                task._phase = "takeoff"
            return False
        if task.skill == "take_off" and task._phase == "takeoff":
            telemetry = self._telemetry()
            if not telemetry.armed:
                # Re-arm cleanly if the vehicle disarmed during touchdown/handover.
                self._command(self.flight.arm)
                now_arm = time.monotonic()
                with self._lock:
                    self._require_current_tick()
                    task._arm_requested_monotonic = now_arm
                    task._takeoff_phase_started = now_arm
                    task._phase = "arming"
                return False
            current = self._current_pose()
            if current is None:
                raise RuntimeError("local vehicle pose unavailable; refusing open-loop takeoff")
            if current.up_m < task._target_pose.up_m - self.settings.arrival_tolerance_m:
                now_to = time.monotonic()
                if (
                    current.up_m < 0.35
                    and task._takeoff_cmd_monotonic > 0.0
                    and (now_to - task._takeoff_cmd_monotonic) >= self.TAKEOFF_RETRY_INTERVAL_S
                ):
                    if task._takeoff_retries == 0:
                        self._command(self.flight.takeoff, float(task.executed_target["altitude_m"]))
                        with self._lock:
                            self._require_current_tick()
                            task._takeoff_retries += 1
                            task._takeoff_cmd_monotonic = now_to
                    else:
                        with self._lock:
                            self._require_current_tick()
                            task._phase = "control"
                return False
            if task.executed_target.get("heading_deg") is None:
                self._command(self.flight.set_velocity_ned, 0.0, 0.0, 0.0)
                return True
            task._phase = "control"
        if task.skill in ("take_off", "goto", "move"):
            arrived = self._goto_step(task._target_pose, task._yaw_hold_deg, task)
            if arrived and task._detour_target is not None and task.skill in ("goto", "move"):
                # Reached the sidestep/altitude detour pose: resume the caller's goal.
                task._target_pose = task._goal_pose
                task._detour_target = None
                task._progress_at = None
                task._progress_best_m = None
                return False
            heading = task.executed_target.get("heading_deg")
            if arrived and heading is not None:
                current = float(self._telemetry().heading_deg or 0.0)
                error = (heading - current + 180.0) % 360.0 - 180.0
                if abs(error) > self.HEADING_TOLERANCE_DEG:
                    # Hover in place while turning to the requested heading.
                    self._command(self.flight.set_velocity_ned, 0.0, 0.0, 0.0, yaw_deg=heading)
                    return False
            return arrived
        if task.skill == "turn":
            return self._turn_step(task)
        raise RuntimeError(f"unsupported skill {task.skill}")

    def _fresh_heading_deg(self, telemetry: Telemetry) -> float:
        self._require_fresh(telemetry.heading_updated_monotonic, "heading")
        return float(telemetry.heading_deg or 0.0)

    def _start_move(self, task: SkillTask) -> None:
        """Resolve a body-frame move against the pose and heading at its start."""
        telemetry = self._telemetry()
        current = telemetry.pose
        if current is None:
            raise RuntimeError("local vehicle pose unavailable; refusing open-loop movement")
        self._require_fresh(telemetry.pose_updated_monotonic, "pose")
        heading = self._fresh_heading_deg(telemetry)
        offsets = dict(task.requested_target)
        target = move_target(current, heading, offsets)
        require_above_home(target, "move")
        require_within_envelope(target, "move", self.settings)
        task._target_pose = target
        # Hold this heading for the whole transit. The MCP contract promises that a relative
        # move does not change the heading, and a stable nose keeps body-frame moves and the
        # camera view predictable for the next agent call.
        task._yaw_hold_deg = heading
        task.requested_target = {**offsets, "from_heading_deg": heading, "pose": target.as_dict()}
        task.executed_target = {"from_heading_deg": heading, "pose": target.as_dict()}

    def _start_turn(self, task: SkillTask) -> None:
        """Fix the sweep from the heading at the start: ``by_deg`` as given, else the shortest way."""
        telemetry = self._telemetry()
        heading = self._fresh_heading_deg(telemetry)
        target = task.executed_target
        if "by_deg" in target:
            sweep = float(target["by_deg"])
        else:
            sweep = (float(target["heading_deg"]) - heading + 180.0) % 360.0 - 180.0
        task._turn_from_deg = heading
        task._turn_sweep_deg = sweep
        task._turn_clock = (time.monotonic(), self._fresh_sim_time_s(telemetry))
        task.executed_target = {
            **target, "heading_deg": (heading + sweep) % 360.0, "from_heading_deg": heading, "sweep_deg": sweep,
        }

    def _turn_step(self, task: SkillTask) -> bool:
        """Hover while the yaw setpoint sweeps at the task's rate; done once the final heading holds.

        The setpoint advances by autopilot time when both ticks have a fresh SYSTEM_TIME (so the
        rate holds at any sim real-time factor), else by wall time; one tick advances it at most 0.5 s.
        """
        telemetry = self._telemetry()
        heading = self._fresh_heading_deg(telemetry)
        now = (time.monotonic(), self._fresh_sim_time_s(telemetry))
        previous = task._turn_clock or now
        if now[1] is not None and previous[1] is not None:
            elapsed = now[1] - previous[1]
        else:
            elapsed = now[0] - previous[0]
        task._turn_clock = now
        sweep = task._turn_sweep_deg
        rate = float(task.executed_target["rate_deg_s"])
        # Ease the setpoint out over the final degrees (braking curve like _goto_step's
        # velocity law): sweeping at full rate to the final heading and stopping dead leaves
        # the nose lagging behind the setpoint, so it overshoots and swings back.
        remaining = max(0.0, abs(sweep) - task._turn_progress_deg)
        rate = min(rate, max(3.0, math.sqrt(2.0 * self.TURN_BRAKE_ACCEL_DEG_S2 * remaining)))
        task._turn_progress_deg = min(abs(sweep), task._turn_progress_deg + rate * max(0.0, min(elapsed, 0.5)))
        if task._turn_progress_deg >= abs(sweep):
            final = task._turn_from_deg + sweep
            if abs((final - heading + 180.0) % 360.0 - 180.0) <= self.HEADING_TOLERANCE_DEG:
                return True
        setpoint = task._turn_from_deg + math.copysign(task._turn_progress_deg, sweep)
        self._command(self.flight.set_velocity_ned, 0.0, 0.0, 0.0, yaw_deg=setpoint % 360.0)
        return False

    def _observe_sim_rate(self, telemetry: Telemetry) -> None:
        """Measure wall seconds per autopilot second from consecutive SYSTEM_TIME samples.

        SITL at RTF 0.18 advances ``time_boot_ms`` ~5.5x slower than the wall clock. The estimate
        sizes default goto/move TTLs so a normal leg does not expire merely because the simulator
        is slow; on a real vehicle (RTF 1) it stays at 1.0 and leaves the configured TTL alone.
        """
        if telemetry.time_boot_updated_monotonic is None or telemetry.time_boot_ms is None:
            return
        sim_s = self._sim_time_s(telemetry)
        if sim_s is None:
            return
        wall = float(telemetry.time_boot_updated_monotonic)
        previous = self._sim_clock_sample
        if previous is None:
            self._sim_clock_sample = (wall, sim_s)
            return
        wall_dt = wall - previous[0]
        sim_dt = sim_s - previous[1]
        # Keep the baseline over short windows so high-rate SYSTEM_TIME still accumulates a
        # measurable interval; only an autopilot-clock reset starts a new window immediately.
        if sim_dt <= 0.0:
            self._sim_clock_sample = (wall, sim_s)
            return
        if wall_dt < self.SIM_RATE_MIN_WALL_S:
            return
        self._sim_clock_sample = (wall, sim_s)
        # A jump far faster than wall time is not the slow sim this TTL margin is for.
        if sim_dt >= wall_dt * 2.0:
            return
        wall_factor = min(self.SIM_RATE_MAX_WALL_FACTOR, max(1.0, wall_dt / sim_dt))
        if self._sim_wall_factor is None:
            self._sim_wall_factor = wall_factor
        else:
            self._sim_wall_factor = 0.5 * self._sim_wall_factor + 0.5 * wall_factor

    def _fresh_sim_time_s(self, telemetry: Telemetry) -> float | None:
        """Autopilot time in seconds, or ``None`` when the SYSTEM_TIME sample is stale/absent."""
        if not self._fresh(telemetry.time_boot_updated_monotonic):
            return None
        return self._sim_time_s(telemetry)

    def _default_leg_ttl_s(self, skill: str, executed: Mapping[str, Any]) -> float:
        """Wall-clock TTL sized to fly this leg at the measured sim slowdown.

        Only goto/move have a straight-line distance available before the leg starts. An
        explicit ``ttl_s`` always wins; this only raises the configured default.
        """
        if skill == "goto":
            current = self._current_pose()
            if current is None:
                return 0.0
            target = parse_pose(executed)
            horizontal = math.hypot(target.north_m - current.north_m, target.east_m - current.east_m)
            vertical = abs(target.up_m - current.up_m)
            target_up = target.up_m
        elif skill == "move":
            forward = float(executed.get("forward_m", 0.0))
            right = float(executed.get("right_m", 0.0))
            up = float(executed.get("up_m", 0.0))
            horizontal = math.hypot(forward, right)
            vertical = abs(up)
            current = self._current_pose()
            target_up = None if current is None else current.up_m + up
        else:
            return 0.0
        horizontal_speed = max(0.1, self._horizontal_speed(target_up))
        vertical_speed = max(0.1, self.settings.vertical_speed_m_s)
        flight_s = horizontal / horizontal_speed + vertical / vertical_speed
        return flight_s * (self._sim_wall_factor or 1.0) * self.LEG_TTL_MARGIN + self.LEG_TTL_GRACE_S

    def _horizontal_speed(self, target_altitude_m: float | None = None) -> float:
        """Horizontal speed for the current leg: the gated cruise speed or ``speed_m_s``.

        The cruise speed applies only while the vehicle's current altitude above home is
        at/above ``cruise_min_altitude_m`` AND the commanded target altitude is too, so the
        whole leg stays above the obstacle band; anywhere below it ``speed_m_s`` applies.
        A disabled cruise (None) always returns ``speed_m_s``.
        """
        cruise = self.settings.cruise_speed_m_s
        gate = self.settings.cruise_min_altitude_m
        current = self._current_pose()
        if (
            cruise is None
            or current is None
            or gate is None
            or current.up_m < gate
            or (target_altitude_m is not None and target_altitude_m < gate)
        ):
            return self.settings.speed_m_s
        return cruise

    def _goto_step(
        self,
        target: Pose,
        yaw_hold_deg: float | None = None,
        task: SkillTask | None = None,
    ) -> bool:
        current = self._current_pose()
        if current is None:
            raise RuntimeError("local vehicle pose unavailable; refusing open-loop movement")
        telemetry = self._telemetry()
        self._require_fresh(telemetry.pose_updated_monotonic, "pose")
        north, east, up = target.north_m - current.north_m, target.east_m - current.east_m, target.up_m - current.up_m
        horizontal = math.hypot(north, east)
        vertical = abs(up)
        detoured = False
        if task is not None and task.skill in ("goto", "move") and (
            horizontal > self.settings.arrival_tolerance_m
            or vertical > self.settings.arrival_tolerance_m
        ):
            detoured = self._check_move_progress(task, math.hypot(horizontal, vertical))
        if detoured and task._target_pose is not None:
            # A detour just replaced the target: recompute this tick's deltas against it (the
            # old deltas would command one more tick into the obstacle).
            north = task._target_pose.north_m - current.north_m
            east = task._target_pose.east_m - current.east_m
            up = task._target_pose.up_m - current.up_m
            horizontal = math.hypot(north, east)
            vertical = abs(up)
        if horizontal <= self.settings.arrival_tolerance_m and vertical <= self.settings.arrival_tolerance_m:
            if task is not None:
                task._shaped_vn = 0.0
                task._shaped_ve = 0.0
                task._shaped_vu = 0.0
                task._shaped_at = None
            self._command_zero_velocity(yaw_hold_deg)
            vel = getattr(telemetry, "velocity", None)
            if vel is None:
                return True
            horiz_speed = math.hypot(float(vel.north_m_s), float(vel.east_m_s))
            vert_speed = abs(float(vel.down_m_s))
            if horiz_speed <= 0.35 and vert_speed <= 0.30:
                return True
            return False
        speed = self._horizontal_speed(target.up_m)
        if horizontal > 1e-6:
            v_brake = math.sqrt(2.0 * 1.2 * horizontal)
            v_mag = min(speed, 1.15 * horizontal, v_brake)
            scale = v_mag / horizontal
        else:
            scale = 0.0
        vn = north * scale
        ve = east * scale
        if vertical > 1e-6:
            vu_mag = min(self.settings.vertical_speed_m_s, 1.2 * vertical, math.sqrt(2.0 * 1.0 * vertical))
            vu = math.copysign(vu_mag, up)
        else:
            vu = 0.0
        if task is not None:
            vn, ve, vu = self._shape_velocity(task, vn, ve, vu)
        # SET_POSITION_TARGET_LOCAL_NED is the only translation command. A held yaw keeps the
        # nose (and the body-frame meaning of forward/right) fixed for a relative move.
        self._command(self.flight.set_velocity_ned, vn, ve, -vu, yaw_deg=yaw_hold_deg)
        return False

    @staticmethod
    def _ramp_velocity_axis(current: float, target: float, accel: float, decel: float, dt_s: float) -> float:
        """Move ``current`` toward ``target`` by at most accel/decel * dt (accel vs braking)."""
        delta = float(target) - float(current)
        if abs(delta) <= 1e-9 or dt_s <= 0.0:
            return float(current)
        reducing = abs(target) < abs(current) or current * target < 0.0
        limit = (decel if reducing else accel) * dt_s
        if abs(delta) <= limit:
            return float(target)
        return float(current) + math.copysign(limit, delta)

    def _shape_velocity(
        self, task: SkillTask, vn: float, ve: float, vu: float
    ) -> tuple[float, float, float]:
        """Ramp the commanded velocity toward the desired one (see the SHAPED_* constants)."""
        now = time.monotonic()
        if task._shaped_at is None:
            dt_s = 1.0 / max(0.1, float(self.settings.control_hz))
        else:
            dt_s = min(0.25, max(0.0, now - task._shaped_at))
        task._shaped_at = now
        task._shaped_vn = self._ramp_velocity_axis(
            task._shaped_vn, vn, self.SHAPED_ACCEL_XY_M_S2, self.SHAPED_DECEL_XY_M_S2, dt_s
        )
        task._shaped_ve = self._ramp_velocity_axis(
            task._shaped_ve, ve, self.SHAPED_ACCEL_XY_M_S2, self.SHAPED_DECEL_XY_M_S2, dt_s
        )
        task._shaped_vu = self._ramp_velocity_axis(
            task._shaped_vu, vu, self.SHAPED_ACCEL_Z_M_S2, self.SHAPED_DECEL_Z_M_S2, dt_s
        )
        return task._shaped_vn, task._shaped_ve, task._shaped_vu

    def _check_move_progress(self, task: SkillTask, remaining_m: float) -> bool:
        """Handle a goto/move that stops closing on its target; True if a detour just started.

        A tree, boulder or wall in the straight line leaves the autopilot hovering while the
        executor keeps commanding velocity, so the old behavior only surfaced at the command TTL
        (30-60 s). On a short no-progress window the executor first tries a bounded detour
        (sidestep toward the clear side, or an altitude change when no level beam sees the
        obstruction) and resumes the goal; only when detours are exhausted (or none is
        computable) does it finish as ``blocked`` with the pose and nearest obstacle, so the
        agent can choose manually without spending a capture first.
        """
        # A mode change can take ~5.5 s of wall time to confirm on a slow SITL; do not count that
        # (or any interval when GUIDED is not in control) as a failure to make progress.
        if not self._mode_confirmed("GUIDED") or self._telemetry().mode.strip().upper() != "GUIDED":
            task._progress_at = None
            return False
        now = time.monotonic()
        if task._progress_at is None or task._progress_best_m is None:
            task._progress_at = now
            task._progress_best_m = remaining_m
            return False
        if remaining_m < task._progress_best_m - self.BLOCKED_PROGRESS_M:
            task._progress_at = now
            task._progress_best_m = remaining_m
            return False
        if now - task._progress_at >= self.BLOCKED_STALL_S:
            if self._try_start_detour(task):
                return True
            raise _TaskBlocked(
                f"no progress toward the target for {self.BLOCKED_STALL_S:.0f}s "
                f"({remaining_m:.1f} m remaining). The straight line is obstructed"
                f"{self._blocked_context(task)} Never repeat the same line."
            )
        return False

    def _nearest_proximity(self) -> Any:
        """The closest proximity beam that actually sees something, or None (all at max range)."""
        nearest = None
        for sensor in self._telemetry().proximity:
            if float(sensor.distance_m) >= float(sensor.max_range_m) - 0.05:
                continue  # at max range means nothing was detected
            if nearest is None or float(sensor.distance_m) < float(nearest.distance_m):
                nearest = sensor
        return nearest

    def _blocked_context(self, task: SkillTask) -> str:
        """Pose and nearest obstacle for a ``blocked`` error; empty if telemetry is unavailable."""
        telemetry = self._telemetry()
        current = self._current_pose()
        target = task._goal_pose or task._target_pose
        parts: list[str] = []
        if current is not None:
            horizontal = 0.0 if target is None else math.hypot(
                target.north_m - current.north_m, target.east_m - current.east_m
            )
            vertical = 0.0 if target is None else abs(target.up_m - current.up_m)
            suffix = f"; detours used: {task._detours_used}" if task._detours_used else ""
            parts.append(
                f"; at north {current.north_m:.1f} m, east {current.east_m:.1f} m, "
                f"up {current.up_m:.1f} m, heading {float(telemetry.heading_deg or 0.0):.0f} deg "
                f"({horizontal:.1f} m horizontal + {vertical:.1f} m vertical left{suffix})"
            )
        nearest = self._nearest_proximity()
        if nearest is not None:
            direction = _SENSOR_DIRECTIONS.get(int(nearest.orientation), f"orientation {nearest.orientation}")
            parts.append(f"; nearest obstacle {float(nearest.distance_m):.1f} m {direction}")
            if int(nearest.orientation) in _SENSOR_BEARINGS:
                bearing = float(telemetry.heading_deg or 0.0) + _SENSOR_BEARINGS[int(nearest.orientation)]
                parts.append(f" (compass {bearing % 360.0:.0f} deg)")
        elif telemetry.proximity:
            parts.append(
                "; no proximity beam sees an obstacle (all at max range): the obstruction may be "
                "above or below the beams, e.g. a canopy"
            )
        ground = telemetry.ground_distance
        if ground is not None:
            parts.append(f"; {float(ground.distance_m):.1f} m above the ground")
        parts.append(". " + self._detour_advice(task, nearest))
        return "".join(parts)

    def _beam_m(self, orientation: int) -> float | None:
        """Distance of a level proximity beam that actually sees something, else None."""
        for sensor in self._telemetry().proximity:
            if int(sensor.orientation) == orientation and float(sensor.distance_m) < float(
                sensor.max_range_m
            ) - 0.05:
                return float(sensor.distance_m)
        return None

    def _detour_side_step(self, nearest: Any) -> tuple[int, float] | None:
        """(side, metres) for a sidestep away from ``nearest``; side +1 = right, -1 = left.

        Dead ahead, the side with the most measured beam room wins (a beam at max range counts
        as clear); an obstacle off to one side is avoided by stepping the other way. The step
        clears the detected obstacle by 1 m, bounded to [DETOUR_MIN_STEP_M, DETOUR_MAX_STEP_M].
        """
        relative = _SENSOR_BEARINGS.get(int(nearest.orientation))
        if relative is None:
            return None
        if abs(relative) <= 30.0:
            left, right = self._beam_m(6), self._beam_m(2)
            left_room = left if left is not None else math.inf
            right_room = right if right is not None else math.inf
            side = 1 if right_room > left_room else -1
        else:
            side = -1 if relative > 0 else 1  # obstacle on the right -> go left
        step = round(
            min(self.DETOUR_MAX_STEP_M, max(self.DETOUR_MIN_STEP_M, float(nearest.distance_m) + 1.0)),
            1,
        )
        return side, step

    def _altitude_detour_pose(self, current: Pose, direction: int = 1) -> Pose | None:
        """A pose 2 m higher/lower (sign of ``direction``) at the same NED point.

        Climbing is the default (a canopy over the level ring); if the altitude ceiling forbids
        it, descend instead. Returns None if neither fits above home.
        """
        up = current.up_m + direction * self.DETOUR_ALT_STEP_M
        ceiling = getattr(self.settings, "max_altitude_m", None)
        if direction > 0 and ceiling is not None and up > float(ceiling):
            up = current.up_m - self.DETOUR_ALT_STEP_M
        if up <= 0.25:
            return None
        return Pose(current.north_m, current.east_m, up)

    def _detour_pose(self, task: SkillTask) -> Pose | None:
        """Where to sidestep/climb to get around the obstruction, or None if none is computable."""
        current = self._current_pose()
        if current is None:
            return None
        nearest = self._nearest_proximity()
        if nearest is None:
            # No beam sees it (a canopy above/below the level ring, or no ring at all): only an
            # altitude change is computable, and only when a ring is fitted to tell us that.
            if not self._telemetry().proximity:
                return None
            return self._altitude_detour_pose(current)
        side_step = self._detour_side_step(nearest)
        if side_step is None:  # an up/down beam: step away from it vertically
            direction = -1 if int(nearest.orientation) == 24 else 1
            return self._altitude_detour_pose(current, direction)
        side, step = side_step
        heading_rad = math.radians(float(self._telemetry().heading_deg or 0.0))
        # Body-right in NED for a compass heading: (north, east) = (-sin h, cos h).
        right_north, right_east = -math.sin(heading_rad), math.cos(heading_rad)
        return Pose(
            current.north_m + right_north * side * step,
            current.east_m + right_east * side * step,
            current.up_m,
        )

    def _try_start_detour(self, task: SkillTask) -> bool:
        """Point a stalled goto/move at a bounded detour pose; True if one started."""
        if task._detours_used >= self.MAX_DETOURS_PER_LEG:
            return False
        pose = self._detour_pose(task)
        if pose is None:
            return False
        try:
            require_within_envelope(pose, task.skill, self.settings)
        except ValueError:
            return False  # the detour itself would leave the envelope: report blocked instead
        current = self._current_pose()
        task._detours_used += 1
        task._detour_target = pose
        task._target_pose = pose
        task._progress_at = None
        task._progress_best_m = None
        task._shaped_vn = 0.0
        task._shaped_ve = 0.0
        task._shaped_vu = 0.0
        task._shaped_at = None
        if current is not None:
            horizontal = math.hypot(pose.north_m - current.north_m, pose.east_m - current.east_m)
            vertical = abs(pose.up_m - current.up_m)
            flight_s = horizontal / max(0.1, self._horizontal_speed(pose.up_m)) + vertical / max(
                0.1, self.settings.vertical_speed_m_s
            )
            task.expires_monotonic += (
                flight_s * (self._sim_wall_factor or 1.0) * self.LEG_TTL_MARGIN + self.LEG_TTL_GRACE_S
            )
        if isinstance(task.executed_target, dict):
            task.executed_target = {**task.executed_target, "detours": task._detours_used}
        return True

    def _detour_advice(self, task: SkillTask, nearest: Any) -> str:
        """A concrete manual move away from the obstruction, for after the detours are used up.

        Used only in the ``blocked`` error: the executor already tried its bounded detours, so
        this names the clear side (or an altitude change) for the agent to issue itself and
        re-plan from there.
        """
        goal = task._goal_pose or task._target_pose
        goal_text = (
            f"goto(north_m={goal.north_m:.1f}, east_m={goal.east_m:.1f}, up_m={goal.up_m:.1f})"
            if goal is not None
            else "the leg"
        )
        current = self._current_pose()
        if nearest is None:
            if self._telemetry().proximity:
                climb = "" if current is None else f"up_m={current.up_m + self.DETOUR_ALT_STEP_M:.1f}"
                return (
                    "No level beam sees the obstruction (it may be a canopy above or below): "
                    f"change altitude {self.DETOUR_ALT_STEP_M:g} m first with goto({climb}) and "
                    f"then re-issue {goal_text}."
                )
            return f"Re-issue {goal_text} from a different point; never repeat the same line."
        side_step = self._detour_side_step(nearest)
        if side_step is None:  # an up/down beam: step away from it vertically
            direction = -1 if int(nearest.orientation) == 24 else 1
            target_up = (
                self.DETOUR_ALT_STEP_M
                if current is None
                else max(0.5, current.up_m + direction * self.DETOUR_ALT_STEP_M)
            )
            verb = "descend" if direction < 0 else "climb"
            return (
                f"Change altitude by {verb} {self.DETOUR_ALT_STEP_M:g} m with "
                f"goto(up_m={target_up:.1f}), then re-issue {goal_text}."
            )
        side, step = side_step
        side_name = "right" if side > 0 else "left"
        return (
            f"Sidestep {side_name} {step:g} m with move(right_m={side * step:+.1f}) (the nose "
            f"stays fixed), then re-issue {goal_text} from there."
        )

    def _require_fresh(self, updated_monotonic: float | None, label: str) -> None:
        if not self._fresh(updated_monotonic):
            age = math.inf if updated_monotonic is None else max(0.0, time.monotonic() - float(updated_monotonic))
            raise RuntimeError(f"vehicle {label} is stale ({age:.2f}s); entering hold")

    @staticmethod
    def _sim_time_s(telemetry: Telemetry) -> float | None:
        """Autopilot boot time in seconds (SYSTEM_TIME), or None when unknown."""
        if telemetry.time_boot_ms is None:
            return None
        value = float(telemetry.time_boot_ms) / 1000.0
        return value if math.isfinite(value) and value > 0 else None

    def _command_zero_velocity(self, yaw_hold_deg: float | None = None) -> None:
        self._command(self.flight.set_velocity_ned, 0.0, 0.0, 0.0, yaw_deg=yaw_hold_deg)

    def _gimbal_pitch(self, requested: float) -> float:
        """``requested`` clamped to the gimbal's pitch range (call only with a gimbal)."""
        settings = self.gimbal.settings
        return max(settings.pitch_min_deg, min(settings.pitch_max_deg, requested))

    def _gimbal_yaw(self, requested: float) -> float:
        """``requested`` clamped to the gimbal's yaw range around the nose (call only with a gimbal)."""
        limit = self.gimbal.settings.yaw_limit_deg
        return max(-limit, min(limit, requested))

    def _restore_precision_camera(self) -> None:
        """Restore the camera and release the precision landing lease under _command_lock."""
        self._aim_camera()
        with self._lock:
            self._precision.gimbal_requested_at = None

    def _aim_camera(self) -> None:
        """Point the gimbal at the commanded pitch and yaw (``look``, else the configured default pitch, facing the nose)."""
        if self.gimbal is None:
            return
        with self._lock:
            pitch = self._gimbal_pitch(self._look_pitch_deg)
            yaw = self._gimbal_yaw(self._look_yaw_deg)
        try:
            self.gimbal.point(pitch, yaw)
        except Exception as exc:  # camera aiming must never block flight
            logger.warning("could not aim the gimbal: %s", exc)

    def _point_gimbal(
        self,
        pitch: float,
        yaw: float,
        *,
        speed_deg_s: float | None = None,
        duration_s: float | None = None,
    ) -> None:
        if self.gimbal is None:
            return
        kwargs: dict[str, Any] = {}
        if speed_deg_s is not None:
            kwargs["speed_deg_s"] = speed_deg_s
        if duration_s is not None:
            kwargs["duration_s"] = duration_s
        if not kwargs:
            self.gimbal.point(pitch, yaw)
            return
        try:
            self.gimbal.point(pitch, yaw, **kwargs)
        except TypeError:
            self.gimbal.point(pitch, yaw)

    def look(
        self,
        pitch_deg: float,
        yaw_deg: float = 0.0,
        *,
        speed_deg_s: float | None = None,
        duration_s: float | None = None,
    ) -> dict[str, Any]:
        """Point the gimbal: earth-frame ``pitch_deg`` (negative down, -90 straight down) and
        ``yaw_deg`` relative to the nose (positive right, 0 = straight ahead), smoothly slewed at
        ``speed_deg_s`` or over ``duration_s`` (defaults to ``gimbal.default_slew_rate_deg_s``).

        The direction holds through later skills, take-off and a preempted precision landing until
        changed. Refused without a gimbal (a fixed camera) or while it reports no attitude, under a
        pilot override, and while RTH/LAND own the camera for precision landing.
        """
        requested = float(pitch_deg)
        requested_yaw = float(yaw_deg)
        if not math.isfinite(requested):
            raise ValueError("pitch_deg must be a finite number")
        if not math.isfinite(requested_yaw):
            raise ValueError("yaw_deg must be a finite number")
        if speed_deg_s is not None and duration_s is not None:
            raise ValueError("specify either speed_deg_s or duration_s, not both")
        req_speed: float | None = None
        if speed_deg_s is not None:
            req_speed = float(speed_deg_s)
            if not math.isfinite(req_speed) or not 1.0 <= req_speed <= 180.0:
                raise ValueError("speed_deg_s must be between 1 and 180 deg/s")
        req_duration: float | None = None
        if duration_s is not None:
            req_duration = float(duration_s)
            if not math.isfinite(req_duration) or not 0.05 <= req_duration <= 30.0:
                raise ValueError("duration_s must be between 0.05 and 30 s")
        if self.gimbal is None:
            raise RuntimeError(
                "no gimbal is configured, so the camera is fixed; turn the vehicle to look around"
            )
        if self.gimbal.attitude() is None:
            raise RuntimeError(
                "the gimbal reports no attitude (GIMBAL_DEVICE_ATTITUDE_STATUS), so the camera is "
                "treated as fixed; turn the vehicle to look around"
            )
        pitch = self._gimbal_pitch(requested)
        yaw = self._gimbal_yaw(requested_yaw)
        with self._command_lock:
            with self._lock:
                if self._pilot_override is not None:
                    raise RuntimeError(self._pilot_override_message())
                if self._operator_lock is not None:
                    # The operator's emergency locks every AI actuator, the camera included.
                    raise RuntimeError(self._operator_lock_message())
                if self._precision.fallback_mode is not None or self._precision.gimbal_requested_at is not None:
                    raise RuntimeError("RTH/LAND owns the camera for precision landing; look after it ends")
                self._look_pitch_deg = pitch
                self._look_yaw_deg = yaw
            self._point_gimbal(pitch, yaw, speed_deg_s=req_speed, duration_s=req_duration)
        settings = self.gimbal.settings
        limits = []
        if pitch != requested:
            limits.append(f"gimbal pitch limited to {settings.pitch_min_deg:g}..{settings.pitch_max_deg:g} deg")
        if yaw != requested_yaw:
            limits.append(f"gimbal yaw limited to ±{settings.yaw_limit_deg:g} deg from the nose")
        out: dict[str, Any] = {
            "requested_pitch_deg": requested,
            "pitch_deg": pitch,
            "requested_yaw_deg": requested_yaw,
            "yaw_deg": yaw,
            "smooth": True,
            "clamp_reason": "; ".join(limits) or None,
        }
        if req_speed is not None:
            out["speed_deg_s"] = req_speed
        elif req_duration is not None:
            out["duration_s"] = req_duration
        else:
            out["speed_deg_s"] = float(getattr(settings, "default_slew_rate_deg_s", 45.0))
        return out

    def _safe_hold(self) -> None:
        self._command(self._flight_hold)

    def _flight_hold(self) -> None:
        """GUIDED zero-velocity hold sent directly; callers own command ordering.

        Once telemetry confirms GUIDED only the setpoint is sent (see _command_mode).
        """
        if self._mode_confirmed("GUIDED"):
            self.flight.set_velocity_ned(0.0, 0.0, 0.0)
            return
        with self._lock:
            self._pending_mode = ("GUIDED", time.monotonic())
        self.flight.hold()

    def _publish_task_finished(self, task: SkillTask) -> None:
        if task._finished_event_published:
            return
        task._finished_event_published = True
        summary = f"{task.skill} task {task.status}"
        if task.skill == "take_off" and task.status in ("failed", "expired") and task.error:
            summary = (
                task.error if task.error.startswith("take-off expired")
                else f"Take-off {task.status}: {task.error}"
            )
        self._publish_event(
            "task_finished",
            summary,
            task_id=task.task_id,
            skill=task.skill,
            status=task.status,
            error=task.error,
        )

    def _finish(self, task: SkillTask, status: str, error: str | None) -> None:
        task.terminate(status, error)
        if self._active_id == task.task_id:
            self._active_id = None
        if self._telemetry().armed:
            self._enter_hold_locked()
        else:
            # On the ground nothing needs holding: no zero-velocity stream and no link-loss RTL.
            self._enter_idle_locked()
        self._publish_task_finished(task)

    @staticmethod
    def _task_dict(task: SkillTask) -> dict[str, Any]:
        result = {
            "task_id": task.task_id,
            "skill": task.skill,
            "status": task.status,
            "created_at": task.created_at,
            "requested_target": task.requested_target,
            "executed_target": task.executed_target,
            "clamp_reason": task.clamp_reason,
            "result": task.result,
            "error": task.error,
            "reason": task.reason,
            "wait_reason": task.wait_reason,
        }
        return result

    def get_task_status(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            try:
                task = self._tasks[task_id]
            except KeyError as exc:
                raise KeyError(f"unknown task_id {task_id!r}") from exc
            return self._task_dict(task)

    def note_supervisor_contact(self) -> None:
        """Record supervisory-link activity; idle-hold auto-RTH counts from the last contact."""
        self._last_supervisor_contact = time.monotonic()

    def cancel(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise KeyError(f"unknown task_id {task_id!r}")
            if task.status in TERMINAL_TASK_STATUSES:
                return self._task_dict(task)
            if task.task_id == self._active_id:
                task.cancel_requested = True
            else:
                task.terminate("cancelled", "task cancelled before execution")
                self._publish_task_finished(task)
            return self._task_dict(task)

    def _emergency(
        self,
        action: str,
        *,
        source: str | None = "executor",
        expected_epoch: int | None = None,
    ) -> dict[str, Any] | None:
        """Preempt all work and command ``action``; ``expected_epoch`` makes it conditional.

        The epoch bump and the autopilot command happen under one _command_lock hold, so any worker
        command validated against the old epoch was sent before this one and cannot follow it.
        """
        preempted: list[SkillTask] = []
        with self._command_lock:
            with self._lock:
                if expected_epoch is not None and expected_epoch != self._command_epoch:
                    return None
                # Only the operator (or HORUS itself: source None, the link-loss RTH) may act on
                # an operator emergency; the AI's own hold/rth/land would undo it.
                if self._operator_lock is not None and source not in (None, "operator"):
                    raise RuntimeError(self._operator_lock_message())
                if self._pilot_override is not None:
                    if expected_epoch is not None:
                        return None
                    raise RuntimeError(self._pilot_override_message())
                self._command_epoch += 1
                if source == "operator":
                    self._operator_lock = action
                preempted = self._cancel_all_tasks_locked(f"preempted by emergency {action}")
                self._holding_since = time.monotonic()
                self._auto_rth_after_hold = action == "hold"
                camera_down = self._precision.reset(unavailable=False)
                self._precision.fallback_mode = _ACTION_MODES.get(action)
                restore_default_pitch = action == "hold" and camera_down
                state = ExecutorState.RTH if action == "rth" else ExecutorState.HOLDING
                self._state = state
            if action == "hold":
                self._flight_hold()
                if restore_default_pitch:
                    self._aim_camera()
            elif action in _ACTION_MODES:
                self._send_mode(_ACTION_MODES[action])
        for task in preempted:
            self._publish_task_finished(task)
        if source is not None:
            self._publish_event(
                "emergency",
                f"Emergency {action} requested",
                action=action,
                source=source,
            )
        return {"action": action, "state": state.value, "preempted": True}

    def hold(self, *, source: str | None = "executor") -> dict[str, Any]:
        return self._emergency("hold", source=source)

    def rth(self, *, source: str | None = "executor") -> dict[str, Any]:
        return self._emergency("rth", source=source)

    def land(self, *, source: str | None = "executor") -> dict[str, Any]:
        return self._emergency("land", source=source)

    def release_operator_lock(self) -> dict[str, Any]:
        """End the operator's control after an operator emergency; the AI may fly again."""
        with self._lock:
            released, self._operator_lock = self._operator_lock, None
        return {"released": released}

    def _operator_lock_message(self) -> str:
        return (
            f"operator emergency {self._operator_lock} in effect: the operator has the drone, and "
            "flight commands from the AI are refused until the operator's next mission"
        )

    def _cancel_all_tasks_locked(self, reason: str) -> list[SkillTask]:
        """Cancel every queued/running task and clear the queue; call with _lock held."""
        preempted: list[SkillTask] = []
        for task in self._tasks.values():
            if task.status in ("queued", "running"):
                task.terminate("cancelled", reason)
                preempted.append(task)
        self._active_id = None
        self._queue.clear()
        return preempted
