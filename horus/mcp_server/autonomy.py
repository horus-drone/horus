"""Autonomous Vision Mode MCP tools (autonomous 20 Hz skills, smart compass search, & state inspection)."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from horus.mcp_server.context import ToolContext, to_json
from horus.autonomy.skills import COORD_GUIDE_TEXT
from horus.autonomy.vision_engine import render_target_snapshot_jpeg


def _wrong_mode_response() -> list[Any]:
    from mcp.types import TextContent

    return [
        TextContent(
            type="text",
            text=to_json({
                "status": "error",
                "error_kind": "wrong_mode",
                "message": (
                    "Autonomous Vision Mode is inactive (Classic Agent Mode is running). "
                    "Switch Flight Control Engine to Autonomous Vision Mode in HORUS Studio "
                    "Settings -> Flight Control Engine."
                ),
            }),
        )
    ]


def _format_skill_result(result: dict[str, Any]) -> list[Any]:
    from mcp.server.fastmcp.utilities.types import Image
    from mcp.types import TextContent

    payload = dict(result)
    jpeg = payload.pop("snapshot_jpeg", None)
    blocks: list[Any] = []
    if isinstance(jpeg, (bytes, bytearray)) and len(jpeg) > 0:
        blocks.append(Image(data=bytes(jpeg), format="jpeg"))
    blocks.append(TextContent(type="text", text=to_json(payload)))
    return blocks


def _require_autonomy(ctx: ToolContext):
    mgr = getattr(ctx, "control_mode_manager", None)
    if mgr is None or mgr.control_system != "autonomy" or mgr.skills is None:
        return None
    return mgr


async def set_environment_mode(ctx: ToolContext, mode: Literal["indoor", "outdoor"]) -> str:
    """Switch between Indoor and Outdoor depth & safety profiles (0.9 m/s indoor, 2.2 m/s outdoor)."""
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return to_json({
            "status": "error",
            "error_kind": "wrong_mode",
            "message": "Switch Flight Control Engine to Autonomous Vision Mode in Settings -> Flight Control Engine.",
        })
    target = await asyncio.to_thread(mgr.set_environment_mode, mode)
    return to_json({
        "status": "success",
        "environment_mode": target,
        "message": f"Environment mode set to {target}.",
    })


async def look_around(
    ctx: ToolContext,
    num_views: int = 4,
    pitch_deg: float = -15.0,
    environment: Literal["indoor", "outdoor"] | None = None,
) -> list[Any]:
    """Capture a labeled 2x2 360-degree 4-photo compass panorama (0 cloud spotter calls) with Depth Anything V2 clearances."""
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response()
    res = await asyncio.to_thread(
        mgr.skills.look_around,
        num_views,
        pitch_deg,
        environment,
    )
    return _format_skill_result(res)


async def lock_target(
    ctx: ToolContext,
    point: list[float] | None = None,
    bbox: list[float] | None = None,
    description: str = "target",
    box_size: float | None = None,
    coord_space: Literal["auto", "norm", "0_1000", "pixels"] = "auto",
    frame_id: int | None = None,
    environment: Literal["indoor", "outdoor"] | None = None,
    candidate_id: int | None = None,
) -> list[Any]:
    """Hold a target lock without flying.

    Pass normalized `[0.0..1.0]` coordinates read from `capture_snapshot` (x: 0=left..1=right,
    y: 0=top..1=bottom), or choose `coord_space="0_1000"` / `"pixels"`. In GTA, you can pass
    `candidate_id` from the snapshot or `scan_candidates` instead. Include that image's `frame_id`
    when using coordinates or an id from an earlier image.

    Usually you do not need this call: to fly to a target, pass the same `point` (or `bbox`) straight
    to `approach_target`, `follow_target` or `orbit_target` and the skill locks, flies and re-acquires
    in one call. Use `lock_target` only when you want a lock to survive until a later move.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response()
    res = await asyncio.to_thread(
        mgr.skills.lock_target,
        point,
        bbox,
        description,
        box_size,
        coord_space,
        frame_id,
        environment,
        candidate_id,
    )
    return _format_skill_result(res)


async def locate_and_lock(
    ctx: ToolContext,
    description: str,
    base_classes: list[str] | None = None,
    scan_360: bool = True,
    environment: Literal["indoor", "outdoor"] | None = None,
) -> list[Any]:
    """Find a target matching `description` with the active Visual Spotter and hold a lock.

    Pass the full natural-language target description in `description` (e.g. "person in red shirt").
    On miss during 360 search, returns `status == "not_found"` with a 2x2 compass panorama JPEG and
    per-heading Depth Anything V2 clearances so you can explore via `move`, `goto`, `turn`, or `look`.
    This needs an external Visual Spotter (Moondream/Gemini/Local). In Agent Vision mode it does not
    search: it returns `status == "needs_agent_point"` with a coordinate-grid frame for you to spot.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response()
    res = await asyncio.to_thread(
        mgr.skills.locate_and_lock,
        description,
        base_classes,
        scan_360,
        environment,
    )
    return _format_skill_result(res)


async def approach_target(
    ctx: ToolContext,
    description: str | None = None,
    track_id: int | None = None,
    base_classes: list[str] | None = None,
    stop_distance_m: float = 3.0,
    timeout_s: float = 45.0,
    environment: Literal["indoor", "outdoor"] | None = None,
    point: list[float] | None = None,
    bbox: list[float] | None = None,
    coord_space: Literal["auto", "norm", "0_1000", "pixels"] = "auto",
    max_distance_m: float | None = None,
    max_travel_m: float | None = None,
) -> list[Any]:
    """Fly carefully to `stop_distance_m` (minimum 1.0 m) toward a target or visible landmark to travel to.

    You can use this one-shot lock-and-fly skill both to approach targets and for click-to-fly
    travelling toward visible landmarks/areas in the frame (corners, doorways, trees, vehicles,
    benches; avoid blank sky or featureless ground where visual tracking can drift).
    Configure `stop_distance_m` (minimum 1.0 m), optional `max_distance_m` (>= `stop_distance_m`,
    allowing safe arrival anywhere inside `[stop_distance_m, max_distance_m]`), and optional
    `max_travel_m` (meters per leg) or a bounded `timeout_s` so HORUS pauses cleanly in hover at
    `status == "checkpoint"`, keeps the DAM4SAM lock alive, and returns an annotated snapshot with
    `traveled_m` and remaining distance so you can verify progress and continue, re-aim, or stop.
    Read normalized `point=[x, y]` (or `bbox=[x1, y1, x2, y2]`) from `capture_snapshot`, pass it
    here with `description`, and HORUS seeds DAM4SAM (SAM 2.1) + calibrated Depth Anything V2 fused
    with forward ToF rangefinding, flies smoothly with ArduCopter GUIDED, keeps the gimbal stabilized
    in world frame without shaking, and stops cleanly in range without riding past the target.
    Act on `status` (`success`, `checkpoint`, `no_lock`, `needs_agent_point`, `not_found`,
    `target_lost`, `blocked`, `stalled`, `pilot_override`, `grounding_unavailable`, `not_airborne`,
    `timeout`, `stopped`).
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response()
    res = await asyncio.to_thread(
        mgr.skills.approach_target,
        description,
        track_id,
        base_classes,
        stop_distance_m,
        timeout_s,
        environment,
        point,
        bbox,
        coord_space,
        max_distance_m,
        max_travel_m,
    )
    return _format_skill_result(res)


async def follow_target(
    ctx: ToolContext,
    description: str | None = None,
    track_id: int | None = None,
    base_classes: list[str] | None = None,
    follow_distance_m: float = 3.0,
    duration_s: float = 30.0,
    environment: Literal["indoor", "outdoor"] | None = None,
    point: list[float] | None = None,
    bbox: list[float] | None = None,
    coord_space: Literal["auto", "norm", "0_1000", "pixels"] = "auto",
    candidate_id: int | None = None,
    frame_id: int | None = None,
) -> list[Any]:
    """Follow a moving target at `follow_distance_m` (minimum 1.0 m; people enforce 1.8 m indoor / 2.5 m outdoor), keeping it centered in view.

    Pass a spotted `point=[x, y]`, `bbox=[x1, y1, x2, y2]`, or GTA `candidate_id` to lock and follow
    in one call. Use the associated `frame_id` to select from an earlier camera image.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response()
    res = await asyncio.to_thread(
        mgr.skills.follow_target,
        description,
        track_id,
        base_classes,
        follow_distance_m,
        duration_s,
        environment,
        point,
        bbox,
        coord_space,
        candidate_id,
        frame_id,
    )
    return _format_skill_result(res)


async def orbit_target(
    ctx: ToolContext,
    description: str | None = None,
    track_id: int | None = None,
    base_classes: list[str] | None = None,
    orbit_radius_m: float = 3.0,
    duration_s: float = 25.0,
    direction: Literal["cw", "ccw"] = "cw",
    environment: Literal["indoor", "outdoor"] | None = None,
    point: list[float] | None = None,
    bbox: list[float] | None = None,
    coord_space: Literal["auto", "norm", "0_1000", "pixels"] = "auto",
) -> list[Any]:
    """Orbit a target at `orbit_radius_m` (minimum 1.0 m; people enforce 1.8 m indoor / 2.5 m outdoor) while keeping it centered in view.

    Pass the spotted `point=[x, y]` or `bbox=[x1, y1, x2, y2]` to lock and orbit in one call, keeping the
    gimbal stabilized in world frame without shaking.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response()
    res = await asyncio.to_thread(
        mgr.skills.orbit_target,
        description,
        track_id,
        base_classes,
        orbit_radius_m,
        duration_s,
        direction,
        environment,
        point,
        bbox,
        coord_space,
    )
    return _format_skill_result(res)


async def scan_candidates(
    ctx: ToolContext,
    classes: list[str] | None = None,
    scan_if_empty: bool = False,
    ignore_track_ids: list[int] | None = None,
    environment: Literal["indoor", "outdoor"] | None = None,
) -> list[Any]:
    """Capture the current image, visible candidates, and any measured clearance."""
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response()
    res = await asyncio.to_thread(
        mgr.skills.scan_candidates,
        classes,
        scan_if_empty,
        ignore_track_ids,
        environment,
    )
    return _format_skill_result(res)


async def yaw_and_scan(
    ctx: ToolContext,
    classes: list[str] | str | None = None,
    delta_yaw_deg: float = 45.0,
    environment: Literal["indoor", "outdoor"] | None = None,
) -> list[Any]:
    """Rotate FIRST by `delta_yaw_deg`, wait for the physical turn to settle, and then capture a fresh frame with Depth Anything V2 clearance.

    Call `capture_snapshot()` before starting a `yaw_and_scan` sweep so you inspect the initial 0 deg view first.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response()
    desc = ", ".join(classes) if isinstance(classes, list) else str(classes or "")
    res = await asyncio.to_thread(
        mgr.skills.yaw_and_scan,
        desc,
        delta_yaw_deg,
        environment,
    )
    return _format_skill_result(res)


async def stop_and_hover(ctx: ToolContext) -> str:
    """Immediately cancel any active autonomous skill and command zero-velocity hover."""
    mgr = getattr(ctx, "control_mode_manager", None)
    if mgr is None:
        return to_json({"status": "stopped", "message": "Idle."})
    res = await asyncio.to_thread(mgr.stop_and_hover)
    return to_json(res)


async def clear_target_lock(ctx: ToolContext) -> str:
    """Clear the active DAM4SAM (SAM 2.1) visual target lock and return the camera HUD to idle."""
    mgr = getattr(ctx, "control_mode_manager", None)
    if mgr is None:
        return to_json({"status": "cleared", "message": "Idle."})
    res = await asyncio.to_thread(mgr.clear_target_lock)
    return to_json(res)


def get_drone_state(ctx: ToolContext) -> str:
    """Return full vehicle telemetry, safety profile, VisionEngine stats, and grounding call budget."""
    telem = ctx.flight.telemetry().as_dict()
    mgr = getattr(ctx, "control_mode_manager", None)
    autonomy_status = mgr.status() if mgr is not None else {"control_system": "classic"}
    return to_json({
        "vehicle": telem,
        "autonomy": autonomy_status,
    })


async def measure_distance(
    ctx: ToolContext,
    point: list[float] | None = None,
    point_b: list[float] | None = None,
    points: list[list[float]] | None = None,
    bbox: list[float] | None = None,
    coord_space: Literal["auto", "norm", "0_1000", "pixels"] = "auto",
    include_image: bool = True,
) -> list[Any]:
    """Measure calibrated Depth Anything V2 metric distance to any `point`, `bbox`, `points`, or 3D gap between `point` and `point_b`.

    Purely read-only: does not move the drone or disturb any active target lock.
    Pass `point=[x, y]` (from `capture_snapshot` grid) for a single target/surface distance, `bbox=[x1, y1, x2, y2]`
    for the median/min/max depth inside a region, `points=[[x1, y1], ...]` for up to 16 probes, or `point` +
    `point_b` to measure the 3D/horizontal/vertical separation between two points (e.g. doorway width, object height,
    or spacing between two objects). Omit coordinates to measure the center of the current frame. Returns
    line-of-sight `distance_m`, `horizontal_distance_m`, `vertical_delta_m`, `bearing_deg`, `elevation_deg`,
    estimated `world_pose` (`north_m`, `east_m`, `up_m`), and `between_points` when two points are given.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response()
    res = await asyncio.to_thread(
        mgr.skills.measure_distance,
        point,
        point_b,
        points,
        bbox,
        coord_space,
        include_image,
    )
    return _format_skill_result(res)


def capture_snapshot(
    ctx: ToolContext,
    include_hud: bool = False,
    coord_grid: bool | None = None,
) -> list[Any]:
    """Capture a camera JPEG with optional coordinate grid, visible candidates, and lock status.

    Inspects the current camera view and reports `airborne` plus `next` guidance (prompting you
    to call `take_off` + `wait_for_task` first if the drone is still disarmed on the ground).
    """
    from mcp.server.fastmcp.utilities.types import Image
    from mcp.types import TextContent

    mgr = _require_autonomy(ctx)
    if mgr is None or mgr.vision is None:
        return _wrong_mode_response()
    snap = mgr.vision.latest_snapshot()
    if snap is None:
        return [TextContent(type="text", text=to_json({"status": "error", "message": "Waiting for camera frame."}))]
    h, w = snap.bgr_frame.shape[:2]
    target = snap.locked_target
    use_grid = (
        getattr(mgr, "grounding_provider_name", "agent") == "agent"
        if coord_grid is None
        else bool(coord_grid)
    )
    if include_hud:
        rendered = mgr.render_latest_frame(hud=True, snapshot=snap)
        jpeg = rendered[0] if rendered else render_target_snapshot_jpeg(snap.bgr_frame, target, coord_grid=use_grid)
    elif target is not None:
        jpeg = render_target_snapshot_jpeg(snap.bgr_frame, target, phase="locked", coord_grid=use_grid)
    else:
        jpeg = render_target_snapshot_jpeg(snap.bgr_frame, None, phase="idle", coord_grid=use_grid)

    telem = ctx.flight.telemetry()
    pose = getattr(telem, "pose", None)
    up_m = float(getattr(pose, "up_m", 0.0)) if pose is not None else 0.0
    airborne = bool(getattr(telem, "armed", False) or (pose is not None and up_m >= 0.35))
    next_hint = (
        "Vehicle is currently DISARMED ON THE GROUND. For any find, search, inspect, or approach task, "
        "call take_off(altitude_m=3.0) and wait_for_task(task_id) until status == 'succeeded' FIRST, "
        "then call capture_snapshot() and approach_target(point=[x, y], description=...) to fly closer."
        if not airborne
        else (
            "If the target is visible, bracket it between the 0.1 dashed / 0.2 solid grid lines to read "
            "[x, y] on its body center and pass it straight to approach_target(point=[x, y], description=...) "
            "(or follow_target/orbit_target): one call locks, flies and tracks automatically."
        )
    )

    meta: dict[str, Any] = {
        "status": "success",
        "airborne": airborne,
        "frame_id": snap.frame_id,
        "image_size": [int(w), int(h)],
        "environment_mode": snap.environment_mode,
        "clearance_m": None if snap.clearance_m is None else round(snap.clearance_m, 2),
        "locked_target": target.to_dict() if target is not None else None,
        "candidates": snap.candidate_dicts(),
        **({"game_frame": snap.game_frame} if snap.oracle_candidates is not None else {}),
        "next": next_hint,
    }
    if use_grid:
        meta["coord_guide"] = COORD_GUIDE_TEXT
    return [
        Image(data=jpeg, format="jpeg"),
        TextContent(type="text", text=to_json(meta)),
    ]


def register(mcp: Any, ctx: ToolContext) -> None:
    ctx.tool(set_environment_mode)
    ctx.tool(stop_and_hover)
    ctx.tool(clear_target_lock)
    ctx.tool(get_drone_state)
    for fn in (
        look_around,
        lock_target,
        locate_and_lock,
        approach_target,
        follow_target,
        orbit_target,
        scan_candidates,
        yaw_and_scan,
        measure_distance,
        capture_snapshot,
    ):
        ctx.tool(fn, structured_output=False)
