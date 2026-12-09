"""Autonomous Vision Mode MCP tools (autonomous 20 Hz skills, smart compass search, & state inspection)."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from horus.mcp_server.context import ToolContext, to_json
from horus.autonomy.skills import COORD_GUIDE_TEXT
from horus.autonomy.vision_engine import render_target_snapshot_jpeg, wrap_angle_deg


_FLIGHT_TOOLS_STILL_WORK = "Flight tools such as take_off, goto, move, turn, hold and land still work."


def _vision_unavailable(ctx: ToolContext) -> dict[str, Any]:
    """Why the camera vision tools are off, and what to do next."""
    mgr = getattr(ctx, "control_mode_manager", None)
    if mgr is None:
        return {
            "status": "error",
            "error_kind": "vision_unavailable",
            "message": (
                "This drone board has no Autonomous Vision Mode, so the camera vision tools are off. "
                f"{_FLIGHT_TOOLS_STILL_WORK} Tell the operator."
            ),
        }
    error = getattr(mgr, "last_error", None)
    if error:
        return {
            "status": "error",
            "error_kind": "vision_unavailable",
            "message": (
                f"Autonomous Vision Mode could not start: {error}. "
                "The camera vision tools stay off until this is fixed, and calling them again will not help. "
                f"{_FLIGHT_TOOLS_STILL_WORK} "
                "Tell the operator what is missing: HORUS Studio Settings -> Flight Control Engine "
                "lists each missing item and how to fix it."
            ),
        }
    if mgr.control_system == "autonomy":
        return {
            "status": "error",
            "error_kind": "vision_unavailable",
            "message": "Autonomous Vision Mode is still starting. Wait a few seconds, then call the tool again.",
        }
    return {
        "status": "error",
        "error_kind": "wrong_mode",
        "message": (
            "Classic Agent Mode is running, so the camera vision tools are off. "
            f"{_FLIGHT_TOOLS_STILL_WORK} "
            "To use them, ask the operator to switch to Autonomous Vision Mode in "
            "HORUS Studio Settings -> Flight Control Engine."
        ),
    }


def _wrong_mode_response(ctx: ToolContext) -> list[Any]:
    from mcp.types import TextContent

    return [TextContent(type="text", text=to_json(_vision_unavailable(ctx)))]


def _format_skill_result(result: dict[str, Any]) -> list[Any]:
    from mcp.server.fastmcp.utilities.types import Image
    from mcp.types import TextContent

    payload = dict(result)
    jpeg = payload.pop("snapshot_jpeg", None)
    # Per-tile panorama pictures (look_around include_tiles): each tile is its own
    # image block in views[] order, after the panorama, before the JSON text.
    tile_jpegs = payload.pop("tile_jpegs", None)
    blocks: list[Any] = []
    if isinstance(jpeg, (bytes, bytearray)) and len(jpeg) > 0:
        blocks.append(Image(data=bytes(jpeg), format="jpeg"))
    if isinstance(tile_jpegs, (list, tuple)):
        for tile in tile_jpegs:
            if isinstance(tile, (bytes, bytearray)) and len(tile) > 0:
                blocks.append(Image(data=bytes(tile), format="jpeg"))
    blocks.append(TextContent(type="text", text=to_json(payload)))
    return blocks


def _require_autonomy(ctx: ToolContext):
    mgr = getattr(ctx, "control_mode_manager", None)
    if mgr is None or mgr.control_system != "autonomy" or mgr.skills is None:
        return None
    return mgr


async def set_environment_mode(ctx: ToolContext, mode: Literal["indoor", "outdoor"]) -> str:
    """Switch the depth and safety profile: indoor (slow, tight) or outdoor (faster, wider)."""
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return to_json(_vision_unavailable(ctx))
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
    include_tiles: bool = True,
) -> list[Any]:
    """Capture a labeled 4-view (2x2) compass panorama in one call.

    Each `views[]` entry reports its own `frame_id`, compass heading and
    `tile_origin_px`/`tile_size_px`; pass that frame_id to `zoom_frame` to inspect a tile
    without turning back. The stitched panorama itself has no frame_id. The result also
    reports the start/end heading and drift: a target in one tile is not in the live
    picture after the panorama turns back, so the easiest next step is
    `look(pitch_deg=-25, heading_deg=<that view's heading_deg>)`, then
    `capture_snapshot()` and lock in that normal picture. By default each tile is also
    returned as its own picture (after the panorama, in `views[]` order), so points can
    be read directly in a tile picture instead of converting stitched-panorama
    coordinates; pass `include_tiles=False` to save the extra pictures.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response(ctx)
    res = await asyncio.to_thread(
        mgr.skills.look_around,
        num_views,
        pitch_deg,
        environment,
        include_tiles,
    )
    return _format_skill_result(res)


async def lock_target(
    ctx: ToolContext,
    point: list[float] | None = None,
    bbox: list[float] | None = None,
    description: str = "target",
    box_size: float | None = None,
    coord_space: Literal["norm", "0_1000", "pixels"] = "norm",
    frame_id: int | None = None,
    environment: Literal["indoor", "outdoor"] | None = None,
    candidate_id: int | None = None,
) -> list[Any]:
    """Start tracking a target at `point`, `bbox`, or `candidate_id`, without flying. First step of a find.

    Send the snapshot's `frame_id` and `coord_space="norm"` (or `candidate_id` from the
    snapshot/scan_candidates when game-truth candidates are available). On "success", keep
    `lock.track_id` for approach_target, and check the returned picture: the box must
    hold only the target. `lock.slant_distance_m` is the direct camera-to-target
    distance (`lock.distance_m` is its alias) and `lock.horizontal_distance_m` the
    ground estimate for stop bands. Lock from far away is fine (approach_target corrects the rough
    distance), but only when you are SURE it is the right thing - enlarge it with
    zoom_frame first when small or unclear. A box covering something else means: fly
    closer and lock again, do not approach.

    On "no_lock" nothing is locked (`lock.track_id` is null, nothing flies): the
    tracker saw no clear outline, or it was too small, or the mask changed size by
    4x or more between your inspected frame and the live frame (`seed_suspect_forward`
    - the camera had turned away from the inspected picture, so the live mask is a
    different object; point the camera back, capture, and lock there). For too small, `fly_closer`
    suggests one short goto leg toward the target (use it only when the identity is
    confirmed). A failed lock moves neither drone nor camera, so points from the same
    picture stay valid; a successful lock turns the camera, so capture a new picture
    before reusing old points. When your frame is not the live frame, the returned
    picture is the live one (`returned_image_is_seed_frame` is false): verify the box
    in that live picture holds only the target before approaching.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response(ctx)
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
    """Ask the visual spotter to find `description` and lock it.

    Returns `success` with a lock, `not_found` with a panorama for manual search, or
    `needs_agent_point` in agent-vision mode (spot and lock the returned image yourself).
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response(ctx)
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
    coord_space: Literal["norm", "0_1000", "pixels"] = "norm",
    frame_id: int | None = None,
    max_distance_m: float | None = None,
    max_travel_m: float | None = None,
) -> list[Any]:
    """Fly to a locked target and stop `stop_distance_m` away from it (on the ground).

    Prefer `track_id` from lock_target. Stop distances are horizontal (ground)
    distances; `lock.distance_m` is the direct distance from the camera, so it reads
    larger at height even on success - check `lock.horizontal_distance_m`. On
    "success" the find is complete: do not fly on searching. `already_in_range=true`:
    already close enough, it did not move. If you locked while already closer than
    the stop distance on the ground (for example almost overhead), it backs away
    into the stop band instead - that retreat is expected, not a failure.
    `checkpoint`: keep going with the same
    lock. `no_lock`/`not_found`: spot it again. `target_lost`: holding, spot again.
    `blocked`/`stalled`: go around. `not_airborne`: take off first.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response(ctx)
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
        frame_id=frame_id,
        max_distance_m=max_distance_m,
        max_travel_m=max_travel_m,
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
    coord_space: Literal["norm", "0_1000", "pixels"] = "norm",
    candidate_id: int | None = None,
    frame_id: int | None = None,
) -> list[Any]:
    """Follow a moving target at `follow_distance_m`, keeping it centered in view.

    Pass `track_id` from `lock_target` (preferred), or `point`/`bbox`/`candidate_id` with
    `frame_id` and `coord_space="norm"` to lock and follow in one call.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response(ctx)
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
        candidate_id=candidate_id,
        frame_id=frame_id,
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
    coord_space: Literal["norm", "0_1000", "pixels"] = "norm",
    frame_id: int | None = None,
) -> list[Any]:
    """Orbit a target at `orbit_radius_m` while keeping it centered in view.

    Pass `track_id` from `lock_target` (preferred), or `point`/`bbox` with `frame_id` and
    `coord_space="norm"` to lock and orbit in one call.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response(ctx)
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
        frame_id=frame_id,
    )
    return _format_skill_result(res)


async def scan_candidates(
    ctx: ToolContext,
    classes: list[str] | None = None,
    scan_if_empty: bool = False,
    ignore_track_ids: list[int] | None = None,
    environment: Literal["indoor", "outdoor"] | None = None,
) -> list[Any]:
    """Capture the current frame with visible candidates, depth clearances, and any active target lock."""
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response(ctx)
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
    """Turn by `delta_yaw_deg`, wait for the turn to settle, then capture a fresh frame.

    Inspect the initial view with `capture_snapshot()` before sweeping. For a 360 search
    prefer one `look_around(num_views=4, pitch_deg=-25)` over chained 45-degree turns.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response(ctx)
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
    """Clear the active visual target lock and return the camera overlay to idle."""
    mgr = getattr(ctx, "control_mode_manager", None)
    if mgr is None:
        return to_json({"status": "cleared", "message": "Idle."})
    res = await asyncio.to_thread(mgr.clear_target_lock)
    return to_json(res)


def get_drone_state(ctx: ToolContext) -> str:
    """Return full vehicle telemetry and autonomy status (diagnostics; get_state is the mission view)."""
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
    coord_space: Literal["norm", "0_1000", "pixels"] = "norm",
    include_image: bool = True,
    frame_id: int | None = None,
) -> list[Any]:
    """Measure distances to `point`, `bbox`, `points`, or between two points. Read-only.

    Send the inspected picture's `frame_id` (same id as zoom_frame/lock_target): the
    picture stays available 90 s and is measured from where the drone was when it took
    it, so capture, zoom, measure and lock can chain on one picture. Returns per-point
    `slant_distance_m` (direct camera-to-that-point distance; `distance_m` is kept as
    its alias), `optical_depth_m`, `horizontal_distance_m` when a world pose is
    available, and `world_pose` (north_m, east_m, up_m from home); with `point` +
    `point_b` also the separation between them.
    `stale_frame` only when that picture has expired: capture a new one.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response(ctx)
    res = await asyncio.to_thread(
        mgr.skills.measure_distance,
        point,
        point_b,
        points,
        bbox,
        coord_space,
        include_image,
        frame_id,
    )
    return _format_skill_result(res)


async def zoom_frame(
    ctx: ToolContext,
    point: list[float] | None = None,
    bbox: list[float] | None = None,
    frame_id: int | None = None,
    zoom: float = 4.0,
    coord_space: Literal["norm", "0_1000", "pixels"] = "norm",
    include_image: bool = True,
) -> list[Any]:
    """Enlarge a small part of a captured picture, without flying. Read-only.

    Send a `point` or `bbox` from a captured picture plus its `frame_id`. Returns the
    enlarged crop and `crop_norm`, which converts points in the crop back to the
    original picture. `lock_point` is the point you asked to enlarge, where
    `depth_at_inspected_point_m`/`world_pose` were measured (`measured_point_norm`;
    `distance_m` is kept as an alias of the depth): lock it directly
    only when the target is actually there; otherwise convert the target's place in
    the crop with `crop_norm` and lock that. Never goto this `world_pose` itself: it
    is the inspected point's estimate (it can be ground behind the target), and flying
    there can put you over the target; lock and let `approach_target` fly, or stop well
    short of the estimate.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response(ctx)
    res = await asyncio.to_thread(
        mgr.skills.zoom_frame,
        point,
        bbox,
        frame_id,
        zoom,
        coord_space,
        include_image,
    )
    return _format_skill_result(res)


def capture_snapshot(
    ctx: ToolContext,
    include_hud: bool = False,
    include_coord_guide: bool = False,
) -> list[Any]:
    """Take the current camera picture, with its frame_id, pose, battery, candidates and lock status.

    The picture itself is the coordinate frame: x 0.0 left -> 1.0 right, y 0.0 top ->
    1.0 bottom, with no grid, numbers, border or padding. Aim points at the center of
    the target's body and send this frame_id to lock_target, zoom_frame and
    measure_distance: the picture stays available for 90 s. `vehicle_pose` is where
    the drone was when it took the picture. heading_deg is the drone's compass
    direction, gimbal_yaw_deg is the camera relative to the nose, and
    camera_world_bearing_deg is the compass direction the picture looks at.
    The full coordinate guide text is sent once per board session (first picture
    result), then replaced by a short omitted-note; pass
    `include_coord_guide=True` to resend it (for example when you joined a session
    already in progress).
    """
    from mcp.server.fastmcp.utilities.types import Image
    from mcp.types import TextContent

    mgr = _require_autonomy(ctx)
    if mgr is None or mgr.vision is None:
        return _wrong_mode_response(ctx)
    snap = mgr.vision.latest_snapshot()
    if snap is None:
        return [TextContent(type="text", text=to_json({"status": "error", "message": "Waiting for camera frame."}))]
    # Keep the exact frame the agent is about to inspect so a later lock_target(frame_id=...)
    # does not find it expired from the short live ring.
    mgr.vision.pin_frame(snap.frame_id)
    h, w = snap.bgr_frame.shape[:2]
    target = snap.locked_target
    # Agent snapshots are clean: no grid, numbers, border or padding.
    if include_hud:
        rendered = mgr.render_latest_frame(hud=True, coord_grid=False, snapshot=snap)
        jpeg = rendered[0] if rendered else render_target_snapshot_jpeg(snap.bgr_frame, target)
    elif target is not None:
        jpeg = render_target_snapshot_jpeg(snap.bgr_frame, target, phase="locked")
    else:
        jpeg = render_target_snapshot_jpeg(snap.bgr_frame, None, phase="idle")

    telem = ctx.flight.telemetry()
    pose = getattr(telem, "pose", None)
    up_m = float(getattr(pose, "up_m", 0.0)) if pose is not None else 0.0
    airborne = bool(getattr(telem, "armed", False) or (pose is not None and up_m >= 0.35))

    heading_deg = getattr(snap, "capture_heading_deg", None)
    if heading_deg is None:
        heading_deg = getattr(telem, "heading_deg", None)
    gimbal_yaw_deg = getattr(snap, "capture_gimbal_yaw_deg", None)
    gimbal_pitch_deg = getattr(snap, "capture_gimbal_pitch_deg", None)
    camera_world_bearing_deg = None
    if (
        isinstance(heading_deg, (int, float))
        and not isinstance(heading_deg, bool)
        and isinstance(gimbal_yaw_deg, (int, float))
        and not isinstance(gimbal_yaw_deg, bool)
    ):
        camera_world_bearing_deg = round(
            wrap_angle_deg(float(heading_deg) + float(gimbal_yaw_deg)), 1
        )

    workflow = (
        "FIND FLOW: read [x, y] at the target's body center. The tracker can lock from far away "
        "and distance_m there is approximate - approach_target closes it - so lock and fly "
        "only when you are SURE the sighting is the target (zoom_frame to confirm identity "
        "when small/ambiguous; if unsure, fly closer first). Then call "
        f"lock_target(point=[x, y], frame_id={snap.frame_id}, coord_space='norm'), check the "
        "returned box contains only the target, and call "
        "approach_target(track_id=<lock.track_id>, stop_distance_m=3.0, max_distance_m=4.5). "
        "A find is only complete after approach_target returns status='success'."
    )
    if target is not None:
        dist = getattr(target, "distance_m", None)
        _verify_lock = (
            "First check this picture: the box must hold ONLY that target. If the box is on a "
            "different object, call clear_target_lock() and re-spot it - do not approach on the "
            "tracker ID alone. "
        )
        if isinstance(dist, (int, float)) and not isinstance(dist, bool) and dist <= 4.5:
            next_hint = (
                f"LOCK ACTIVE #{target.track_id} at {float(dist):.2f}m. {_verify_lock}If it is correct, call "
                f"approach_target(track_id={target.track_id}, stop_distance_m=3.0, "
                "max_distance_m=4.5); if it returns success without flying, the find is complete. "
                "Do NOT fly a new search leg. If the box looks small or partly hidden, call "
                f"zoom_frame(bbox={[round(float(v), 4) for v in target.bbox_norm]}, "
                f"frame_id={snap.frame_id}, zoom=4) once to confirm identity, then report. "
                "Only re-search if the zoom clearly shows a different object or the tracker is lost."
            )
        elif isinstance(dist, (int, float)) and not isinstance(dist, bool):
            next_hint = (
                f"LOCK ACTIVE #{target.track_id} at {float(dist):.2f}m. {_verify_lock}If the box contains only "
                "the target, call "
                f"approach_target(track_id={target.track_id}, stop_distance_m=3.0, "
                "max_distance_m=4.5) and require status='success'. If the box also covers a "
                "neighbouring object, fly closer and re-lock instead of approaching on it."
            )
        else:
            next_hint = (
                f"LOCK ACTIVE #{target.track_id}. Call "
                f"approach_target(track_id={target.track_id}, stop_distance_m=3.0, "
                "max_distance_m=4.5) and require status='success'."
            )
    else:
        next_hint = workflow
    if not airborne:
        next_hint = (
            "Vehicle is DISARMED ON THE GROUND. For any find/search/inspect/approach task call "
            "take_off(altitude_m=3.0) and wait_for_task(task_id) until status=='succeeded' FIRST. "
            + next_hint
        )

    capture_pose = getattr(snap, "capture_pose", None)
    if capture_pose is not None:
        vehicle_pose = {
            "north_m": round(float(capture_pose[0]), 2),
            "east_m": round(float(capture_pose[1]), 2),
            "up_m": round(float(capture_pose[2]), 2),
        }
    elif pose is not None:
        vehicle_pose = {
            "north_m": round(float(getattr(pose, "north_m", 0.0)), 2),
            "east_m": round(float(getattr(pose, "east_m", 0.0)), 2),
            "up_m": round(float(getattr(pose, "up_m", 0.0)), 2),
        }
    else:
        vehicle_pose = None
    battery_pct = getattr(telem, "battery_remaining_pct", None)

    meta: dict[str, Any] = {
        "status": "success",
        "airborne": airborne,
        "frame_id": snap.frame_id,
        "image_size": [int(w), int(h)],
        "environment_mode": snap.environment_mode,
        "vehicle_pose": vehicle_pose,
        "battery_remaining_pct": (
            None if not isinstance(battery_pct, (int, float)) or isinstance(battery_pct, bool) else battery_pct
        ),
        "clearance_m": None if snap.clearance_m is None else round(snap.clearance_m, 2),
        "heading_deg": None if heading_deg is None else round(float(heading_deg), 1),
        "gimbal_yaw_deg": None if gimbal_yaw_deg is None else round(float(gimbal_yaw_deg), 1),
        "gimbal_pitch_deg": (
            None if gimbal_pitch_deg is None else round(float(gimbal_pitch_deg), 1)
        ),
        "camera_world_bearing_deg": camera_world_bearing_deg,
        "camera_note": (
            "heading_deg is the vehicle compass heading; gimbal_yaw_deg is relative to the nose; "
            "camera_world_bearing_deg is the compass direction this image looks at. Never pass "
            "gimbal_yaw_deg as a compass heading."
        ),
        "locked_target": target.to_dict() if target is not None else None,
        "candidates": snap.candidate_dicts(),
        **({"game_frame": snap.game_frame} if snap.oracle_candidates is not None else {}),
        "coordinate_space": {
            "name": "norm",
            "origin": "top-left",
            "frame": "the returned JPEG itself; no border and no padding",
            "x": "0.0 = left edge, 1.0 = right edge",
            "y": "0.0 = top edge, 1.0 = bottom edge",
            "clean": "no grid, numbers, border, or padding by default",
            "pixel_note": "pixel coordinates are relative to this image, whose size is image_size",
            "pass": (
                "point=[x, y] or bbox=[x1, y1, x2, y2] with coord_space='norm' (default); "
                "use '0_1000' or 'pixels' explicitly when that is what your model emits"
            ),
        },
        "next": next_hint,
    }
    if getattr(mgr, "grounding_provider_name", "agent") == "agent":
        _guide = None
        _once = getattr(mgr.skills, "coord_guide_once", None)
        if callable(_once):
            _guide = _once("coord", COORD_GUIDE_TEXT, force=bool(include_coord_guide))
        else:  # skills doubles without the once-helper keep the old always-send behaviour
            _guide = COORD_GUIDE_TEXT
        if _guide is not None:
            meta["coord_guide"] = _guide
        else:
            meta["coord_guide_omitted"] = True
            meta["coord_guide_note"] = (
                "Full coordinate guide already sent this session (see the first "
                "capture_snapshot result); points are norm fractions in the returned "
                "picture - send that picture's frame_id with coord_space='norm'. "
                "capture_snapshot(include_coord_guide=True) resends the full guide."
            )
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
        zoom_frame,
        capture_snapshot,
    ):
        ctx.tool(fn, structured_output=False)
