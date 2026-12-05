"""Autonomous Vision Mode MCP tools (autonomous 20 Hz skills, smart compass search, & state inspection)."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from horus.mcp_server.context import ToolContext, to_json
from horus.autonomy.skills import COORD_GUIDE_TEXT
from horus.autonomy.vision_engine import render_target_snapshot_jpeg, wrap_angle_deg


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
    """Switch the depth and safety profile: indoor (slow, tight) or outdoor (faster, wider)."""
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
    """Capture a labeled 4-view (2x2) compass panorama in one call.

    Each `views[]` entry reports its own `frame_id`, compass heading and
    `tile_origin_px`/`tile_size_px`; pass that frame_id to `zoom_frame` to inspect a tile
    without turning back. The stitched panorama itself has no frame_id.
    """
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
    coord_space: Literal["norm", "0_1000", "pixels"] = "norm",
    frame_id: int | None = None,
    environment: Literal["indoor", "outdoor"] | None = None,
) -> list[Any]:
    """Lock a target at `point` or `bbox` without flying. Step 1 of a find.

    Pass the snapshot's `frame_id` and `coord_space="norm"`. Returns `success` with
    `lock.track_id` when SAM 2.1 confirms a mask, or `no_lock` when it cannot segment
    (nothing flies). Locking from far away is fine - DAM4SAM tracks the mask and
    `approach_target` closes the (at range, approximate) distance - but ONLY when you are
    sure the sighting is the target: `zoom_frame` to confirm identity when it is small or
    ambiguous, and check the returned box contains only the target (a box that also covers
    a neighbour means identity is not confirmed - fly closer and lock again instead of
    approaching). A tight `bbox` is optional, never a substitute for certainty. Then call
    `approach_target(track_id=<lock.track_id>)`.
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
    coord_space: Literal["norm", "0_1000", "pixels"] = "norm",
    frame_id: int | None = None,
    max_distance_m: float | None = None,
    max_travel_m: float | None = None,
) -> list[Any]:
    """Fly to `stop_distance_m` from a locked target, or lock and fly from a `point`/`bbox`.

    Prefer `track_id` from `lock_target`. Returns `success` when in range, with
    `lock.distance_m` and `lock.world_pose`; `already_in_range=true` means it did not move.
    `checkpoint` = keep going; `no_lock`/`not_found` = re-spot; `target_lost` = holding;
    `blocked`/`stalled` = reroute; `not_airborne` = take off first. Once `success`, the
    find is complete: do not fly a new search leg.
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
    frame_id: int | None = None,
) -> list[Any]:
    """Follow a moving target at `follow_distance_m`, keeping it centered in view.

    Pass `track_id` from `lock_target` (preferred), or `point`/`bbox` with `frame_id` and
    `coord_space="norm"` to lock and follow in one call.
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
    """Capture the current frame with depth clearances and any active target lock."""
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
    """Turn by `delta_yaw_deg`, wait for the turn to settle, then capture a fresh frame.

    Inspect the initial view with `capture_snapshot()` before sweeping. For a 360 search
    prefer one `look_around(num_views=4, pitch_deg=-25)` over chained 45-degree turns.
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
    """Measure metric distance and world position for `point`, `bbox`, `points`, or two points.

    Read-only: does not move the drone or disturb a lock. With `point` + `point_b` it also
    returns the 3D/horizontal/vertical separation. The result includes `distance_m` and
    `world_pose` (north_m, east_m, up_m). Pass the snapshot `frame_id` to reject a stale view
    (`status == "stale_frame"`).
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response()
    if frame_id is not None:
        snap = mgr.vision.latest_snapshot() if mgr.vision is not None else None
        if snap is None or int(snap.frame_id) != int(frame_id):
            return _format_skill_result({
                "status": "stale_frame",
                "error_kind": "stale_frame",
                "message": (
                    "measure_distance reads the live depth frame and the inspected frame has moved on; "
                    "capture_snapshot() again and use that frame_id, or lock_target(frame_id=...) to pin "
                    "a target before measuring."
                ),
                "requested_frame_id": int(frame_id),
                "current_frame_id": None if snap is None else int(snap.frame_id),
            })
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


async def zoom_frame(
    ctx: ToolContext,
    point: list[float] | None = None,
    bbox: list[float] | None = None,
    frame_id: int | None = None,
    zoom: float = 4.0,
    coord_space: Literal["norm", "0_1000", "pixels"] = "norm",
    include_image: bool = True,
) -> list[Any]:
    """Magnify a small or distant target in a camera frame without flying.

    Pass `point` or `bbox` from `capture_snapshot`/`look_around` plus its `frame_id`. Returns a
    640x480 crop, `crop_norm`, and `lock_point` in the original frame (pass it to
    `lock_target`). Read-only: does not move the drone or disturb a lock.
    """
    mgr = _require_autonomy(ctx)
    if mgr is None:
        return _wrong_mode_response()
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
) -> list[Any]:
    """Capture the clean camera frame with frame_id, airborne, heading and lock status.

    The JPEG is the coordinate frame: x 0.0 left -> 1.0 right, y 0.0 top -> 1.0 bottom,
    with no grid, numbers, border or padding. Read `[x, y]` at the target body center and
    pass this `frame_id` to `lock_target`/`zoom_frame`/`measure_distance`. The frame is
    pinned while you inspect it. `next` says what to do (take off when grounded; confirm
    once and stop after a successful approach). `heading_deg` is the vehicle compass,
    `gimbal_yaw_deg` is nose-relative, and `camera_world_bearing_deg` is the compass
    bearing this image looks at.
    """
    from mcp.server.fastmcp.utilities.types import Image
    from mcp.types import TextContent

    mgr = _require_autonomy(ctx)
    if mgr is None or mgr.vision is None:
        return _wrong_mode_response()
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
        rendered = mgr.render_latest_frame(hud=True, coord_grid=False)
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
        "FIND FLOW: read [x, y] at the target's body center. DAM4SAM can lock from far away "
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
        if isinstance(dist, (int, float)) and not isinstance(dist, bool) and dist <= 4.5:
            next_hint = (
                f"LOCK ACTIVE #{target.track_id} at {float(dist):.2f}m. Call "
                f"approach_target(track_id={target.track_id}, stop_distance_m=3.0, "
                "max_distance_m=4.5); if it returns success without flying, the find is complete. "
                "Do NOT fly a new search leg. If the box looks small or partly hidden, call "
                f"zoom_frame(bbox={[round(float(v), 4) for v in target.bbox_norm]}, "
                f"frame_id={snap.frame_id}, zoom=4) once to confirm identity, then report. "
                "Only re-search if the zoom clearly shows a different object or the tracker is lost."
            )
        elif isinstance(dist, (int, float)) and not isinstance(dist, bool):
            next_hint = (
                f"LOCK ACTIVE #{target.track_id} at {float(dist):.2f}m. If the box contains only "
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

    meta: dict[str, Any] = {
        "status": "success",
        "airborne": airborne,
        "frame_id": snap.frame_id,
        "image_size": [int(w), int(h)],
        "environment_mode": snap.environment_mode,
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
        "candidates": [target.to_candidate_dict()] if target is not None else [],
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
        zoom_frame,
        capture_snapshot,
    ):
        ctx.tool(fn, structured_output=False)
