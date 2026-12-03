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
    coord_space: Literal["norm", "0_1000", "pixels"] = "norm",
    frame_id: int | None = None,
    environment: Literal["indoor", "outdoor"] | None = None,
) -> list[Any]:
    """Lock DAM4SAM (SAM 2.1) + Depth Anything V2 on a spotted target, without flying.

    This is the FIRST step of every find/locate/approach task. Read `point=[x, y]` at the CENTER
    of the target's visible body from `capture_snapshot` (normalized: x 0=left..1=right, y
    0=top..1=bottom; the returned image itself is the frame, with no border offset), pass
    `coord_space="norm"`, and pass the snapshot's `frame_id` so the seed lands on the exact frame
    you inspected. For a small/distant target pass a tight `bbox=[x1, y1, x2, y2]` instead of a
    single point.

    Returns `status == "success"` with `lock.track_id` only when SAM 2.1 confirms a mask. When it
    cannot, or the mask is only a few pixels, it returns `status == "no_lock"` and nothing flies:
    re-read the returned image and retry with a better point/bbox, or fly closer with
    `goto`/`move` first. Then call `approach_target(track_id=<lock.track_id>)`.
    The lock reports `seed_source` (`prompt`, `forward`, `template`, `prompt_fallback`),
    `seed_match_score` and `seed_area_ratio`. `prompt_fallback` means SAM could not follow the
    target to the current frame and the appearance search was not confident; the result is
    `no_lock` with `seed_stale=true`, so nothing flies on a stale point. A large
    `seed_area_ratio` means the mask ballooned onto the background; verify the returned image
    before calling `approach_target`.

    Coordinates are normalized to the returned image by default; `0_1000` and `pixels` are
    explicit alternatives. There is no auto-detection because those ranges overlap.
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
    """Locate a target matching `description` via the active Visual Spotter and lock DAM4SAM (SAM 2.1).

    Pass the full natural-language target description in `description` (e.g. "person in red shirt").
    On miss during 360 search, returns `status == "not_found"` with a 2x2 compass panorama JPEG and
    per-heading Depth Anything V2 clearances so you can explore via `move`, `goto`, `turn`, or `look`.
    This needs an external Visual Spotter (Moondream/Gemini/Local). In Agent Vision mode it does not
    search: it returns `status == "needs_agent_point"` with the current image for you to spot.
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
    """Fly to `stop_distance_m` from a locked target, or lock-and-fly from a point in one call.

    The canonical find flow is `capture_snapshot()` -> `lock_target(point=[x, y], frame_id=...,
    coord_space="norm")` -> `approach_target(track_id=<lock.track_id>, stop_distance_m=3.0,
    max_distance_m=4.5)`. You may also pass the `point`/`bbox` here directly to lock and fly in one
    call, but pass `frame_id` too so the seed lands on the frame you actually inspected.

    The skill seeds DAM4SAM (SAM 2.1) + calibrated Depth Anything V2 fused with forward ToF,
    flies smoothly with ArduCopter GUIDED, keeps the gimbal world-stabilized, pauses and
    re-acquires via SAM 2.1 memory when the target leaves view, and stops cleanly in range.
    `stop_distance_m` is at least 1.0 m; person targets clamp to 1.8 m indoor / 2.5 m outdoor.
    `max_distance_m` lets it stop anywhere inside `[stop_distance_m, max_distance_m]`;
    `max_travel_m` (or a bounded `timeout_s`) returns `status == "checkpoint"` with the lock kept
    alive, `traveled_m`, remaining distance, and an annotated snapshot so you can continue or re-aim.

    Act on `status`: `success` = arrived; `checkpoint` = keep going; `no_lock`/`not_found` = re-spot
    from the returned image; `target_lost` = it stayed out of view and the drone is holding;
    `blocked`/`stalled` = inspect clearances and reroute; `not_airborne` = take off first.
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
    """Follow a moving target at `follow_distance_m` (minimum 1.0 m; people enforce 1.8 m indoor / 2.5 m outdoor), keeping it centered in view.

    Pass `track_id` from `lock_target` (preferred), or a spotted `point=[x, y]` / `bbox` with
    `frame_id` and `coord_space="norm"` to lock and follow in one call. HORUS keeps world-frame
    gimbal stabilization steady, fuses Depth Anything V2 + rangefinder obstacles, and re-acquires
    the track itself via SAM 2.1 memory instead of chasing an empty box.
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
    """Orbit a target at `orbit_radius_m` (minimum 1.0 m; people enforce 1.8 m indoor / 2.5 m outdoor) while keeping it centered in view.

    Pass `track_id` from `lock_target` (preferred), or a spotted `point=[x, y]` / `bbox` with
    `frame_id` and `coord_space="norm"` to lock and orbit in one call, keeping the gimbal stabilized
    in world frame without shaking.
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
    """Capture the current frame and Depth Anything V2 clearance (plus active DAM4SAM lock if any)."""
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
    coord_space: Literal["norm", "0_1000", "pixels"] = "norm",
    include_image: bool = True,
) -> list[Any]:
    """Measure calibrated Depth Anything V2 metric distance to any `point`, `bbox`, `points`, or 3D gap between `point` and `point_b`.

    Purely read-only: does not move the drone or disturb any active target lock.
    Pass `point=[x, y]` (from `capture_snapshot`) for a single target/surface distance, `bbox=[x1, y1, x2, y2]`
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
) -> list[Any]:
    """Capture the clean camera view with a [0.0..1.0] coordinate contract, lock status, and airborne flag.

    The returned JPEG is the coordinate frame: it is clean, with no grid, numbers, border or
    padding, so `[0, 1]` maps to the exact image the agent sees (and `image_size` is that image's
    size). Read `[x, y]` at the target's body center, then call
    `lock_target(point=[x, y], frame_id=<this frame_id>, coord_space="norm")` and
    `approach_target(track_id=<lock.track_id>)`. This frame is pinned, so the `frame_id` stays
    valid while a model reads the image. Models that emit 0..1000 or pixel coordinates must
    pass `coord_space="0_1000"` or `coord_space="pixels"` explicitly; values are not guessed.

    Also reports `airborne` and `next`: if the vehicle is disarmed on the ground, take off and
    wait for the task before locking or approaching.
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
    workflow = (
        "FIND FLOW: read [x, y] at the target's body center, call "
        f"lock_target(point=[x, y], frame_id={snap.frame_id}, coord_space='norm'), then "
        "approach_target(track_id=<lock.track_id>, stop_distance_m=3.0, max_distance_m=4.5). "
        "A find is only complete after approach_target returns status='success'."
    )
    next_hint = (
        "Vehicle is DISARMED ON THE GROUND. For any find/search/inspect/approach task call "
        "take_off(altitude_m=3.0) and wait_for_task(task_id) until status=='succeeded' FIRST. "
        + workflow
        if not airborne
        else workflow
    )

    meta: dict[str, Any] = {
        "status": "success",
        "airborne": airborne,
        "frame_id": snap.frame_id,
        "image_size": [int(w), int(h)],
        "environment_mode": snap.environment_mode,
        "clearance_m": None if snap.clearance_m is None else round(snap.clearance_m, 2),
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
        capture_snapshot,
    ):
        ctx.tool(fn, structured_output=False)
