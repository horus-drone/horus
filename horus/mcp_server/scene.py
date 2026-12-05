"""Camera-relative scene MCP tools: image motion and region watches."""

from __future__ import annotations

from typing import Any

from horus.mcp_server.context import ToolContext, to_json


def get_candidate_motion(ctx: ToolContext, id: int) -> str:
    """How fast a tracked object has been moving IN THE PICTURE recently.

    Units are picture fractions per second (x right, y down), relative to the camera:
    never a ground speed. ``camera_motion.status`` says whether the drone's own motion
    may explain the movement ("moving" = rates include camera motion,
    "within_tolerance", or "unknown"). If ``available`` is false, ``reason`` says why;
    a missing estimate is not zero motion. Labels are quoted detector text.
    """
    return to_json(ctx.perception_system().candidate_motion(id))


def watch_region(
    ctx: ToolContext,
    name: str,
    box: list[float],
    class_name: str | None = None,
    dwell_s: float | None = None,
    absence_s: float = 1.0,
    ttl_s: float | None = None,
) -> str:
    """Watch one rectangle of the picture and report when tracked things enter/leave it.

    ``box`` is [x1, y1, x2, y2] as fractions of the current picture. A target counts as
    inside when its center is inside. ``class_name`` limits the watch to matching labels
    (omit for all). Events arrive via wait_events: region_enter, region_exit (after
    ``absence_s`` unseen; reason left_region/disappeared), region_dwell (after
    ``dwell_s`` inside), region_watch_paused/resumed/expired (``ttl_s``). The watch is
    tied to the current camera position and direction: moving the camera pauses it
    without fake enter/leave events, and returning resumes cleanly (zoom changes are
    not detected). Reusing ``name`` replaces the old watch. It never moves the drone.
    """
    system = ctx.require_perception()
    return to_json(
        system.watch_region(
            name, box, class_name=class_name, dwell_s=dwell_s, absence_s=absence_s, ttl_s=ttl_s
        )
    )


def list_region_watches(ctx: ToolContext) -> str:
    """List region watches: status (active, stale, paused + reason), camera reference,
    occupants with timers, and stream freshness. Stale/paused occupancy is last confirmed
    state, not current truth."""
    return to_json(ctx.perception_system().list_region_watches())


def remove_region_watch(ctx: ToolContext, watch_id: str) -> str:
    """Remove a region watch by ID; unknown or expired IDs are an error.

    The watch generates no new events once this returns; events it published earlier stay
    in the wait_events history.
    """
    return to_json(ctx.perception_system().remove_region_watch(watch_id))


def register(mcp: Any, ctx: ToolContext) -> None:
    for function in (get_candidate_motion, watch_region, list_region_watches, remove_region_watch):
        ctx.tool(function)
