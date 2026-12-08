"""Camera frame, candidate, pointing and detection-mode MCP tools."""

from __future__ import annotations

import base64
import json
import logging
import threading
from typing import Any, Mapping

from horus.mcp_server.context import ToolContext, candidate_result, observation_age, plain, to_json
from horus.mcp_server.roles import agent_path, caller_role, crew_role

_LOG = logging.getLogger(__name__)
_SOM_CACHE_LOCK = threading.Lock()
_SOM_CACHE: dict[int, tuple[tuple[Any, ...], Any]] = {}


# Cap on base64 picture bytes attached to one ai_frame_viewed event; beyond it the
# commander falls back to fetching the frame by id.
_MAX_VIEWED_IMAGES_B64 = 4_000_000


def _publish_ai_frame_viewed(
    ctx: ToolContext, tool: str, frame_id: int, width: int, height: int,
    images: list[tuple[str, bytes]] | None = None,
) -> None:
    """Notify connected control apps that an AI caller inspected a frame (without waking commander).

    ``images`` carries the exact picture bytes the caller received, so the control app feed
    shows the same picture (panorama, crop or annotated frame) instead of a re-fetch.
    """
    if ctx.event_bus is None:
        return
    role = caller_role(ctx.mcp) if hasattr(ctx.mcp, "get_context") else None
    extra: dict[str, Any] = {}
    member = crew_role(role)
    if member is not None:
        extra["role"] = member
        path = agent_path(role)
        if path is not None:
            extra["agent"] = path
    if images:
        encoded: list[dict[str, str]] = []
        total = 0
        for mime_type, data in images:
            if not data:
                continue
            b64 = base64.b64encode(bytes(data)).decode("ascii")
            total += len(b64)
            if total > _MAX_VIEWED_IMAGES_B64:
                encoded = []
                break
            encoded.append({"mime_type": mime_type or "image/jpeg", "data": b64})
        if encoded:
            extra["images"] = encoded
    ctx.event_bus.publish(
        "ai_frame_viewed",
        f"{tool} frame {frame_id}",
        tool=tool,
        frame_id=frame_id,
        width=width,
        height=height,
        **extra,
    )


def _frame_tool_content(
    ctx: ToolContext, frame: Any, *, publish: bool = True, tool_name: str = "get_frame"
) -> list[Any]:
    from mcp.server.fastmcp.utilities.types import Image
    from mcp.types import TextContent

    from horus.perception import Frame
    from horus.perception.render import render_set_of_marks

    mgr = getattr(ctx, "control_mode_manager", None)
    if mgr is not None and mgr.control_system == "autonomy":
        rendered = mgr.render_latest_frame(hud=not publish)
        if rendered is not None:
            jpeg, meta = rendered
            if publish:
                _publish_ai_frame_viewed(
                    ctx, tool_name, int(meta.get("frame_id", 0)), int(meta.get("width", 0)), int(meta.get("height", 0)),
                    images=[("image/jpeg", jpeg)],
                )
            return [
                Image(data=jpeg, format="jpeg"),
                TextContent(type="text", text=to_json(meta)),
            ]

    if not isinstance(frame, Frame):
        raise RuntimeError("perception returned a frame in an unsupported format")
    render_limit = min(640, int(ctx.config.perception.render_width_px))
    cache_key = (
        frame.frame_id,
        render_limit,
        tuple((c.id, round(c.confidence, 3), c.class_name) for c in frame.candidates),
        frame.oracle_marks,
        not publish,
    )
    ctx_key = id(ctx)
    payload = None
    with _SOM_CACHE_LOCK:
        cached = _SOM_CACHE.get(ctx_key)
        if cached is not None and cached[0] == cache_key:
            payload = cached[1]
    if payload is None:
        # Blocked GTA entities are drawn for human displays (passive reads), never for the AI.
        payload = render_set_of_marks(frame, max_dimension=render_limit, show_hidden=not publish)
        with _SOM_CACHE_LOCK:
            _SOM_CACHE[ctx_key] = (cache_key, payload)
            if len(_SOM_CACHE) > 8:
                _SOM_CACHE.pop(next(iter(_SOM_CACHE)))
    if publish and ctx.image_publisher is not None:
        try:
            ctx.image_publisher.publish(payload)
        except Exception:
            _LOG.warning("Optional set-of-mark image publishing failed", exc_info=True)
    if publish:
        _publish_ai_frame_viewed(
            ctx, tool_name, payload.frame_id, payload.width, payload.height,
            images=[("image/jpeg", payload.image_jpeg)],
        )
    timestamp, age = observation_age(frame)
    result = {
        "frame_id": payload.frame_id,
        "timestamp": timestamp or str(payload.timestamp),
        "pose": plain(payload.pose),
        "observation_age_s": age,
        "width": payload.width,
        "height": payload.height,
        "candidate_table": [candidate_result(candidate) for candidate in payload.candidates],
    }
    return [
        Image(data=payload.image_jpeg, format="jpeg"),
        TextContent(type="text", text=to_json(result)),
    ]


def _require_frame(ctx: ToolContext, frame_id: int | None = None) -> Any:
    frame = ctx.require_perception().get_frame(frame_id)
    if frame is None:
        raise RuntimeError("perception unavailable: waiting for the first camera frame")
    return frame


def get_frame(ctx: ToolContext, frame_id: int | None = None, passive: bool = False) -> list[Any]:
    """Get a numbered-mark picture (at most 640 px wide) and the current tracker table.

    ``frame_id`` picks a retained picture; an expired id is an error, never an older
    picture. Tracker IDs are the only identities. Start tracking something new with
    set_vocabulary or point(frame_id, description|box). ``passive=True`` is for
    read-only displays only (not logged, no AI-view event); agents leave it false.
    """
    return _frame_tool_content(
        ctx, _require_frame(ctx, frame_id), publish=not passive, tool_name="get_frame"
    )


def get_raw_frame(ctx: ToolContext, frame_id: int | None = None, passive: bool = False) -> list[Any]:
    """Return the camera frame as a JPEG at source resolution with nothing drawn on it.

    No boxes, tracker IDs, labels or downscaling: use it to inspect what the marks or
    get_frame's 640 px reduction hide. ``frame_id`` selects a retained frame as for
    get_frame. Its pixels are source-image pixels, the geometry point(frame_id, box)
    takes. It names no targets: tracker IDs come only from get_frame/list_candidates.
    ``passive=True`` is for read-only displays and emits no AI-view event.
    """
    from mcp.server.fastmcp.utilities.types import Image
    from mcp.types import TextContent

    from horus.perception import Frame
    from horus.perception.render import render_raw_jpeg

    frame = _require_frame(ctx, frame_id)
    if not isinstance(frame, Frame):
        raise RuntimeError("perception returned a frame in an unsupported format")
    image_jpeg = render_raw_jpeg(frame)
    height, width = (int(size) for size in frame.image.shape[:2])
    if not passive:
        _publish_ai_frame_viewed(
            ctx, "get_raw_frame", frame.frame_id, width, height,
            images=[("image/jpeg", image_jpeg)],
        )
    timestamp, age = observation_age(frame)
    result = {
        "frame_id": frame.frame_id,
        "timestamp": timestamp or str(frame.timestamp),
        "pose": plain(frame.pose),
        "observation_age_s": age,
        "width": width,
        "height": height,
    }
    return [
        Image(data=image_jpeg, format="jpeg"),
        TextContent(type="text", text=to_json(result)),
    ]


def list_candidates(ctx: ToolContext, passive: bool = False) -> list[Any]:
    """Get a numbered-mark picture and the latest tracker table.

    Use current tracker IDs as the only identities. Start tracking something new with
    set_vocabulary or point(frame_id, description|box). ``passive=True`` is for
    read-only displays only (not logged, does not replace your last marked picture);
    agents leave it false.
    """
    return _frame_tool_content(
        ctx, _require_frame(ctx), publish=not passive, tool_name="list_candidates"
    )


def get_depth_frame(ctx: ToolContext, passive: bool = False) -> list[Any]:
    """Return the latest Depth Anything V2 map as a colorized JPEG for the depth view.

    This is a display read: it never counts as AI contact and never changes the tracker.
    Only Autonomous Vision Mode produces a depth map, so classic mode raises a tool error.
    """
    from mcp.server.fastmcp.utilities.types import Image
    from mcp.types import TextContent

    mgr = getattr(ctx, "control_mode_manager", None)
    rendered = mgr.render_latest_depth() if mgr is not None else None
    if rendered is None:
        raise RuntimeError("depth view unavailable: Autonomous Vision Mode is not running")
    jpeg, meta = rendered
    return [
        Image(data=jpeg, format="jpeg"),
        TextContent(type="text", text=to_json(meta)),
    ]


def point(
    ctx: ToolContext,
    frame_id: int,
    description: str | None = None,
    box: list[float] | None = None,
) -> str:
    """Find the current tracker ID for a description or a box from an older picture.

    ``frame_id`` is the picture your description/box came from; ``box`` is
    [x1, y1, x2, y2] in that picture's pixels (a place, never an identity). If nothing
    currently tracked matches, a new tracker ID is started. Expired pictures are an
    error. Tracker IDs are the only identities.
    """
    system = ctx.require_perception()
    mode = ctx.config.perception.point_compensation
    result = system.point(frame_id, description=description, box=box, mode=mode)
    timestamp, age = observation_age(result)
    payload = plain(result)
    if not isinstance(payload, dict):
        payload = {"result": payload}
    candidate = payload.get("candidate")
    if age is None and isinstance(candidate, Mapping):
        timestamp, age = observation_age(candidate)
    payload["observed_at"] = timestamp
    payload["observation_age_s"] = age
    payload["compensation"] = mode
    grounded = payload.get("grounded_box")
    if isinstance(grounded, dict) and "label" in grounded:
        grounded["untrusted_grounder_label"] = json.dumps(str(grounded.pop("label")), ensure_ascii=False)
    if isinstance(candidate, Mapping):
        payload["candidate"] = candidate_result(candidate)
    return to_json(payload)


def set_vocabulary(ctx: ToolContext, terms: list[str]) -> str:
    """Look for up to sixteen named kinds of thing in every new picture.

    Classic mode: matches join the tracker table as candidates. Autonomous mode: the
    spotter looks once in the current picture and starts tracking the match (an empty
    list clears the lock instead).
    """
    cmm = getattr(ctx, "control_mode_manager", None)
    if cmm is not None and cmm.control_system == "autonomy":
        cleaned = [str(t).strip() for t in (terms or []) if str(t).strip()]
        if not cleaned:
            res = dict(cmm.stop_and_hover(clear_lock=True))
            return to_json({
                **res,
                "mode": "autonomy",
                "cleared": True,
                "terms": [],
            })
        if cmm.skills is None:
            raise RuntimeError("Autonomous Vision skills unavailable while starting Autonomous Vision Mode.")
        target_desc = cleaned[0] if len(cleaned) == 1 else ", ".join(cleaned)
        res = dict(cmm.skills.locate_and_lock(description=target_desc, scan_360=False))
        res.pop("snapshot_jpeg", None)
        res["mode"] = "autonomy"
        res["terms"] = cleaned
        return to_json(res)
    return to_json(ctx.require_perception().set_vocabulary(terms))


def set_mode(ctx: ToolContext, name: str) -> str:
    """Run (``active``) or pause (``paused``) camera detection; not an autopilot flight mode."""
    return to_json(ctx.require_perception().set_mode(name))


def register(mcp: Any, ctx: ToolContext) -> None:
    ctx.tool(get_frame, structured_output=False)
    ctx.tool(get_raw_frame, structured_output=False)
    ctx.tool(list_candidates, structured_output=False)
    ctx.tool(get_depth_frame, structured_output=False)
    for function in (point, set_vocabulary, set_mode):
        ctx.tool(function)
