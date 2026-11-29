"""The camera lease (diagram block Drone board): who may point the gimbal, one owner at a time.

The design document's "One writer per actuator" rule for the camera: `look` belongs to the lease's
owner, a handover names the next owner and the leg it serves, and a role outside the lease is refused
with the holder's name. The Drone board decides this, never a prompt.

Lock order: a `look` holds the lease mutex across its ownership check and the executor's own gimbal
write, so a handover can never slip between them (a look would otherwise pass the check, wait, and
write after the camera was transferred). The executor's command lock is taken *inside* that; nothing
on the executor side ever takes the lease mutex, so the order cannot invert. A handover takes only
the lease mutex and publishes its event after releasing it.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from horus.mcp_server.roles import MAIN_ROLE, RolePolicy, caller_role

# The owner that parks the camera: the lease exists but no role may point it.
NO_OWNER = "none"


class CameraLease:
    """The one holder of the gimbal camera, as the Drone board knows it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # None means "never handed over": the owner is the policy's default for this board.
        self._owner: str | None = None
        self._leg = ""
        self._since: str | None = None

    @contextmanager
    def held(self) -> Iterator[None]:
        """Hold the lease mutex: an owner check and its gimbal write are one step."""
        with self._lock:
            yield

    def owner(self, policy: RolePolicy) -> str:
        return policy.default_camera_owner if self._owner is None else self._owner

    def require(self, mcp: Any, policy: RolePolicy) -> str:
        """The actor a `look` is for, or a refusal; call with the mutex held (``held``)."""
        actor = caller_role(mcp) or MAIN_ROLE
        owner = self.owner(policy)
        leg = f" ({self._leg})" if self._leg else ""
        if owner == NO_OWNER:
            raise RuntimeError(
                "the camera is parked (owner none); the commander hands it over with "
                "set_camera_owner"
            )
        if actor != owner:
            raise RuntimeError(
                f"look refused for drone board role {actor}: the camera is held by {owner}{leg}; "
                "the commander hands it over with set_camera_owner"
            )
        if not policy.may_point(actor):
            raise RuntimeError(
                f"look refused for drone board role {actor}: it does not point the camera"
            )
        return actor

    def transfer(self, owner: str, leg: str, policy: RolePolicy) -> dict[str, Any]:
        """Hand the camera to ``owner`` for ``leg``; returns the previous holder and the new state."""
        clean_owner = (owner or "").strip()
        if not policy.may_hold_camera(clean_owner):
            allowed = ", ".join(sorted(policy.pointing_roles | {NO_OWNER}))
            raise ValueError(
                f"camera owner must be one of {allowed}; {clean_owner or owner!r} may not point it "
                f"(a pilot configured: {policy.flight_authority})"
            )
        with self._lock:
            previous_owner = self.owner(policy)
            previous_leg = self._leg
            self._owner = clean_owner
            self._leg = (leg or "").strip()
            self._since = datetime.now(timezone.utc).isoformat()
            return {
                "owner": self._owner,
                "leg": self._leg,
                "since": self._since,
                "previous_owner": previous_owner,
                "previous_leg": previous_leg,
            }

    def status(self, policy: RolePolicy, preempted_by: str | None = None) -> dict[str, Any]:
        """The lease as `get_state` reports it; ``preempted_by`` is computed by the caller."""
        with self._lock:
            return {
                "owner": self.owner(policy),
                "leg": self._leg,
                "since": self._since,
                "preempted_by": preempted_by,
            }


def preempted_by(state: Any) -> str | None:
    """What outranks the lease in an executor state (``HorusExecutor.get_state``)."""
    if isinstance(state, dict):
        if state.get("operator_lock"):
            return "operator_lock"
        precision = state.get("precision_landing")
        if isinstance(precision, dict) and (precision.get("camera_lock") or precision.get("active")):
            return "precision_landing"
    return None
