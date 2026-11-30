"""Interpret ArduPilot readiness and take-off diagnostics in telemetry snapshots."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


# Readiness streams are requested at 5 Hz in autopilot time, which can run slowly in a Test world.
READINESS_MAX_AGE_S = 5.0
DIAGNOSTIC_MAX_AGE_S = 15.0
_POSITION_MESSAGES = ("position estimate", "requires position", "waiting for home", "home not set")


def _is_position_diagnostic(text: str) -> bool:
    return any(message in text.casefold() for message in _POSITION_MESSAGES)


def latest_takeoff_diagnostic(
    vehicle: Mapping[str, Any], *, guiding: bool = False, positions_only: bool = False
) -> tuple[str, float | None] | None:
    """Find the latest relevant message and keep it quoted as untrusted autopilot text."""
    raw = vehicle.get("statustext")
    texts = raw if raw is not None else vehicle.get("untrusted_statustext", ())
    ages = vehicle.get("statustext_age_s", ())
    latest_ready_age = vehicle.get("prearm_age_s") if vehicle.get("prearm_ok") is True else None
    for index in range(len(texts) - 1, -1, -1):
        age = ages[index] if index < len(ages) else None
        if age is not None and age > DIAGNOSTIC_MAX_AGE_S:
            break
        text = str(texts[index])
        message = text.lstrip('"').casefold()
        if "mode change" in message or "change mode" in message:
            relevant = (guiding or positions_only) and (
                "guided" in message or "flight mode change failed" in message
            )
        else:
            if age is not None and latest_ready_age is not None and latest_ready_age < age and not guiding:
                continue
            relevant = _is_position_diagnostic(message) or (
                not guiding and message.startswith(("arm:", "prearm:"))
            )
        if relevant and (not positions_only or _is_position_diagnostic(message)):
            quoted = json.dumps(text, ensure_ascii=False) if raw is not None else text
            return quoted, age
    return None


def position_wait_reason(
    vehicle: Mapping[str, Any], diagnostic: tuple[str, float | None] | None
) -> str | None:
    """Explain a current position/pre-arm blocker, if any."""
    ekf_age = vehicle.get("ekf_position_age_s")
    prearm_age = vehicle.get("prearm_age_s")
    ekf_ok = vehicle.get("ekf_position_ok")
    prearm_ok = vehicle.get("prearm_ok")
    prearm_fresh = prearm_age is not None and prearm_age <= READINESS_MAX_AGE_S
    position_refusal = (
        diagnostic is not None
        and _is_position_diagnostic(diagnostic[0])
        and diagnostic[1] is not None
        and (prearm_ok is not True or not prearm_fresh or diagnostic[1] < prearm_age)
    )
    if position_refusal or (
        ekf_ok is False and ekf_age is not None and ekf_age <= READINESS_MAX_AGE_S
    ):
        return "waiting for position estimate"
    if prearm_ok is False and prearm_fresh:
        return "waiting for ArduPilot pre-arm checks"
    return None
