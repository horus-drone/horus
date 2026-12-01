import json

import pytest

from horus.studio.preflight import run_preflight


def _ekf_item(**vehicle):
    state = {"vehicle": {"observation_age_s": 0.1, "pose": {"up_m": 0}, **vehicle}}
    return next(item for item in run_preflight(state) if item["id"] == "ekf")


def test_preflight_uses_positive_ekf_and_prearm_readiness():
    item = _ekf_item(
        ekf_position_ok=True, ekf_position_age_s=0.1, prearm_ok=True, prearm_age_s=0.2,
        untrusted_statustext=[json.dumps("Arm: Need Position Estimate")], statustext_age_s=[2.0],
    )
    assert item["status"] == "pass"
    assert item["detail"] == "ArduPilot reports readiness"


@pytest.mark.parametrize(("ekf_ok", "prearm_ok"), [(False, True), (True, False)])
def test_preflight_waits_for_position_despite_a_local_pose(ekf_ok, prearm_ok):
    diagnostic = json.dumps('Arm: Need Position Estimate "EKF3"')
    item = _ekf_item(
        ekf_position_ok=ekf_ok, ekf_position_age_s=0.2, prearm_ok=prearm_ok, prearm_age_s=0.2,
        untrusted_statustext=[diagnostic, json.dumps("Unrelated telemetry")],
        statustext_age_s=[0.2, 0.1],
    )
    assert item["status"] == "warn"
    assert item["detail"] == f"Waiting for position estimate (ArduPilot: {diagnostic})"


def test_preflight_uses_recent_position_refusal_over_previous_readiness():
    item = _ekf_item(
        ekf_position_ok=True, ekf_position_age_s=0.1, prearm_ok=True, prearm_age_s=0.3,
        untrusted_statustext=[json.dumps("PreArm: Need Position Estimate")], statustext_age_s=[0.2],
    )
    assert item["status"] == "warn"
    assert "Waiting for position estimate" in item["detail"]


def test_preflight_compatibility_for_unreported_readiness():
    item = _ekf_item(ekf_position_ok=None, prearm_ok=None)
    assert item["status"] == "pass"
    assert item["detail"] == "ArduPilot readiness not reported"


def test_preflight_fails_without_a_local_pose():
    item = _ekf_item(pose=None, ekf_position_ok=None, prearm_ok=None)
    assert item["status"] == "fail"
    assert "Waiting for EKF3 convergence" in item["detail"]


def test_preflight_waits_for_fresh_readiness():
    item = _ekf_item(ekf_position_ok=True, ekf_position_age_s=6.0)
    assert item["status"] == "warn"
    assert item["detail"] == "Waiting for fresh ArduPilot readiness telemetry"
