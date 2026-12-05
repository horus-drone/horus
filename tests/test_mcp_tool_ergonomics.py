"""Agent-facing MCP ergonomics: one JSON envelope, flat goto arguments, one-call waits."""

from __future__ import annotations

import json

import pytest

from horus.config import HorusConfig
from horus.mcp_server.server import create_mcp

from tests.fakes import FakeFlight, call_tool


class _Executor:
    """Task executor recording submissions and reporting every task as already finished."""

    def __init__(self) -> None:
        self.submissions: list[tuple] = []
        self.tasks: dict[str, dict] = {}
        self.status_calls = 0
        self.look_calls: list[tuple] = []

    def note_supervisor_contact(self) -> None:
        pass

    def look(self, pitch_deg, yaw_deg=0.0, *, speed_deg_s=None, duration_s=None):
        self.look_calls.append((pitch_deg, yaw_deg, speed_deg_s, duration_s))
        return {
            "requested_pitch_deg": pitch_deg,
            "pitch_deg": pitch_deg,
            "requested_yaw_deg": yaw_deg,
            "yaw_deg": yaw_deg,
            "smooth": True,
            "clamp_reason": None,
        }

    def get_state(self) -> dict:
        return {
            "state": "idle",
            "active_task_id": None,
            "active_skill": None,
            "camera_pitch_deg": -15.0,
            "camera_yaw_deg": 30.0,
            "gimbal": {"pitch_deg": -15.0, "roll_deg": 0.0, "yaw_deg": 30.0},
            "vehicle": {
                "armed": False,
                "mode": "STABILIZE",
                "pose": {"north_m": 0.0, "east_m": 0.0, "up_m": 0.0},
                "heading_deg": 0.0,
                "battery_remaining_pct": 100,
                "statustext": ["calibration complete", "ready"],
                "processing": {"frames": 30},
            },
            "autonomy": {
                "control_system": "autonomy",
                "active": True,
                "hud_phase": "locked",
                "locked_target": {"track_id": 1},
                "local_vlm": {"api_key": "secret"},
            },
        }

    def submit_skill(self, skill, arguments, ttl_s=None):
        self.submissions.append((skill, arguments, ttl_s))
        task_id = f"t{len(self.submissions)}"
        self.tasks[task_id] = {
            "task_id": task_id,
            "skill": skill,
            "status": "succeeded",
            "result": {"success": True},
        }
        return dict(self.tasks[task_id])

    def get_task_status(self, task_id):
        self.status_calls += 1
        return dict(self.tasks[task_id])


def _board() -> tuple[_Executor, object]:
    executor = _Executor()
    return executor, create_mcp(HorusConfig(), executor, FakeFlight(), None)


def test_a_json_tool_returns_one_text_envelope_not_fastmcp_structured_wrapping():
    _executor, mcp = _board()

    content = call_tool(mcp, "take_off", {"altitude_m": 2.0}, convert_result=True)

    # Before the fix FastMCP returned (unstructured, {"result": "<json>"}) because the tool is
    # annotated -> str; an agent then had to unwrap and re-parse the payload.
    assert isinstance(content, list)
    [text] = [block for block in content if getattr(block, "type", None) == "text"]
    payload = json.loads(text.text)
    assert payload["task_id"] == "t1" and payload["status"] == "succeeded"


def test_goto_accepts_flat_north_east_up_arguments_as_well_as_pose():
    executor, mcp = _board()

    json.loads(
        call_tool(
            mcp,
            "goto",
            {"north_m": 3.0, "east_m": -2.0, "up_m": 2.5, "heading_deg": 90.0},
        )
    )

    skill, arguments, _ttl = executor.submissions[-1]
    assert skill == "goto"
    assert arguments["pose"] == {"north_m": 3.0, "east_m": -2.0, "up_m": 2.5}
    assert arguments["heading_deg"] == 90.0

    json.loads(call_tool(mcp, "goto", {"north_m": 1.0, "east_m": 2.0, "altitude_m": 3.0}))
    assert executor.submissions[-1][1]["pose"] == {"north_m": 1.0, "east_m": 2.0, "up_m": 3.0}


def test_goto_fills_omitted_coordinates_from_the_current_pose():
    executor, mcp = _board()  # FakeFlight hovers at north 0, east 0, up 2

    json.loads(call_tool(mcp, "goto", {"north_m": 3.0, "east_m": -2.0}))
    assert executor.submissions[-1][1]["pose"] == {
        "north_m": 3.0, "east_m": -2.0, "up_m": 2.0,
    }

    json.loads(call_tool(mcp, "goto", {"up_m": 5.0}))
    assert executor.submissions[-1][1]["pose"] == {
        "north_m": 0.0, "east_m": 0.0, "up_m": 5.0,
    }

    json.loads(call_tool(mcp, "goto", {"pose": {"north": 1.0, "east": 2.0}}))
    assert executor.submissions[-1][1]["pose"] == {
        "north_m": 1.0, "east_m": 2.0, "up_m": 2.0,
    }


def test_move_rejects_an_all_zero_offset_instead_of_reporting_success():
    executor, mcp = _board()

    with pytest.raises(Exception) as error:
        call_tool(mcp, "move", {"north_m": 2.0, "east_m": 0.0})

    assert "non-zero" in str(error.value)
    assert "goto" in str(error.value)
    assert executor.submissions == []


def test_wait_true_returns_the_final_task_in_the_same_call():
    executor, mcp = _board()

    result = json.loads(call_tool(mcp, "move", {"forward_m": 1.0, "wait": True}))

    assert result["task_id"] == "t1"
    assert result["status"] == "succeeded"
    assert result["timed_out"] is False
    assert result["waited_s"] >= 0.0
    assert executor.status_calls == 1


def test_get_state_brief_keeps_mission_fields_and_drops_engine_noise():
    _executor, mcp = _board()

    full = json.loads(call_tool(mcp, "get_state"))
    brief = json.loads(call_tool(mcp, "get_state", {"brief": True}))

    assert full["vehicle"]["untrusted_statustext"] == ['"calibration complete"', '"ready"']
    assert "untrusted_statustext" not in brief["vehicle"]
    assert "processing" not in brief["vehicle"]
    assert brief["vehicle"]["mode"] == "STABILIZE"
    assert {"velocity", "proximity", "ground_distance"} <= set(brief["vehicle"])
    assert brief["autonomy"]["hud_phase"] == "locked"
    assert brief["autonomy"]["locked_target"] == {"track_id": 1}
    assert "local_vlm" not in brief["autonomy"]


class _SlowExecutor(_Executor):
    def get_task_status(self, task_id):
        self.status_calls += 1
        return {"task_id": task_id, "skill": "take_off", "status": "running"}


def test_wait_true_reports_timed_out_and_keeps_the_task_id():
    executor = _SlowExecutor()
    mcp = create_mcp(HorusConfig(), executor, FakeFlight(), None)

    result = json.loads(
        call_tool(mcp, "take_off", {"altitude_m": 2.0, "wait": True, "wait_timeout_s": 1.0})
    )

    assert result["task_id"] == "t1"
    assert result["status"] == "running"
    assert result["timed_out"] is True
    assert result["waited_s"] >= 1.0
    assert "wait_for_task" in result["next"]
    assert executor.status_calls >= 2


def test_wait_false_keeps_the_async_contract():
    executor, mcp = _board()

    result = json.loads(call_tool(mcp, "move", {"forward_m": 1.0}))

    assert result["task_id"] == "t1"
    assert result["skill"] == "move"
    assert result["status"] == "succeeded"
    assert result["result"] == {"success": True}
    assert "wait_for_task" in result["next"]
    assert executor.status_calls == 0


def test_get_state_reports_the_camera_world_bearing_not_just_gimbal_yaw():
    _executor, mcp = _board()

    full = json.loads(call_tool(mcp, "get_state"))
    brief = json.loads(call_tool(mcp, "get_state", {"brief": True}))

    # Vehicle heading 0, gimbal yaw +30 relative to the nose: the camera looks at compass 30.
    assert full["vehicle_heading_deg"] == 0.0
    assert full["gimbal_yaw_deg"] == 30.0
    assert full["camera_world_bearing_deg"] == 30.0
    assert brief["camera_world_bearing_deg"] == 30.0


def test_look_accepts_a_compass_heading_and_reports_the_world_bearing():
    executor, mcp = _board()

    result = json.loads(call_tool(mcp, "look", {"pitch_deg": -20.0, "heading_deg": 90.0}))

    # heading_deg=90 is converted to gimbal yaw +90 because the vehicle faces north.
    assert executor.look_calls[-1][1] == 90.0
    assert result["requested_heading_deg"] == 90.0
    assert result["camera_world_bearing_deg"] == 90.0


def test_turn_accepts_delta_yaw_deg_as_the_relative_turn_alias():
    executor, mcp = _board()

    json.loads(call_tool(mcp, "turn", {"delta_yaw_deg": 60.0}))

    skill, arguments, _ttl = executor.submissions[-1]
    assert skill == "turn"
    assert arguments["by_deg"] == 60.0
