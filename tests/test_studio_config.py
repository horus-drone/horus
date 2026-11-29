from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from horus.config import load_config
from horus.studio.settings import StudioSettings
from horus.studio.supervisor import builtin_sim_config


@pytest.mark.parametrize(("switch", "mode"), [(True, "full"), (False, "none")])
def test_builtin_session_config_loads_with_the_strict_loader(tmp_path: Path, switch: bool, mode: str) -> None:
    # The Drone board rejects unknown keys, so a renamed setting stops every Built-in 3D session.
    data = builtin_sim_config(
        StudioSettings(
            perception_point_compensation=switch,
            perception_ring_buffer_s=7.5,
            executor_control_hz=20.0,
            telemetry_max_age_s=2.5,
            precision_landing_stall_s=18.0,
        ),
        scene="indoor_sar",
        mavlink_port=5760,
        gimbal_port=14600,
        camera_port=5600,
        mcp_port=8000,
        map_dir=tmp_path / "map",
        yolo_path="none",
        reid_path="color_histogram",
    )
    path = tmp_path / "horus_studio.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    config = load_config(path)

    assert config.perception.point_compensation == mode
    assert config.perception.max_fps == 30.0
    assert config.perception.detector_max_fps == 5.0
    assert config.perception.ring_buffer_s == 7.5
    assert config.executor.control_hz == 20.0
    assert config.executor.telemetry_max_age_s == 2.5
    assert config.executor.precision_landing_stall_s == 18.0
    assert config.flight.connection == "tcp:127.0.0.1:5760"
