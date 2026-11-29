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
        StudioSettings(perception_point_compensation=switch),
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
    assert config.flight.connection == "tcp:127.0.0.1:5760"
