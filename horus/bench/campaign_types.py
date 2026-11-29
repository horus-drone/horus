"""Trial plan row shared by the campaign planner and runner."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class TrialRow:
    campaign: str
    cell: str
    version_id: str
    sut_tree: str | None
    commander: dict
    arm: dict
    world_backend: Literal["gazebo", "gta"]
    suite_path: str
    instance_path: str
    impairment: dict
    repeat: int
    trial_id: str


def trial_dir(out_dir: Path, row: TrialRow) -> Path:
    return out_dir / row.cell / row.trial_id
