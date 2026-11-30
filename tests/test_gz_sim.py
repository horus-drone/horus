from __future__ import annotations

import json
import threading
import time
from contextlib import ExitStack
from textwrap import dedent

import pytest

from scripts.gz_sim import (
    _SimClock,
    contact_entries,
    header_stamp_s,
    latest_messages,
    pose_entries,
    sim_time_s,
    topic_messages,
)
from sim.scripts import bench_recorder


class _Process:
    def __init__(self, returncode: int | None):
        self.returncode = returncode

    def poll(self) -> int | None:
        return self.returncode


def _sim_clock(topic: str = "/world/horus_urban/stats", process: object = None) -> _SimClock:
    """A clock with no subscriber thread: tests feed samples and the process state directly."""
    clock = _SimClock.__new__(_SimClock)
    clock._lock = threading.Lock()
    clock._sample = None
    clock.topic = topic
    clock._process = process
    return clock


def test_sim_clock_extrapolates_at_the_measured_rate_not_the_reported_factor():
    clock = _sim_clock()
    clock._parse("sim_time {\n  sec: 12\n  nsec: 500000000\n}\nreal_time_factor: 0.65\n", wall_seconds=100.0)
    assert clock._sample == (12.5, 100.0, 0.0)  # one message: no rate yet
    # 0.5 s of simulation over 2 s of wall time is a measured 0.25, whatever the field reports.
    clock._parse("sim_time {\n  sec: 13\n}\nreal_time_factor: 0.9\n", wall_seconds=102.0)
    assert clock._sample == (13.0, 102.0, 0.25)
    # A statistics message without a sim_time block must not overwrite the last sample.
    clock._parse("real_time_factor: 0.9\n", wall_seconds=103.0)
    assert clock._sample[0] == 13.0


def test_sim_clock_startup_failure_names_the_statistics_topic():
    clock = _sim_clock(process=_Process(1))

    with pytest.raises(RuntimeError, match="/world/horus_urban/stats"):
        clock.wait_ready(timeout_s=120.0)


def test_sim_clock_startup_wait_can_be_cancelled():
    stop = threading.Event()
    stop.set()

    _sim_clock(process=object()).wait_ready(timeout_s=120.0, stop_event=stop)


def test_sim_clock_startup_wait_can_keep_waiting_for_a_flight_client():
    clock = _sim_clock("/world/horus_forest/stats", _Process(None))
    consulted: list[float] = []

    def keep_waiting(elapsed_s: float) -> bool:
        consulted.append(elapsed_s)
        clock._sample = (0.0, time.monotonic(), 1.0)  # statistics finally arrive
        return True

    clock.wait_ready(timeout_s=0.0, keep_waiting=keep_waiting)

    assert consulted  # the timeout consulted the caller instead of raising

    with pytest.raises(RuntimeError, match="/world/horus_urban/stats"):
        _sim_clock(process=_Process(None)).wait_ready(timeout_s=0.0, keep_waiting=lambda elapsed_s: False)


def test_topic_stream_keeps_nested_headers_in_one_message():
    message = (
        'header {\n  stamp {\n    sec: 1\n  }\n}\n'
        'pose {\n  header {\n    stamp {\n      sec: 1\n    }\n  }\n'
        '  name: "civ_a"\n  id: 1\n  position {\n    x: 1.0\n  }\n}\n'
        'pose {\n  header {\n    stamp {\n      sec: 1\n    }\n  }\n'
        '  name: "civ_b"\n  id: 2\n  position {\n    x: 2.0\n  }\n}\n'
    )
    stream = message.splitlines(keepends=True) + ["\n", "---\n", message]

    messages = list(topic_messages(stream))

    assert [truncated for _text, truncated in messages] == [False, False]
    first, second = (text for text, _truncated in messages)
    assert first == message
    assert second == message
    assert first.count("header {") == 3
    assert second.count("pose {") == 2

    # A consecutive message that starts with its own top-level header must split too,
    # even though every entity inside the message also carries a nested header.
    header_split = list(topic_messages(message.splitlines(keepends=True) * 2))
    assert [text for text, _truncated in header_split] == [message, message]


def test_topic_stream_flags_oversized_messages_without_dropping_lines():
    stream = ['header {\n', '  field: "x"\n', '}\n', 'next {\n', '  field: "y"\n', '}\n']

    messages = list(topic_messages(stream, max_message_bytes=25))

    assert [truncated for _text, truncated in messages] == [True, False]
    assert all(text for text, _truncated in messages)
    assert "".join(text for text, _truncated in messages) == "".join(stream)
    assert messages[0][0].startswith("header {")


class _Chunks:
    """A pipe that hands out one prepared chunk per read, like an echo the reader lags."""

    def __init__(self, *chunks: bytes) -> None:
        self._chunks = list(chunks)

    def read1(self, _size: int) -> bytes:
        return self._chunks.pop(0) if self._chunks else b""


def _pose_v(sec: int, name: str) -> str:
    return (f'header {{\n  stamp {{\n    sec: {sec}\n  }}\n}}\n'
            f'pose {{\n  header {{\n    stamp {{\n      sec: {sec}\n    }}\n  }}\n'
            f'  name: "{name}"\n  position {{\n    x: {sec}.0\n  }}\n}}\n')


def test_latest_messages_skips_a_backlog_but_keeps_the_newest_whole_message():
    first, second, third, fourth = (_pose_v(sec, "background") for sec in (1, 2, 3, 4))
    backlog = (first + second + third).encode()
    # One read delivers three whole messages plus the start of a fourth; the reader must
    # yield only the newest whole one (sec 3), never split on the indented entity headers,
    # and finish the fourth from the next read once its successor begins.
    split = len(backlog) + 20
    stream = _Chunks((backlog + fourth.encode())[:split], (fourth.encode() + first.encode())[20:])

    messages = list(latest_messages(stream))

    assert messages == [third, fourth]
    assert [header_stamp_s(text) for text in messages] == [3.0, 4.0]
    assert pose_entries(messages[1], names=frozenset({"background"}))["background"][0] == 4.0

    with pytest.raises(RuntimeError, match="exceeded 25 bytes"):
        list(latest_messages(_Chunks(first.encode()), max_message_bytes=25))


# Representative Harmonic protobuf text, with default-zero fields omitted as in gz topic -e.
POSE_SAMPLE = dedent("""\
    header {
      stamp {
        sec: 7
        nsec: 200000000
      }
    }
    pose {
      name: "horus_iris"
      id: 42
      position {
        x: 10
        y: 20
        z: 1e-3
      }
      orientation {
        z: 0.7071067811865475
        w: 0.7071067811865476
      }
    }
    pose {
      name: "iris_with_gimbal"
      id: 43
      position {
      }
      orientation {
        w: 1
      }
    }
    pose {
      name: "gimbal"
      id: 44
      position {
        x: 2
      }
      orientation {
        w: 1
      }
    }
    pose {
      header {
        stamp {
          sec: 99
        }
      }
      name: "pitch_link"
      id: 45
      position {
        z: -0.15
      }
      orientation {
        w: 1
      }
    }
    pose {
      name: "ambient"
      id: 12
      position {
      }
      orientation {
        w: 1
      }
    }
    """)
PROP_SAMPLE = dedent("""\
    header {
      stamp {
        sec: 7
        nsec: 200000000
      }
    }
    pose {
      name: "bench_prop"
      id: 47
      position {
        x: -12
        y: 31
      }
      orientation {
        w: 1
      }
    }
    """)
STAT_SAMPLE = dedent("""\
    sim_time {
      sec: 7
      nsec: 200000000
    }
    real_time {
      sec: 9
      nsec: 250000000
    }
    iterations: 7200
    real_time_factor: 0.75
    step_size {
      nsec: 1000000
    }
    """)
CONTACT_SAMPLE = dedent("""\
    header {
      stamp {
        sec: 7
        nsec: 200000000
      }
    }
    contact {
      header {
        stamp {
          sec: 7
          nsec: 200000000
        }
      }
      collision1 {
        id: 43
        name: "horus_iris::iris_with_gimbal::iris_with_standoffs::base_link::front_left_leg_collision"
      }
      collision2 {
        id: 10
        name: "urban_ground::link::terrain_collision"
      }
      position {
        x: 2
        y: -3.1e-4
      }
      normal {
        z: 1
      }
      depth: 0.00011
    }
    """)
GROUND = "urban_ground::link::terrain_collision"


def test_pose_vector_header_and_named_entries():
    assert header_stamp_s(POSE_SAMPLE) == pytest.approx(7.2)
    assert header_stamp_s(POSE_SAMPLE[POSE_SAMPLE.index("pose {"):]) is None
    assert header_stamp_s("header {\n  stamp {\n  }\n}\n") == 0
    assert pose_entries(POSE_SAMPLE, names={"pitch_link", "unknown"}) == {
        "pitch_link": (0, 0, -0.15, 0, 0, 0, 1),
    }
    assert pose_entries(POSE_SAMPLE)["horus_iris"] == pytest.approx(
        (10, 20, 0.001, 0, 0, 0.70710678, 0.70710678),
    )


def test_world_statistics_and_contact_samples():
    assert sim_time_s(STAT_SAMPLE) == pytest.approx(7.2)
    assert header_stamp_s(STAT_SAMPLE) is None
    assert header_stamp_s(CONTACT_SAMPLE) == pytest.approx(7.2)
    assert list(contact_entries(CONTACT_SAMPLE)) == [(GROUND, (2, -0.00031, 0))]
    assert list(contact_entries(CONTACT_SAMPLE.replace(f'    name: "{GROUND}"\n', ""))) == [
        ("id:10", (2, -0.00031, 0)),
    ]
    stream = (CONTACT_SAMPLE * 2).splitlines(keepends=True)
    assert [text for text, _ in topic_messages(stream)] == [CONTACT_SAMPLE] * 2


def test_recorder_writes_filtered_world_poses_and_health_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(bench_recorder.time, "monotonic", lambda: 100.0)
    wall = "2026-10-31T22:01:00.012345+00:00"
    names = frozenset({"horus_iris", "pitch_link", "bench_prop"})
    with ExitStack() as stack:
        recorder = bench_recorder._Recorder(tmp_path, names, stack)
        recorder.alive(100)
        assert not (tmp_path / "recorder_alive.jsonl").read_text()
        recorder.clock(STAT_SAMPLE, wall)
        recorder.full_pose(PROP_SAMPLE, "")
        recorder.dynamic_pose(POSE_SAMPLE, "")
        recorder.dynamic_pose(POSE_SAMPLE.replace("200000000", "220000000"), "")
        recorder.full_pose(PROP_SAMPLE.replace("200000000", "310000000"), "")
        recorder.dynamic_pose(POSE_SAMPLE.replace("200000000", "310000000"), "")
        recorder.alive(100)
        recorder.alive(103)
    clock = json.loads((tmp_path / "clock.jsonl").read_text())
    assert clock == {"wall_utc": wall, "sim_s": pytest.approx(7.2)}
    samples = [json.loads(line) for line in (tmp_path / "groundtruth.jsonl").read_text().splitlines()]
    assert [row["sim_s"] for row in samples] == pytest.approx([7.2, 7.31])
    assert samples[0]["poses"].keys() == names
    assert samples[0]["poses"]["bench_prop"] == [-12, 31, 0, 0, 0, 0, 1]
    assert samples[0]["poses"]["pitch_link"] == pytest.approx(
        [10, 22, -0.149, 0, 0, 0.70710678, 0.70710678],
    )
    alive = (tmp_path / "recorder_alive.jsonl").read_text().splitlines()
    assert len(alive) == 1
    assert json.loads(alive[0]).keys() == {"wall_utc"}
    assert (tmp_path / "contacts.jsonl").read_text() == ""


def test_recorder_deduplicates_only_nearby_contacts_of_the_same_collision(tmp_path):
    wall = "2026-10-31T22:01:00.012345+00:00"
    wall_collision = "warehouse::structure::wall"
    with ExitStack() as stack:
        recorder = bench_recorder._Recorder(tmp_path, frozenset({"horus_iris"}), stack)
        recorder.contacts(CONTACT_SAMPLE, wall)
        recorder.contacts(CONTACT_SAMPLE.replace("x: 2", "x: 2.5"), wall)
        recorder.contacts(CONTACT_SAMPLE.replace("x: 2", "x: 4"), wall)
        recorder.contacts(CONTACT_SAMPLE.replace(GROUND, wall_collision), wall)
        recorder.contacts(CONTACT_SAMPLE.replace("sec: 7", "sec: 9"), wall)
    contacts = [json.loads(line) for line in (tmp_path / "contacts.jsonl").read_text().splitlines()]
    assert [row["other_collision"] for row in contacts] == [GROUND, GROUND, wall_collision, GROUND]
    assert [row["position"][0] for row in contacts] == [2, 4, 2, 2]
    assert [row["sim_s"] for row in contacts] == pytest.approx([7.2, 7.2, 7.2, 9.2])
    assert {row["wall_utc"] for row in contacts} == {wall}
