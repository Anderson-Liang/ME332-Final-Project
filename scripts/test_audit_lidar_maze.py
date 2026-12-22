import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("offset, outcome, expected", [
    (.24, "goal_center_stopped", False),
    (.03, "exploration_timeout", False),
    (.03, "goal_center_stopped", True),
])
def test_audit_requires_independent_stop_and_position(tmp_path, offset, outcome, expected):
    messages = pytest.importorskip("gz.msgs10.serialized_map_pb2")
    (tmp_path / "result.json").write_text(json.dumps({
        "sim": 3., "outcome": outcome, "visual_center": [0., 0.], "final_estimate": [0., 0., 0.],
    }))
    (tmp_path / "replay").mkdir()
    db = sqlite3.connect(tmp_path / "replay/state.tlog")
    db.executescript("""
        create table topics(id integer, name text);
        insert into topics values(1, '/world/test/changed_state');
        create table messages(id integer primary key, topic_id integer, time_recv integer, message blob);
    """)
    for i in range(41):
        state = messages.SerializedStateMap()
        goal = state.entities[1].components
        robot = state.entities[2].components
        if i == 0:
            goal[-998690179357215250].component = b'goal_marker'
            goal[-7527930132038368260].component = b'1 2 0 0 0 0'
            robot[-998690179357215250].component = b'me332_go2'
        x = 1 + offset if 10 <= i < 40 else 0.
        robot[-7527930132038368260].component = f'{x} 2 0.25 0 0 0'.encode()
        db.execute('insert into messages values(null,1,?,?)', (i * 100000000, state.SerializeToString()))
    db.commit()
    db.close()
    script = Path(__file__).with_name('audit_lidar_maze.py')
    result = subprocess.run([sys.executable, str(script), str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == (0 if expected else 1), result.stderr
    summary = json.loads(result.stdout)
    assert summary["error_m"] == pytest.approx(offset)
    assert summary["passed"] is expected


def test_audit_accepts_bounded_recorder_shutdown_gap(tmp_path):
    messages = pytest.importorskip("gz.msgs10.serialized_map_pb2")
    (tmp_path / "result.json").write_text(json.dumps({
        "sim": 3., "outcome": "goal_center_stopped", "visual_center": [0., 0.],
        "final_estimate": [0., 0., 0.],
    }))
    (tmp_path / "replay").mkdir()
    db = sqlite3.connect(tmp_path / "replay/state.tlog")
    db.executescript("""
        create table topics(id integer, name text);
        insert into topics values(1, '/world/test/changed_state');
        create table messages(id integer primary key, topic_id integer, time_recv integer, message blob);
    """)
    for i in range(25):
        state = messages.SerializedStateMap()
        goal = state.entities[1].components
        robot = state.entities[2].components
        if i == 0:
            goal[-998690179357215250].component = b'goal_marker'
            goal[-7527930132038368260].component = b'1 2 0 0 0 0'
            robot[-998690179357215250].component = b'me332_go2'
        robot[-7527930132038368260].component = b'1.04 2 0.25 0 0 0'
        db.execute('insert into messages values(null,1,?,?)', (i * 100000000, state.SerializeToString()))
    db.commit()
    db.close()
    script = Path(__file__).with_name('audit_lidar_maze.py')
    result = subprocess.run([sys.executable, str(script), str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["replay_gap_s"] == pytest.approx(.6)
    assert summary["settled"] if "settled" in summary else summary["passed"]
