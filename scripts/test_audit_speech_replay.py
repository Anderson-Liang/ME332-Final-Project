import json
import sqlite3

import pytest

from audit_speech_replay import check_carry, samples, audit


def carry_rows():
    return [(0., {'go2': (.8, .8, .24), 'red': (1.25, 1.09, .025)}),
            (1., {'go2': (.8, .8, .24), 'red': (1.23, .8, .25)}),
            (2., {'go2': (3.3, .8, .54), 'red': (3.73, .8, .55)}),
            (3., {'go2': (6.09, .8, .24), 'red': (6.52, .8, .25)}),
            (4., {'go2': (6.09, .8, .24), 'red': (6.48, 1.05, .025)}),
            (5., {'go2': (.8, .8, .24), 'red': (6.48, 1.05, .025)})]


def test_measured_delivery_and_return():
    result = check_carry(carry_rows(), 'red', 1., 3., 5.)
    assert all(result['checks'].values())
    assert result['min_clearance_m'] == pytest.approx(.225)


@pytest.mark.parametrize('index, model, pose, failure', [
    (2, 'red', (3.73, .8, .325), 'carried_above_steps'),
    (2, 'red', (1.25, 1.09, .025), 'carried_above_steps'),
    (5, 'red', (6.48, 1.05, .15), 'deposited_on_far_floor'),
    (4, 'red', (6.60, 1.05, .025), 'deposited_on_far_floor'),
    (5, 'go2', (6.09, .8, .24), 'returned'),
])
def test_missing_physical_progress_fails(index, model, pose, failure):
    rows = carry_rows()
    rows[index][1][model] = pose
    assert not check_carry(rows, 'red', 1., 3., 5.)['checks'][failure]


def test_missing_success_receipt_fails_before_reading_replay(tmp_path):
    (tmp_path / 'controller-readbacks.json').write_text('[]')
    (tmp_path / 'result.json').write_text(json.dumps({
        'request_id': 'first', 'request': {'color': 'red'}, 'outcome': 'failed',
    }))
    report = audit(tmp_path, tmp_path / 'nonexistent.tlog')
    assert not report['passed']
    assert 'idle receipt' in report['errors'][-1]


def test_incremental_replay_rejects_missing_samples(tmp_path):
    messages = pytest.importorskip('gz.msgs10.serialized_map_pb2')
    from audit_lidar_maze import NAME, POSE

    path = tmp_path / 'state.tlog'
    with sqlite3.connect(path) as db:
        db.executescript("""
            create table topics(id integer, name text);
            insert into topics values(1, '/world/test/changed_state');
            create table messages(id integer primary key, topic_id integer, time_recv integer, message blob);
        """)
        first = messages.SerializedStateMap()
        for i, name in enumerate(['me332_go2', 'me332_red_cube', 'me332_green_cube', 'me332_blue_cube']):
            first.entities[i].components[NAME].component = name.encode()
            first.entities[i].components[POSE].component = b'1 2 0 0 0 0'
        update = messages.SerializedStateMap()
        update.entities[0].components[POSE].component = b'1.5 2 0 0 0 0'
        for ns, data in [(0, first), (50000000, update), (700000000, update)]:
            db.execute('insert into messages values(null, 1, ?, ?)', (ns, data.SerializeToString()))
    stream = samples(path)
    assert next(stream)[1]['go2'][0] == 1.
    _, poses = next(stream)
    assert poses['go2'][0] == 1.5 and poses['green'][0] == 1.
    with pytest.raises(ValueError, match='gap'):
        next(stream)
