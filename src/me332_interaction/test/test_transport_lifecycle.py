import json
from types import SimpleNamespace
from unittest.mock import Mock

from me332_interaction.transport import TransportMission, request_identifier


def make_transport(state='idle', last_terminal_request_id=None):
    mission = TransportMission.__new__(TransportMission)
    mission.state = state
    mission.results = {last_terminal_request_id: {}} if last_terminal_request_id else {}
    mission.result_events = {}
    mission.save_result = Mock()
    mission.active_controllers = set()
    mission.pending_controllers = None
    mission.placement_detail = ''
    mission.request_id = 'previous'
    mission.color = 'red'
    mission.cargo_name = 'me332_red_cube'
    mission.pending = object()
    mission.cargo_reading = (1.0, 'me332_red_cube', 0.1)
    mission.checked = 4
    mission.clearance = 0.08
    mission.deadline = 123.0
    mission.next_ready_check = 123.0
    mission.get_logger = lambda: SimpleNamespace(warning=Mock())
    events = []

    def change(next_state, detail='', **_kwargs):
        mission.state = next_state
        events.append((next_state, detail))

    mission.change = change
    return mission, events


def test_request_identifier_assigns_legacy_id_and_rejects_ambiguous_values():
    assigned = request_identifier({'kind': 'transport', 'color': 'red'})
    assert assigned
    assert request_identifier({'request_id': '  run-7  '}) == 'run-7'
    for value in ('', '   ', 7, None):
        if value is None:
            continue
        try:
            request_identifier({'request_id': value})
        except ValueError:
            pass
        else:
            raise AssertionError(f'accepted invalid request id {value!r}')


def test_only_recovered_transport_accepts_a_new_request():
    mission, events = make_transport('succeeded', 'old')
    mission.request(SimpleNamespace(data=json.dumps({
        'kind': 'transport', 'color': 'blue', 'request_id': 'new',
    })))
    assert mission.state == 'succeeded'
    assert not events
    mission.reset_for_next_request()
    mission.request(SimpleNamespace(data=json.dumps({
        'kind': 'transport', 'color': 'blue', 'request_id': 'new',
    })))
    assert mission.state == 'waiting'
    assert mission.request_id == 'new'
    assert mission.color == 'blue'
    assert mission.cargo_name == 'me332_blue_cube'
    assert mission.pending is None
    assert mission.cargo_reading is None
    assert mission.checked == 0
    assert mission.clearance == float('inf')
    assert [state for state, _ in events] == ['idle', 'waiting']


def test_completed_transport_ignores_a_duplicate_request_id():
    mission, events = make_transport('idle', 'same')
    mission.results['more recent'] = {}
    mission.request(SimpleNamespace(data=json.dumps({
        'kind': 'transport', 'color': 'red', 'request_id': 'same',
    })))
    assert mission.state == 'idle'
    assert events == []
