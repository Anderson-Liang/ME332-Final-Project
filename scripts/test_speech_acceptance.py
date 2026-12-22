import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import pytest

from speech_acceptance import Evidence, prepare_request


class AcceptanceTests(unittest.TestCase):
    def test_audio_copy_and_parse_preserve_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / 'source.wav'
            audio.write_bytes(b'audio')
            result = Evidence(root / 'out', 'run-1')
            request = prepare_request(result, audio, lambda p: '语音文本',
                                      lambda s: {'kind': 'transport', 'color': 'red', 'transcript': s})
            self.assertEqual((result.directory / 'audio.wav').read_bytes(), b'audio')
            self.assertEqual(request['request_id'], 'run-1')
            self.assertEqual(result.data['transcript'], '语音文本')
            self.assertEqual(len(result.data['audio']['sha256']), 64)

    def test_parse_failure_cannot_send(self):
        with tempfile.TemporaryDirectory() as temp:
            audio = Path(temp) / 'x.wav'
            audio.write_bytes(b'a')
            record = Evidence(Path(temp) / 'out', 'id')
            publish = Mock()
            with self.assertRaises(ValueError):
                request = prepare_request(record, audio, lambda p: '无效', Mock(side_effect=ValueError('bad')))
                publish(request)
            publish.assert_not_called()
            self.assertEqual(record.data['transcript'], '无效')

    def test_correlates_and_retains_terminal_and_detail(self):
        with tempfile.TemporaryDirectory() as temp:
            record = Evidence(Path(temp), 'mine')
            record.observe({'request_id': 'other', 'state': 'succeeded'})
            record.observe({'request_id': 'mine', 'state': 'waiting', 'detail': ''})
            record.observe({'request_id': 'mine', 'state': 'waiting', 'detail': ''})
            self.assertIsNone(record.data['outcome'])
            record.observe({'request_id': 'mine', 'state': 'failed', 'detail': '夹爪超时'})
            record.observe({'request_id': 'mine', 'state': 'succeeded', 'detail': ''})
            self.assertEqual(record.data['outcome'], 'failed')
            self.assertEqual(record.data['detail'], '夹爪超时')
            self.assertEqual(len(record.data['events']), 2)
            self.assertEqual(json.loads((Path(temp) / 'result.json').read_text())['outcome'], 'failed')

    def test_timeout_is_not_success(self):
        with tempfile.TemporaryDirectory() as temp:
            record = Evidence(Path(temp), 'mine')
            record.finish('timeout', 'deadline')
            self.assertEqual(record.data['outcome'], 'timeout')
            self.assertEqual(record.data['detail'], 'deadline')

if __name__ == '__main__':
    unittest.main()


def test_recovery_needs_correlated_idle_and_preserves_deposit(tmp_path):
    record = Evidence(tmp_path, 'first')
    record.observe({'request_id': 'first', 'state': 'recovering'})
    record.observe({'request_id': None, 'state': 'idle', 'previous_request_id': 'old'})
    assert record.data['recovery'] == 'recovering'
    record.observe({'request_id': 'first', 'state': 'succeeded', 'detail': 'placed and returned'})
    record.observe({'request_id': None, 'state': 'idle', 'previous_request_id': 'first'})
    assert record.data['recovery'] == 'idle'
    assert record.data['outcome'] == 'succeeded'
    assert record.data['detail'] == 'placed and returned'


@pytest.mark.parametrize('first_terminal', ['succeeded', 'failed'])
def test_continuous_requests_wait_for_the_matching_idle_in_one_launch(tmp_path, monkeypatch, first_terminal):
    """An unrelated status=idle must not acknowledge recovery of the first request."""
    import sys
    from types import SimpleNamespace
    import speech_acceptance

    records = [Evidence(tmp_path / name, name) for name in ('first', 'second')]
    requests = [{'kind': 'transport', 'color': color, 'request_id': name}
                for name, color in (('first', 'red'), ('second', 'blue'))]
    subscriptions = {}
    published = []
    launches = []
    current_step = [0]
    stopped = []

    class FakeNode:
        def create_publisher(self, *_args):
            return SimpleNamespace(publish=lambda message: published.append(
                (current_step[0], json.loads(message.data)['request_id'])))

        def create_subscription(self, _type, topic, callback, _qos):
            subscriptions[topic] = callback

        def get_subscriptions_info_by_topic(self, _topic):
            return [SimpleNamespace(node_name='me332_speech_transport')]

        def destroy_node(self):
            pass

    def status(value):
        subscriptions['/me332/speech_mission_status'](SimpleNamespace(data=value))

    def detail(event):
        subscriptions['/me332/speech_mission_detail'](SimpleNamespace(data=json.dumps(event)))

    def spin_once(_node, **_kwargs):
        current_step[0] += 1
        if current_step[0] == 1:
            status('idle')
        elif current_step[0] == 2:
            detail({'request_id': 'first', 'state': first_terminal})
            status('idle')
        elif current_step[0] == 3:
            detail({'state': 'idle', 'previous_request_id': 'unrelated'})
        elif current_step[0] == 4:
            detail({'state': 'idle', 'previous_request_id': 'first'})
        elif current_step[0] == 5:
            detail({'request_id': 'second', 'state': 'succeeded'})
            detail({'state': 'idle', 'previous_request_id': 'second'})
        else:
            raise AssertionError('The orchestrator did not finish the two acknowledged requests')

    def popen(command, **_kwargs):
        launches.append(command)
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setitem(sys.modules, 'rclpy', SimpleNamespace(init=lambda **_: None,
        create_node=lambda _: FakeNode(), spin_once=spin_once, try_shutdown=lambda: None))
    monkeypatch.setitem(sys.modules, 'rclpy.qos', SimpleNamespace(
        DurabilityPolicy=SimpleNamespace(TRANSIENT_LOCAL=1), QoSProfile=lambda **_: None))
    monkeypatch.setitem(sys.modules, 'std_msgs.msg', SimpleNamespace(String=lambda **kwargs: SimpleNamespace(**kwargs)))
    monkeypatch.setattr(speech_acceptance.subprocess, 'Popen', popen)
    monkeypatch.setattr(speech_acceptance, 'stop_process_group', stopped.append)
    monkeypatch.setenv('ROS_DOMAIN_ID', '231')
    monkeypatch.setenv('GZ_PARTITION', 'me332_test_synthetic_lifecycle')

    speech_acceptance.run_ros(records, requests, 10, ['gui:=false'], tmp_path)

    assert published == ([(1, 'first'), (4, 'second')]
                         if first_terminal == 'succeeded' else [(1, 'first')])
    assert len(launches) == 1
    assert launches[0][:4] == ['ros2', 'launch', 'me332_project', 'speech_transport.launch.py']
    if first_terminal == 'succeeded':
        assert all(record.data['outcome'] == 'succeeded' for record in records)
        assert all(record.data['recovery'] == 'idle' for record in records)
    else:
        assert [record.data['outcome'] for record in records] == ['failed', 'not_run']
        assert records[1].data['detail'] == 'Skipped because the earlier task failed'
    assert len(stopped) == 1
