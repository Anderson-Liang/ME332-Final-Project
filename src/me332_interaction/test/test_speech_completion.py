"""A speech request is complete only after its own robot terminal result."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from me332_interaction import speech


def test_progress_ignores_stale_and_unrelated_robot_results():
    progress = speech.MissionProgress("this-request")
    for payload in (
        "not-json",
        "[]",
        '{"request_id":"old-request","state":"succeeded"}',
        '{"request_id":null,"state":"idle"}',
        '{"request_id":"this-request","state":42}',
    ):
        progress.observe(payload)
    assert progress.state == ""
    assert progress.report()["events"] == []
    progress.observe('{"request_id":"this-request","state":"waiting","detail":"heard red"}')
    assert progress.state == "waiting"
    assert not progress.completed
    progress.observe('{"request_id":"this-request","state":"succeeded","detail":"deposited"}')
    assert progress.completed
    assert progress.report()["state"] == "succeeded"


def test_cli_waits_for_own_task_and_saves_audio_provenance(tmp_path):
    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"sample audio")
    result_path = tmp_path / "result.json"
    transcript = "请把红色方块拿起来，走过台阶到对面，再把它放到地上。"

    def succeed(message, *, wait, timeout, progress):
        recipe = json.loads(message)
        assert wait is True and timeout == 90.0
        assert recipe["request_id"] == progress.request_id
        assert recipe["transcript"] == transcript
        progress.observe(json.dumps({"request_id": progress.request_id, "state": "succeeded", "detail": "placed"}))
        return progress.report()

    with patch.object(speech, "transcribe_wav", return_value=transcript), patch.object(speech, "_publish_request", side_effect=succeed), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        assert speech.main(["--audio", str(audio), "--wait", "--timeout", "90", "--result", str(result_path)]) == 0
    result = json.loads(result_path.read_text())
    assert result["exit_code"] == 0
    assert result["input"]["kind"] == "wav"
    assert result["input"]["path"] == str(audio.resolve())
    assert len(result["input"]["sha256"]) == 64
    assert result["transcript"] == transcript
    assert result["mission"]["state"] == "succeeded"
    assert result["request"]["request_id"] == result["mission"]["request_id"]


def test_cli_records_robot_failure_and_returns_nonzero(tmp_path):
    audio = tmp_path / "speech.wav"
    audio.touch()
    result_path = tmp_path / "failed.json"

    def fail(message, *, wait, timeout, progress):
        progress.observe(json.dumps({"request_id": progress.request_id, "state": "failed", "detail": "gripper timeout"}))
        raise RuntimeError("Robot mission failed. gripper timeout")

    with patch.object(speech, "transcribe_wav", return_value="拿起红球，跨过台阶到对面，把它放在地面上"), patch.object(speech, "_publish_request", side_effect=fail), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        assert speech.main(["--audio", str(audio), "--wait", "--result", str(result_path)]) == 1
    result = json.loads(result_path.read_text())
    assert result["exit_code"] == 1
    assert result["mission"]["state"] == "failed"
    assert "gripper timeout" in result["error"]


def test_invalid_timeout_is_rejected_before_audio_or_ros():
    transcribe = Mock()
    publish = Mock()
    with patch.object(speech, "transcribe_wav", transcribe), patch.object(speech, "_publish_request", publish), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        assert speech.main(["--audio", "unused.wav", "--wait", "--timeout", "nan"]) == 1
    transcribe.assert_not_called()
    publish.assert_not_called()


def test_cli_cannot_report_success_when_explicit_result_cannot_be_saved(tmp_path):
    audio = tmp_path / "speech.wav"
    audio.touch()
    occupied = tmp_path / "occupied"
    occupied.touch()
    with patch.object(speech, "transcribe_wav", return_value="拿起红球，跨过台阶到对面，把它放在地面上"), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        assert speech.main(["--audio", str(audio), "--dry-run", "--result", str(occupied / "result.json")]) == 1


@pytest.mark.parametrize("terminal,expected", [("succeeded", None), ("failed", "Robot mission failed"), (None, "Timed out")])
def test_ros_wait_uses_correlated_terminal_feedback_and_cleans_up(monkeypatch, terminal, expected):
    clock = [0.0]
    published = []
    callbacks = {}
    node = SimpleNamespace(destroy_node=Mock())
    publisher = SimpleNamespace(
        publish=lambda message: published.append(json.loads(message.data)),
        get_subscription_count=lambda: 1,
    )
    node.create_publisher = lambda *_args: publisher
    node.create_subscription = lambda _kind, topic, callback, _qos: callbacks.update({topic: callback})
    node.get_subscriptions_info_by_topic = lambda _topic: [SimpleNamespace(node_name="me332_speech_transport")]
    queued = [
        {"request_id": "old", "state": "succeeded"},
        {"request_id": "mine", "state": "waiting"},
    ]
    if terminal:
        queued.append({"request_id": "mine", "state": terminal, "detail": "robot result"})

    def spin_once(_node, *, timeout_sec):
        clock[0] += timeout_sec
        if not published:
            callbacks["/me332/speech_mission_status"](SimpleNamespace(data="idle"))
        elif queued:
            callbacks["/me332/speech_mission_detail"](SimpleNamespace(data=json.dumps(queued.pop(0))))

    rclpy = ModuleType("rclpy")
    rclpy.init = Mock()
    rclpy.create_node = lambda _name: node
    rclpy.spin_once = spin_once
    rclpy.try_shutdown = Mock()
    qos = ModuleType("rclpy.qos")
    qos.DurabilityPolicy = SimpleNamespace(TRANSIENT_LOCAL=1)
    qos.QoSProfile = lambda **kwargs: kwargs
    messages = ModuleType("std_msgs.msg")
    messages.String = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "rclpy", rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.qos", qos)
    monkeypatch.setitem(sys.modules, "std_msgs.msg", messages)
    monkeypatch.setattr(speech, "monotonic", lambda: clock[0])
    progress = speech.MissionProgress("mine")
    message = json.dumps({"kind": "transport", "color": "red", "request_id": "mine"})
    if expected:
        with pytest.raises(RuntimeError, match=expected):
            speech._publish_request(message, wait=True, timeout=1.0, progress=progress)
    else:
        result = speech._publish_request(message, wait=True, timeout=1.0, progress=progress)
        assert result["state"] == "succeeded"
    assert len(published) == 1
    assert progress.state == (terminal if terminal else "waiting")
    assert all(event["state"] != "succeeded" for event in progress.events[:-1])
    node.destroy_node.assert_called_once()
    rclpy.try_shutdown.assert_called_once()
