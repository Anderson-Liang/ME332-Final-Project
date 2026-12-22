"""Gesture command channels and feedback from the Go2 controller."""

import json
import time

HOLD_TOPIC = "/me332/gesture_hold"
REQUEST_TOPIC = "/me332/gesture_request"
HOLD_TIMEOUT_S = .40
MAX_INPUT_AGE_S = .30


class MotionFeedback:
    terminal_states = frozenset(("idle", "succeeded", "failed", "released"))

    def __init__(self):
        self.node = None
        self.state = None
        self.pending = None
        self.sent_at_ns = 0

    def bind(self, node):
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String

        self.node = node
        node.create_subscription(
            String, "/me332/gesture_motion_status", self.receive,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )

    def receive(self, message, info):
        try:
            report = json.loads(message.data)
        except (TypeError, ValueError):
            return
        if not isinstance(report, dict):
            return
        state = report.get("state")
        if not isinstance(state, str):
            return
        stamp = info.get("source_timestamp", 0)
        if self.pending is not None and stamp and stamp < self.sent_at_ns:
            return
        self.state = state
        if (self.pending is not None and report.get("gesture") == self.pending
                and state in ("succeeded", "failed")):
            self.pending = None

    def started(self, command):
        self.pending = command
        self.sent_at_ns = time.time_ns()

    def ready(self):
        import rclpy

        rclpy.spin_once(self.node, timeout_sec=0)
        return self.pending is None and self.state in self.terminal_states
