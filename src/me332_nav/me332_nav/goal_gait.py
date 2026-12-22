"""Visual goal-disc clearance for the CHAMP finish of both standard courses."""
from collections import deque
import math
import time

import numpy as np
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from me332_go2 import STANDARD_SWING_HEIGHT
from me332_go2.front_camera import IMAGE_TOPIC


class RimHold:
    """Let a bouncing rear foot settle, then allow a stride before the next hold."""

    def __init__(self):
        self.until = -math.inf

    def waiting(self, t, distance, tilt, logger):
        if tilt > .18 and .10 < distance < .72 and t > self.until + .65:
            self.until = t + .45
            logger.info('Settling feet at the goal rim')
        return t < self.until


class GoalDisc:
    """Keep the higher stride while the camera passes over the disc and loses sight."""

    def __init__(self, normal_height=STANDARD_SWING_HEIGHT):
        self.normal_height = normal_height
        self.hits = deque(maxlen=2)
        self.raised = False

    def reset(self):
        self.hits.clear()
        self.raised = False

    def observe_range(self, t, distance):
        """Accept a single fresh visual measurement, including pre-fitted discs."""
        if not self.raised and (not self.hits or t > self.hits[-1][0]):
            self.hits.append((t, distance))

    def observe(self, msg):
        from .lidar_explore import floor_center, magenta, stamp

        t = stamp(msg)
        if self.raised or (self.hits and t <= self.hits[-1][0]):
            return
        if (msg.encoding not in ('rgb8', 'bgr8') or not msg.width or not msg.height
                or msg.step < 3*msg.width or len(msg.data) != msg.step*msg.height):
            return
        data = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
        rgb = data[:, :3*msg.width].reshape(msg.height, msg.width, 3)
        arc = magenta(rgb if msg.encoding == 'rgb8' else rgb[:, :, ::-1])
        if arc is not None:
            center = floor_center(arc[-1], msg.width, msg.height)
            if center is not None and abs(center[1]) < .2:
                self.observe_range(t, math.hypot(*center))

    def height(self, distance, now):
        # Keep the normal stride until the front feet are on the disc.
        # The hind feet meet the rim about 20–25 cm from the centre.
        if distance <= .10 or distance > .65:
            self.reset()
        elif distance <= .50 and len(self.hits) == 2 and all(
                0 <= now-t <= .60 and abs(r-distance) <= .20 for t, r in self.hits):
            self.raised = True
        return max(.05, self.normal_height) if self.raised else self.normal_height


class GoalGait:
    """Serialize CHAMP parameter changes without blocking the navigation timer."""

    def __init__(self, client, logger, *, normal_height=STANDARD_SWING_HEIGHT):
        self.disc = GoalDisc(normal_height)
        self.client = client
        self.logger = logger
        self.applied = normal_height
        self.pending = None

    @classmethod
    def for_controller(cls, node, *, normal_height=STANDARD_SWING_HEIGHT):
        return cls(AsyncParameterClient(node, "/quadruped_controller_node"),
                   node.get_logger(), normal_height=normal_height)

    @classmethod
    def attach(cls, node, *, normal_height=STANDARD_SWING_HEIGHT, active=None):
        gait = cls.for_controller(node, normal_height=normal_height)

        def image_received(image):
            if active is None or active():
                gait.disc.observe(image)

        node.create_subscription(Image, IMAGE_TOPIC, image_received, qos_profile_sensor_data)
        return gait

    def update(self, distance, now):
        if distance is None:
            self.disc.reset()
        target = self.disc.normal_height if distance is None else self.disc.height(distance, now)
        if self.pending is not None:
            future, requested, started = self.pending
            if not future.done() and time.monotonic() - started < 1.:
                return
            self.pending = None
            if not future.done():
                future.cancel()
                self.applied = None  # The server may have processed a lost reply.
                self.logger.warning("CHAMP swing height acknowledgement timed out")
            elif future.exception() is not None:
                self.applied = None
                self.logger.warning(f"CHAMP swing height update failed: {future.exception()}")
            else:
                result = future.result().results[0]
                if result.successful:
                    self.applied = requested
                else:
                    self.logger.warning(f"CHAMP rejected swing height: {result.reason}")
        if target == self.applied:
            return
        if not self.client.services_are_ready():
            self.logger.warning("Waiting for CHAMP parameter services", throttle_duration_sec=2.)
            return
        if distance is not None:
            self.logger.info(f"Goal disc at {distance:.3f} m, requesting {target:.3f} m swing height")
        future = self.client.set_parameters([Parameter('gait.swing_height', value=target)])
        self.pending = future, target, time.monotonic()
