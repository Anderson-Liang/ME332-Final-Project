"""Measured, exclusive gesture control for the simulated Go2 base."""

import json
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import FloatingPointRange, ParameterDescriptor
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import Empty, String
from std_srvs.srv import SetBool, Trigger

from me332_interaction.gesture_ros_feedback import HOLD_TIMEOUT_S, HOLD_TOPIC, REQUEST_TOPIC


class GestureMotion(Node):
    directions = {'summon': 1.0, 'dismiss': -1.0}
    height_speeds = {'stand': .06, 'crouch': -.06}

    def __init__(self):
        super().__init__('me332_gesture_motion')
        self.declare_parameter(
            'walk_speed_mps', 0.12,
            ParameterDescriptor(
                description='Forward and backward speed for gesture motion in metres per second.',
                floating_point_range=[FloatingPointRange(from_value=0.01, to_value=0.20, step=0.0)],
            ),
        )
        self.declare_parameter(
            'walk_distance_m', 0.24,
            ParameterDescriptor(
                description='Distance in metres for one summon or dismiss gesture.',
                floating_point_range=[FloatingPointRange(from_value=0.01, to_value=0.60, step=0.0)],
            ),
        )
        self.use_control_arbiter = self.declare_parameter('use_control_arbiter', False).value
        self.hybrid_control = self.declare_parameter('hybrid_control', False).value
        self.hybrid_mode = 'champ'
        self.stand_height = self.declare_parameter('stand_height_m', 0.0).value
        self.crouch_height = self.declare_parameter('crouch_height_m', 0.0).value
        self.crouch_height_delta = self.declare_parameter('crouch_height_delta_m', 0.010).value
        self.velocity = self.create_publisher(
            Twist, '/me332/control/gesture_cmd_vel' if self.use_control_arbiter else '/cmd_vel', 10)
        self.status = self.create_publisher(String, '/me332/gesture_motion_status', QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(String, REQUEST_TOPIC, self.request, 10)
        self.create_subscription(String, HOLD_TOPIC, self.hold, 1)
        self.height_limit = None
        self.create_subscription(String, '/me332/champ/height_limit', self.on_height_limit,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Odometry, '/odom', self.odometry, qos_profile_sensor_data)
        self.create_subscription(String, '/me332/stair_gait_status', self.gait_status,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        if self.hybrid_control:
            self.create_subscription(String, '/me332/hybrid/controller_mode', self.on_hybrid_mode,
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.posture = self.create_client(SetBool, '/me332/base_stand')
        self.control_claim = self.create_client(Trigger, '/me332/control/gesture/claim')
        self.control_release = self.create_client(Trigger, '/me332/control/gesture/release')
        self.control_stop = self.create_client(Trigger, '/me332/control/stop')
        if self.use_control_arbiter:
            self.create_subscription(Empty, '/me332/control/emergency_stop', self.on_control_stop, 10)
        self.pose = None
        self.gait = 'waiting'
        self.standing_z = None
        self.goal = None
        self.hold_until = None
        self.pending = None
        self.pending_kind = None
        self.control_owned = False
        self.finish_result = None
        self.create_timer(0.05, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.report('waiting_for_base')

    def odometry(self, message):
        p = message.pose.pose.position
        q = message.pose.pose.orientation
        tilt = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (q.x*q.x + q.y*q.y))))
        yaw = math.atan2(2.0 * (q.w*q.z + q.x*q.y), 1.0 - 2.0 * (q.y*q.y + q.z*q.z))
        stamp = message.header.stamp
        if all(map(math.isfinite, (p.x, p.y, p.z, yaw, tilt))):
            self.pose = (p.x, p.y, p.z, yaw, tilt,
                         stamp.sec + stamp.nanosec * 1e-9, time.monotonic())

    def gait_status(self, message):
        self.gait = message.data

    def on_height_limit(self, message):
        self.height_limit = message.data

    def on_hybrid_mode(self, message):
        if message.data in ('champ', 'rl', 'transition'):
            self.hybrid_mode = message.data

    def gait_busy(self):
        return not (self.hybrid_control and self.hybrid_mode == 'champ') and self.gait in (
            'walking', 'settling', 'posture_transition')

    def report(self, state, detail='', distance=None):
        self.phase = state
        data = json.dumps({'state': state, 'gesture': self.goal, 'detail': detail,
                           'body_z_m': self.pose[2] if self.pose else None,
                           'displacement_m': distance}, sort_keys=True)
        self.status.publish(String(data=data))
        self.get_logger().info(f'GESTURE_MOTION {data}')

    def fresh_pose(self):
        return self.pose is not None and time.monotonic() - self.pose[-1] < 3.0

    def request(self, message):
        if message.data == 'stop':
            self.emergency_stop_request()
            return
        self.start_goal(message.data)

    def hold(self, message):
        """Refresh live input without re-requesting ownership or queuing moves."""
        now = time.monotonic()
        if self.goal is None:
            self.start_goal(message.data, hold_until=now + HOLD_TIMEOUT_S)
        elif self.hold_until is not None and self.phase != 'releasing_control':
            if message.data == self.goal and now < self.hold_until:
                self.hold_until = now + HOLD_TIMEOUT_S
            else:
                # A claim already in flight must still be collected and released.
                self.hold_until = 0.
                if self.pending_kind != 'claim':
                    self.finish('released', 'Live gesture ended')

    def start_goal(self, name, hold_until=None):
        if self.goal is not None or (name not in self.directions and name not in self.height_speeds):
            return
        self.goal = name
        self.hold_until = hold_until
        self.deadline = time.monotonic() + 45
        self.settled_since = None
        if not self.fresh_pose() or not self.posture.service_is_ready():
            self.finish('failed', 'Wait for fresh Gazebo odometry and the base posture controller')
            return
        if self.standing_z is None:
            self.standing_z = self.pose[2]
        if self.use_control_arbiter:
            if not self.control_claim.service_is_ready():
                self.finish('failed', 'The shared base-control arbiter is unavailable')
                return
            self.pending = self.control_claim.call_async(Trigger.Request())
            self.pending_kind = 'claim'
            self.report('requesting_control')
            return
        self.request_posture()

    def request_posture(self):
        if self.hold_until is not None and time.monotonic() >= self.hold_until:
            self.finish('released', 'Live gesture ended before motion started')
            return
        if self.hybrid_control and self.hybrid_mode != 'champ':
            self.finish('failed', 'Gesture posture requires the CHAMP base controller')
            return
        if self.gait_busy():
            self.report('waiting_for_gait', 'Waiting for the base gait to settle')
            return
        if not self.posture.service_is_ready():
            self.finish('failed', 'The base posture controller is unavailable')
            return
        if self.hold_until is not None:
            # CHAMP gates walking on its measured standing posture. A SetBool
            # target here would keep raising/lowering after the user stopped.
            self.deadline = math.inf
            self.walk_start = self.pose[5]
            self.walk_speed_mps = self.get_parameter('walk_speed_mps').value
            self.report('walking' if self.goal in self.directions else 'adjusting_height')
            return
        self.pending = self.posture.call_async(SetBool.Request(data=self.goal != 'crouch'))
        self.pending_kind = 'posture'
        self.report('requesting_posture')

    def _clear_goal(self):
        self.goal = None
        self.hold_until = None
        self.pending = None
        self.pending_kind = None
        self.finish_result = None

    def _complete_finish(self, state, detail, distance=None):
        self.report(state, detail, distance)
        self._clear_goal()

    def _release_completed(self):
        try:
            result = self.pending.result()
        except Exception as error:
            result = None
            detail = f'Could not confirm release of base control: {error}'
        else:
            detail = ''
        self.pending = None
        self.pending_kind = None
        self.control_owned = False
        state, original_detail, distance = self.finish_result
        if result is None or not result.success:
            message = detail or (result.message if result is not None else '')
            try:
                if self.control_stop.service_is_ready():
                    self.control_stop.call_async(Trigger.Request())
            except RuntimeError:
                pass
            self._complete_finish('failed', f'{original_detail}; {message or "base release failed"}. Emergency stop requested.', distance)
        else:
            self._complete_finish(state, original_detail, distance)

    def finish(self, state, detail, distance=None):
        self.velocity.publish(Twist())
        if self.use_control_arbiter and self.control_owned:
            self.finish_result = (state, detail, distance)
            if not self.control_release.service_is_ready():
                try:
                    if self.control_stop.service_is_ready():
                        self.control_stop.call_async(Trigger.Request())
                except RuntimeError:
                    pass
                self.control_owned = False
                self._complete_finish('failed', f'{detail}; control release service unavailable, emergency stop requested', distance)
                return
            self.pending = self.control_release.call_async(Trigger.Request())
            self.pending_kind = 'release'
            self.report('releasing_control', detail)
            if self.pending.done():
                self._release_completed()
            return
        self._complete_finish(state, detail, distance)

    def on_control_stop(self, _message):
        """Drop the local gesture task after the arbiter broadcasts its latched stop."""
        self.velocity.publish(Twist())
        # The arbiter clears the owner before publishing this event, so a release
        # call would fail by design. Drop any pending local operation immediately.
        was_active = self.goal is not None
        requested_stop = self.goal == 'stop'
        self.pending = None
        self.pending_kind = None
        self.control_owned = False
        if was_active:
            detail = ('Emergency stop latched' if requested_stop
                      else 'Emergency stop received during gesture motion')
            self._complete_finish('failed', detail)

    def emergency_stop_request(self):
        self.hold_until = None
        self.velocity.publish(Twist())
        if not self.use_control_arbiter or not self.control_stop.service_is_ready():
            self.finish('failed', 'Emergency stop requested but the shared arbiter is unavailable')
            return
        self.goal = 'stop'
        self.deadline = time.monotonic() + 5
        self.pending = self.control_stop.call_async(Trigger.Request())
        self.pending_kind = 'stop'
        self.report('requesting_stop')

    def tick(self):
        if self.goal is None:
            available = self.fresh_pose() and self.posture.service_is_ready()
            if available and self.phase == 'waiting_for_base':
                self.report('idle')
            elif not available and self.phase != 'waiting_for_base':
                self.report('waiting_for_base')
            return
        if self.phase == 'releasing_control':
            if self.pending is not None and self.pending.done():
                self._release_completed()
            return
        if self.pending_kind == 'stop':
            if self.pending is not None and self.pending.done():
                try:
                    result = self.pending.result()
                except Exception as error:
                    self._complete_finish('failed', f'Emergency stop failed: {error}')
                    return
                self.pending = None
                self.pending_kind = None
                self.control_owned = False
                self._complete_finish('failed', result.message or 'Emergency stop latched')
            elif time.monotonic() > self.deadline:
                self._complete_finish('failed', 'Emergency stop service timed out')
            return
        # Collect a late claim before applying cancellation and odometry checks.
        # Otherwise finish() would discard the future without releasing the lease.
        if self.phase == 'requesting_control':
            if self.pending is None or not self.pending.done():
                if time.monotonic() > self.deadline:
                    self.finish('failed', 'Control claim timed out')
                return
            try:
                result = self.pending.result()
            except Exception as error:
                self.finish('failed', str(error))
                return
            self.pending = None
            self.pending_kind = None
            if not result.success:
                self.finish('failed', result.message or 'The shared base-control lease was rejected')
                return
            self.control_owned = True
        if self.hold_until is not None and time.monotonic() >= self.hold_until:
            self.finish('released', 'Live gesture ended or timed out')
            return
        if self.hybrid_control and self.hybrid_mode != 'champ':
            self.finish('failed', 'Gesture motion requires the CHAMP base controller')
            return
        if time.monotonic() > self.deadline or not self.fresh_pose() or self.pose[4] > 0.45:
            self.finish('failed', 'Motion deadline, stale odometry, or excessive base tilt')
            return
        if self.phase == 'requesting_control':
            self.request_posture()
            return
        if self.phase == 'requesting_posture':
            if self.pending is None or not self.pending.done():
                return
            try:
                result = self.pending.result()
            except Exception as error:
                self.finish('failed', str(error))
                return
            self.pending = None
            self.pending_kind = None
            if result.success:
                self.report('verifying_posture')
            else:
                self.finish('failed', result.message)
            return
        if self.phase == 'waiting_for_gait':
            if not self.gait_busy():
                self.request_posture()
            return
        x, y, z, yaw, _, t, _ = self.pose
        if self.hold_until is not None:
            command = Twist()
            if self.goal in self.directions:
                ramp = min(1., max(0., (t - self.walk_start) / .35))
                command.linear.x = self.directions[self.goal] * self.walk_speed_mps * ramp
            elif self.goal == self.height_limit or self.phase == 'height_limit':
                if self.phase != 'height_limit':
                    self.report('height_limit', 'CHAMP posture command reached its limit')
            else:
                command.linear.z = self.height_speeds[self.goal]
            self.velocity.publish(command)
            return
        if self.phase == 'verifying_posture':
            if self.goal == 'crouch':
                reached = (z <= self.crouch_height if self.crouch_height > 0.0
                           else z <= self.standing_z - self.crouch_height_delta)
            else:
                reached = (z >= self.stand_height if self.stand_height > 0.0
                           else z >= self.standing_z - 0.006)
            if not reached:
                self.settled_since = None
                return
            if self.settled_since is None:
                self.settled_since = t
            if t - self.settled_since < 0.4:
                return
            if self.gait == 'posture_transition' and self.gait_busy():
                return
            if self.goal in self.directions:
                self.origin = (x, y, yaw)
                self.walk_speed_mps = self.get_parameter('walk_speed_mps').value
                self.walk_distance_m = self.get_parameter('walk_distance_m').value
                if self.hybrid_control:
                    # Gazebo can run below 0.1x under GUI load. Bound both clocks.
                    self.walk_start = t
                    self.walk_timeout = 2.0 + 3.0 * self.walk_distance_m / self.walk_speed_mps
                    self.deadline = time.monotonic() + 120.
                    self.brake_time = None
                self.report('walking')
            else:
                self.finish('succeeded', 'Measured target height held for 0.4 simulated seconds')
            return
        if self.phase != 'walking':
            return
        x0, y0, yaw0 = self.origin
        progress = (x - x0)*math.cos(yaw0) + (y - y0)*math.sin(yaw0)
        direction = self.directions[self.goal]
        remaining = self.walk_distance_m - direction * progress
        command = Twist()
        if self.hybrid_control:
            elapsed = t - self.walk_start
            if not 0 <= elapsed <= self.walk_timeout:
                self.finish('failed', 'Gesture walk exceeded its simulation time budget', progress)
                return
            if remaining <= 0 and self.brake_time is None:
                self.brake_time = t
            if self.brake_time is not None:
                # Keep the lease through the final footfalls, even if the body rocks back.
                if t - self.brake_time >= .55:
                    self.finish('succeeded', 'Measured signed walking displacement', progress)
                    return
            else:
                # Pure longitudinal inputs engage CHAMP's straight-line tracker.
                # Ease into the gait and reduce speed over the last 8 cm.
                ramp = min(1., elapsed / .35)
                approach = min(1., remaining / .08)
                cruise = self.walk_speed_mps
                slow = min(cruise, .09)
                command.linear.x = direction * ramp * (slow + (cruise - slow) * approach)
        elif remaining <= 0:
            self.finish('succeeded', 'Measured signed walking displacement', progress)
            return
        else:
            command.linear.x = direction * self.walk_speed_mps
            error = math.remainder(yaw0 - yaw, math.tau)
            command.angular.z = max(-0.22, min(0.22, 1.6 * error))
        self.velocity.publish(command)


def main(args=None):
    rclpy.init(args=args)
    node = GestureMotion()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.control_owned:
            try:
                if node.control_stop.service_is_ready():
                    node.control_stop.call_async(Trigger.Request())
            except RuntimeError:
                pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
