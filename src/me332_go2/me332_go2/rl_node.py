"""Simulation-only velocity policy adapter, sharing the stair controller's joint interface."""
import csv
import os
from pathlib import Path
import time
from collections import deque

from controller_manager_msgs.srv import ListControllers
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import SetBool

from me332_go2.rl_posture import (
    crouch_target, posture_height_reached, posture_request_allowed,
)
from me332_go2.rl_policy import (
    DT, Policy, body_rate_z, body_speed, forward_target, gravity, indices, landing_tilt, level_stance, reverse_target,
)


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class RLOutputGate:
    REQUIRED = frozenset(('stair_leg_controller', 'rl_kp', 'rl_kd'))
    CHAMP = 'joint_group_effort_controller'

    def __init__(self, hybrid, max_age=0.5):
        self.hybrid = hybrid
        self.max_age = max_age
        self.mode = None if hybrid else 'rl'
        self.generation = 0
        self.checked_at = None

    def set_mode(self, mode):
        mode = mode.strip().lower()
        if mode != self.mode:
            self.mode = mode
            self.generation += 1
            self.checked_at = None

    def invalidate(self):
        self.checked_at = None

    def update(self, controllers, now, generation):
        if generation != self.generation:
            return
        active = {item.name for item in controllers if item.state == 'active'}
        self.checked_at = (now if self.REQUIRED <= active and self.CHAMP not in active else None)

    def allowed(self, now):
        return (self.mode == 'rl' and self.checked_at is not None
                and 0 <= now - self.checked_at <= self.max_age)


class RLGait(Node):
    def __init__(self):
        super().__init__('me332_rl_gait')
        if not self.get_parameter('use_sim_time').value:
            raise RuntimeError('This controller is for simulation only')
        self.rate_source = self.declare_parameter('rl_rate_z', 'gyro').value
        if self.rate_source not in ('gyro', 'imu_delta'):
            raise ValueError('Unknown rl_rate_z')
        self.ascent_trim = self.declare_parameter('rl_ascent_trim', 0.).value
        if not 0 <= self.ascent_trim <= .05:
            raise ValueError('rl_ascent_trim must be in [0, 0.05] m/s')
        self.landing_fade = self.declare_parameter('rl_landing_fade', 0.).value
        if not 0 <= self.landing_fade <= 1.2:
            raise ValueError('rl_landing_fade must be in [0, 1.2] seconds')
        self.last_tilt = 0.
        self.tilt_time = None
        self.reverse_descent = self.declare_parameter('rl_reverse_descent', 0.).value
        if not 0 <= self.reverse_descent <= .12:
            raise ValueError('rl_reverse_descent must be in [0, 0.12] m/s')
        self.descent = self.declare_parameter('rl_descent', 0.).value
        if not 0 <= self.descent <= .12:
            raise ValueError('rl_descent must be in [0, 0.12] m/s')
        self.previous_imu = None
        self.observed_z = 0.
        trace_dir = os.environ.get('ME332_RL_TRACE_DIR')
        self.trace = (Path(trace_dir)/'actor.csv').open('x') if trace_dir else None
        if self.trace:
            self.writer = csv.writer(self.trace)
            self.writer.writerow(('sim','odom_sim','vx','vy','wz','actor_vx','actor_vy','actor_wz',
                                  'gyro_z','gravity_z','state','observed_z','imu_sim'))
        self.policy = Policy(self.declare_parameter('rl_root', '').value)
        self.alpha = self.declare_parameter('rl_alpha', 1.).value
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError('rl_alpha must be in (0, 1]')
        head = self.declare_parameter('rl_head', 'none').value
        if head != 'none':
            self.policy.load_head(head)
            self.get_logger().info(f'Using residual weights from {head}')
        order = self.declare_parameter('output_joints', ['']).value
        if len(order) != 12 or set(order) != set(self.policy.names):
            raise ValueError('Expected 12 Go2 leg joints in controller order')
        self.output = indices(self.policy.names, order)
        self.status = self.create_publisher(String, '/me332/stair_gait_status',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_service(SetBool, '/me332/base_stand', self.on_base_stand)
        hybrid = self.declare_parameter('rl_hybrid_control', False).value
        self.output_gate = RLOutputGate(hybrid=hybrid)
        self.entry_duration = self.declare_parameter('rl_entry_duration', 0.).value
        if not np.isfinite(self.entry_duration) or self.entry_duration < 0.:
            raise ValueError('rl_entry_duration must be finite and nonnegative')
        self.entry_pending = False
        self.entry_ramp = None
        self.controller_client = self.create_client(ListControllers, '/controller_manager/list_controllers')
        self.controller_query = None
        if hybrid:
            self.create_subscription(String, '/me332/hybrid/controller_mode', self.on_controller_mode,
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(.1, self.check_controllers, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.publisher = self.create_publisher(Float64MultiArray, '/stair_leg_controller/commands', 1)
        self.gains = [self.create_publisher(Float64MultiArray, f'/rl_{k}/commands', 1)
                      for k in ('kp', 'kd')]
        self.fixed_stand = np.tile([0., .72, -1.42], 4)
        self.stand = self.fixed_stand.copy()
        self.standing_pose = self.fixed_stand.copy()
        self.posture_is_standing = True
        self.posture_transition = None
        self.posture_transition_seconds = 1.0
        self.posture_stable_since = None
        self.walking = False
        self.periods = []
        self.hold_start = None
        self.state = None
        self.imu = self.odom = self.joints = None
        self.command = np.zeros(3)
        self.last_command = -1.
        self.rest_since = self.last_tick = None
        self.initialized = False
        self.moved = False
        self.progress = deque(maxlen=8)
        self.started = time.monotonic()
        self.last_wall = self.started
        self.last_q = self.policy.rest
        self.create_subscription(Twist, '/cmd_vel', self.receive, 1)
        self.create_subscription(Imu, '/imu_sensor_broadcaster/imu',
                                 lambda msg: setattr(self, 'imu', msg), qos_profile_sensor_data)
        self.create_subscription(JointState, '/joint_states',
                                 self.on_joint, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom',
                                 lambda msg: setattr(self, 'odom', msg), qos_profile_sensor_data)
        self.next_tick = 0.
        self.create_timer(.1, self.watchdog, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.report('waiting')

    def report(self, status):
        if self.state != status:
            self.state = status
            self.get_logger().info(status)
            self.status.publish(String(data=status))

    def on_base_stand(self, request, response):
        allowed, message = posture_request_allowed(
            self.initialized, self.state, self.walking, tuple(float(v) for v in self.command))
        if not allowed:
            response.success = False
            response.message = message
            return response
        try:
            target_standing = bool(request.data)
            target = (self.standing_pose.copy() if target_standing
                      else np.asarray(crouch_target(self.standing_pose), dtype=float))
        except (TypeError, ValueError) as error:
            response.success = False
            response.message = f'Could not build a safe Go2 posture target: {error}'
            return response
        if target_standing == self.posture_is_standing:
            response.success = True
            response.message = 'The requested posture is already selected.'
            return response
        self.posture_transition = (self.last_tick, self.last_q.copy(), target, target_standing)
        self.stand = target.copy()
        self.posture_stable_since = None
        self.rest_since = None
        self.report('posture_transition')
        response.success = True
        response.message = 'Safe posture transition accepted. Completion requires stable measured body height.'
        return response

    def receive(self, msg):
        cmd = np.array([msg.linear.x, msg.linear.y, msg.angular.z])
        if not np.isfinite(cmd).all():
            self.stop('bad_command')
            return
        if (not self.initialized or self.posture_transition is not None
                or not self.posture_is_standing):
            return
        self.last_command = self.last_tick
        self.command = np.clip(cmd, [-.6, -.3, -.8], [.6, .3, .8])

    def on_controller_mode(self, message):
        generation = self.output_gate.generation
        self.output_gate.set_mode(message.data)
        if self.entry_duration and self.output_gate.generation != generation:
            if self.entry_pending:
                self.command.fill(0)
            self.entry_pending = self.output_gate.mode == 'rl'
            self.entry_ramp = None
        self.check_controllers()

    def enter_stance(self, now, q, imu_q):
        """Raise the low CHAMP stance before starting the velocity policy."""
        self.report('settling')
        if not self.output_gate.allowed(time.monotonic()):
            # Do not count time without ownership toward the commanded motion.
            self.entry_ramp = None
            return
        if self.entry_ramp is None:
            self.entry_ramp = (now, q.copy(), level_stance(q, imu_q))
            self.hold_start = self.rest_since = None
        start, source, target = self.entry_ramp
        t = min(1., (now-start)/self.entry_duration)
        self.send(source + (target-source)*t*t*(3.-2.*t))
        if t >= 1.:
            self.stand = target
            self.standing_pose = target.copy()
            self.entry_pending = False
            self.entry_ramp = None

    def check_controllers(self):
        now = time.monotonic()
        if self.controller_query is not None:
            future, started, generation = self.controller_query
            if not future.done():
                if now - started <= self.output_gate.max_age:
                    return
                if generation == self.output_gate.generation:
                    self.output_gate.invalidate()
                self.controller_client.remove_pending_request(future)
            else:
                try:
                    response = future.result()
                    if response is None:
                        raise RuntimeError('empty controller manager response')
                    # Age the result from the request, so a delayed response cannot
                    # authorize output using an old controller snapshot.
                    self.output_gate.update(response.controller, started, generation)
                except Exception:
                    if generation == self.output_gate.generation:
                        self.output_gate.invalidate()
            self.controller_query = None
        if self.output_gate.mode != 'rl':
            return
        if not self.controller_client.service_is_ready():
            self.output_gate.invalidate()
            return
        future = self.controller_client.call_async(ListControllers.Request())
        self.controller_query = (future, now, self.output_gate.generation)

    def send(self, target, walking=False):
        if not self.output_gate.allowed(time.monotonic()):
            return
        for pub, key, hold in zip(self.gains, ('kps', 'kds'), (130., 5.)):
            gains = np.array(self.policy.cfg[key]) if walking else np.full(12, hold)
            pub.publish(Float64MultiArray(data=gains[self.output].tolist()))
        self.publisher.publish(Float64MultiArray(data=target[self.output].tolist()))

    def stop(self, reason):
        if not self.state.startswith('blocked:'):
            self.report('blocked:' + reason)
        self.command.fill(0)
        self.entry_pending = False
        self.entry_ramp = None
        self.posture_transition = None
        self.send(self.last_q)

    def watchdog(self):
        if time.monotonic() - self.last_wall > (1. if self.last_tick is not None else 15.):
            self.stop('clock_timeout')

    def on_joint(self, msg):
        now = stamp(msg)
        if self.last_tick is not None and now < self.last_tick:
            self.stop('clock_rewind')
            return
        if now + 1e-6 < self.next_tick:
            return
        self.next_tick = (self.next_tick if now - self.next_tick < DT else now) + DT
        self.joints = msg
        self.tick(now)

    def tick(self, now):
        self.last_wall = time.monotonic()
        if self.state.startswith('blocked:'):
            self.send(self.last_q)
            return
        if any(m is None for m in (self.imu, self.joints, self.odom)):
            if self.last_wall - self.started > 12.:
                self.stop('missing_sensor')
            return
        try:
            if self.walking and self.last_tick is not None and not 0 < now - self.last_tick < .12:
                self.get_logger().error(f'Joint sample gap {now-self.last_tick:.4f}')
                self.stop('control_time')
                return
            if any(not -.04 < now - stamp(m) < age for m, age in
                   [(self.imu, .10), (self.joints, .10), (self.odom, .20)]):
                if self.moved or self.last_wall - self.started > 12.:
                    self.stop('stale_sensor')
                else:
                    self.initialized = False
                    self.rest_since = None
                    self.command.fill(0)
                    self.report('waiting:sync')
                return
            if self.walking:
                self.periods.append(now - self.last_tick)
            self.last_tick = now
            if self.trace:
                self.actor_cmd = (0., 0., 0.)
            self.control(now)
            if self.trace:
                self.writer.writerow((now, stamp(self.odom), *self.command, *self.actor_cmd,
                                      self.imu.angular_velocity.z, self.vertical, self.state,
                                      self.observed_z, stamp(self.imu)))
                if not self.walking:
                    self.trace.flush()
        except Exception as exc:
            self.get_logger().error(str(exc))
            self.stop('invalid_state_or_inference')

    def control(self, now):
        j = self.joints
        order = indices(list(j.name), self.policy.names)
        q, dq = np.asarray(j.position)[order], np.asarray(j.velocity)[order]
        rotation = self.imu.orientation
        imu_q = (rotation.w, rotation.x, rotation.y, rotation.z)
        g = gravity(imu_q)
        self.vertical = g[2]
        w = self.imu.angular_velocity
        gyro = np.array([w.x, w.y, w.z])
        pos = self.odom.pose.pose.position
        if not np.isfinite([*q, *dq, *gyro, pos.x, pos.y, pos.z]).all():
            raise ValueError('Invalid sensor values')
        orientation = self.odom.pose.pose.orientation
        quat = np.array([orientation.w, orientation.x, orientation.y, orientation.z])
        if not .95 < np.linalg.norm(quat) < 1.05:
            raise ValueError("Invalid odometry quaternion")
        # Only the policy z-rate observation is selectable. The fall guard always
        # uses the original measured orientation and the command limits are unchanged.
        if self.rate_source == 'imu_delta':
            imu_stamp = stamp(self.imu)
            if self.previous_imu is not None:
                previous_time, previous_q = self.previous_imu
                if imu_stamp > previous_time and imu_stamp-previous_time < .12:
                    gyro[2] = body_rate_z(previous_q, imu_q, imu_stamp-previous_time)
                elif self.walking:
                    self.stop('imu_time')
                    return
            self.previous_imu = imu_stamp, imu_q
        self.observed_z = gyro[2]
        self.last_q = q
        if g[2] > -.70 or pos.z < .14:
            self.stop('fall')
            return
        if not 0 <= now - self.last_command < .30:
            self.command.fill(0)
        if not hasattr(self, 'report_at') or now >= self.report_at:
            self.get_logger().info(f't={now:.3f} xyz={pos.x:.3f},{pos.y:.3f},{pos.z:.3f} '
                                   f'gx={g[0]:.3f} max_dq={abs(dq).max():.2f} vx={self.command[0]:.2f}')
            self.report_at = now + 2.
        if not self.progress or stamp(self.odom) > self.progress[-1][0]:
            self.progress.append((stamp(self.odom), pos.x, pos.y))
        if self.entry_pending:
            self.enter_stance(now, q, imu_q)
            return
        dt = now - self.tilt_time if self.tilt_time is not None else DT
        self.tilt_time = now
        self.last_tilt = landing_tilt(self.command[0], g[0], self.last_tilt, dt, self.landing_fade)
        if np.any(self.command):
            if not self.walking:
                self.policy.reset()
                self.moved = self.walking = True
                self.previous_target = q.copy()
                self.hold_start = None
            cmd = self.command.copy()
            shape = cmd[0] > 0 or (cmd[0] < 0 and self.reverse_descent > 0)
            if shape and len(self.progress) == self.progress.maxlen:
                t0, x0, y0 = self.progress[0]
                speed = body_speed(quat, pos.x-x0, pos.y-y0, stamp(self.odom)-t0)
                if cmd[0] > 0:
                    tilt = max(g[0], self.last_tilt) if self.last_tilt > 0. else g[0]
                    cmd[0] = forward_target(cmd[0], speed, tilt, self.descent, self.ascent_trim)
                else:
                    cmd[0] = reverse_target(cmd[0], speed, g[0], self.reverse_descent)
            if self.trace:
                self.actor_cmd = cmd
            target = self.policy.step(gyro, g, cmd, q, dq)
            if self.alpha < 1.0:
                target = self.previous_target + self.alpha*(target-self.previous_target)
                self.previous_target = target
            self.send(target, walking=True)
            self.rest_since = None
            self.report('walking')
        else:
            # Ramp from the measured position into a fixed stance on zero command.
            if self.walking:
                if self.periods:
                    self.get_logger().info(f'Policy {len(self.periods)} cycles, '
                                           f'{1/np.mean(self.periods):.2f} Hz, '
                                           f'max gap {max(self.periods)*1000:.1f} ms')
                    self.periods.clear()
                self.walking = False
                self.hold_start = now
                self.hold_q = q.copy()
                try:
                    self.stand = level_stance(q, imu_q)
                    self.standing_pose = self.stand.copy()
                except ValueError as exc:
                    self.stand = self.fixed_stand.copy()
                    self.standing_pose = self.stand.copy()
                    self.get_logger().warning(
                        f'Could not preserve the current foot footprint while leveling: {exc}; '
                        'using the fixed fallback stance')
            if self.hold_start is not None and now-self.hold_start < .6:
                t = (now-self.hold_start)/.6
                self.send(self.hold_q + (self.stand-self.hold_q)*t*t*(3-2*t))
                self.report('settling')
                return
            if self.posture_transition is not None:
                transition_start, source, target, target_standing = self.posture_transition
                progress = max(0., min(1., (now-transition_start)/self.posture_transition_seconds))
                smooth = progress*progress*(3.-2.*progress)
                self.send(source + (target-source)*smooth)
                self.rest_since = None
                if progress >= 1. and posture_height_reached(target_standing, pos.z):
                    xyz = np.array([pos.x, pos.y, pos.z])
                    if (self.posture_stable_since is None
                            or np.linalg.norm(xyz-self.posture_stable_xyz) > .005
                            or abs(np.dot(quat, self.posture_stable_quat)) < .99995):
                        self.posture_stable_since = now
                        self.posture_stable_xyz = xyz
                        self.posture_stable_quat = quat.copy()
                    elif now-self.posture_stable_since >= .4:
                        self.posture_is_standing = target_standing
                        self.posture_transition = None
                        self.posture_stable_since = None
                        self.report('settling')
                    if self.posture_transition is not None:
                        self.report('posture_transition')
                        return
                else:
                    self.posture_stable_since = None
                    if now-transition_start >= 8.:
                        self.stop('posture_height')
                        return
                    self.report('posture_transition')
                    return
            self.send(self.stand)
            # Use a continuous window of measured poses, not instantaneous twist.
            xyz = np.array([pos.x, pos.y, pos.z])
            if (self.rest_since is None or np.linalg.norm(xyz-self.rest_xyz) > .005
                    or abs(np.dot(quat, self.rest_quat)) < .99995):
                self.rest_since = stamp(self.odom)
                self.rest_xyz, self.rest_quat = xyz, quat
                self.report('settling')
            if (stamp(self.odom) - self.rest_since >= .35
                    and self.last_wall - self.started >= 1.5):
                self.initialized = True
                self.report('idle')



def main():
    rclpy.init()
    node = RLGait()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            if rclpy.ok():
                node.stop('shutdown')
        except RuntimeError:
            # Launch can invalidate the context between ok() and publish().
            if rclpy.ok():
                raise
        if node.trace:
            node.trace.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
