import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from me332_arm.kinematics import stow
from me332_interaction import transport as candidate

@pytest.fixture
def mission(monkeypatch):
    monkeypatch.setattr(candidate.time, 'monotonic', lambda: 10.)
    m = candidate.TransportMission.__new__(candidate.TransportMission)
    m.return_deadline = 20.
    m.position = (6.21, .80, 0., 10.)
    m.pending_controllers = None
    m.controller_client = SimpleNamespace(service_is_ready=lambda: False)
    m.next_ready_check = 0.
    m.controller_read_at = 9.8
    m.active_controllers = {'joint_state_broadcaster','imu_sensor_broadcaster',
                            'joint_group_effort_controller','arm_controller','gripper_controller'}
    m.controller_mode = 'champ'
    m.stairs_state = 'succeeded'
    m.gait_status = 'settling'
    m.cargo_reading = (10., 'empty', None)
    m.arm_feedback = {'arm_controller': (10., ('a','b','c','d'), stow, (0.,)*4),
                      'gripper_controller': (10., ('a','b'), (.026,.026), (0.,)*2)}
    m.velocity = SimpleNamespace(publish=Mock())
    m.return_route = candidate.CargoReturn()
    m.fail = Mock()
    return m

def velocities(m):
    return [(c.args[0].linear.x, c.args[0].linear.y, c.args[0].angular.z)
            for c in m.velocity.publish.call_args_list]

def test_walking_does_not_depend_on_inactive_rl_settling(mission):
    mission.recovery_tick()
    assert len(velocities(mission)) == 1
    assert any(abs(v) > 0.01 for v in velocities(mission)[0])

@pytest.mark.parametrize('fault', ['stale_controller','both_active','wrong_mode','stale_odom',
                                  'stale_arm','cargo','invalid_position','timeout'])
def test_lost_safety_causes_stop(mission, fault):
    if fault == 'stale_controller': mission.controller_read_at = 9.24
    if fault == 'both_active': mission.active_controllers.add('rl_kp')
    if fault == 'wrong_mode': mission.controller_mode = 'transition'
    if fault == 'stale_odom': mission.position = (6.21,.8,0.,9.49)
    if fault == 'stale_arm': mission.cargo_reading = (7.,'empty',None)
    if fault == 'cargo': mission.cargo_reading = (10.,'red',None)
    if fault == 'invalid_position': mission.position = (4.2,.8,0.,10.)
    if fault == 'timeout': mission.return_deadline = 9.
    mission.recovery_tick()
    assert velocities(mission) == [(0.,0.,0.)]

def test_actual_readback_can_restore_motion(mission):
    mission.active_controllers = set()
    mission.controller_client.service_is_ready = lambda: True
    future = SimpleNamespace(done=lambda:True, result=lambda: SimpleNamespace(controller=[
        SimpleNamespace(name=n,state='active') for n in ('joint_state_broadcaster','imu_sensor_broadcaster',
        'joint_group_effort_controller','arm_controller','gripper_controller')]))
    mission.controller_client.call_async = lambda request: future
    mission.recovery_tick()
    assert mission.controller_read_at == 10.
    assert any(abs(v) > .01 for v in velocities(mission)[0])


def test_measured_stalled_pose_gets_sufficient_forward_request():
    route = candidate.CargoReturn()
    command = route.command(6.384, -.603, -.015)
    assert command.linear.x >= .14
