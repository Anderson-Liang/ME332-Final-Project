from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from me332_arm.kinematics import stow
from me332_interaction import transport as candidate

def make_mission(monkeypatch,success=True):
 monkeypatch.setattr(candidate.time,'monotonic',lambda:10.)
 m=candidate.TransportMission.__new__(candidate.TransportMission)
 m.velocity=SimpleNamespace(publish=Mock());m.deadline=20.;m.fail=Mock()
 m.rearm_accepted=False;m.rearm_retry_at=0.;m.pending=SimpleNamespace(done=lambda:True,result=lambda:SimpleNamespace(success=success,message='rejected'))
 m.position=(.8,.8,0.,10.);m.pending_controllers=None;m.controller_client=SimpleNamespace(service_is_ready=lambda:False)
 m.next_ready_check=0.;m.active_controllers={'joint_state_broadcaster','imu_sensor_broadcaster','joint_group_effort_controller','arm_controller','gripper_controller'}
 m.controller_read_at=10.;m.stairs_state='idle';m.controller_mode='champ';m.gait_status='idle'
 m.cargo_reading=(10.,'empty',None);m.arm_feedback={'arm_controller':(10.,('a','b','c','d'),stow,(0.,)*4),'gripper_controller':(10.,('a','b'),(.026,.026),(0.,)*2)}
 m.change=Mock();m.reset_for_next_request=Mock();m.placement_detail='placed'
 return m

def test_rearm_success_is_consumed(monkeypatch):
 m=make_mission(monkeypatch);m.rearming_tick();assert m.pending is None;assert m.change.call_args.args[0]=='succeeded'

def test_rearm_rejection_fails(monkeypatch):
 m=make_mission(monkeypatch,False);m.rearming_tick();assert 'rejected' in m.fail.call_args.args[0];assert not m.change.called

def test_rearm_waiting_is_bounded(monkeypatch):
 m=make_mission(monkeypatch);m.rearm_accepted=False;m.rearm_retry_at=0.;m.pending=SimpleNamespace(done=lambda:False);m.deadline=9.;m.rearming_tick();assert 'Deadline' in m.fail.call_args.args[0]


def test_transient_rejection_retries_after_fresh_safe_checks(monkeypatch):
 m=make_mission(monkeypatch);m.stairs_state='succeeded';m.pending=SimpleNamespace(done=lambda:True,result=lambda:SimpleNamespace(success=False,message='Stair runner cannot rearm before a settled CHAMP return to the pickup lane'))
 service=SimpleNamespace(service_is_ready=lambda:True,call_async=Mock(return_value=object()));m.operations={'rearm_steps':service}
 m.rearming_tick();assert m.pending is None and m.rearm_retry_at==10.5
 monkeypatch.setattr(candidate.time,'monotonic',lambda:10.6);m.position=(.8,.8,0.,10.6);m.rearming_tick();assert service.call_async.called
