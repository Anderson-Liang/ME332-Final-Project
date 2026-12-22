"""Compile and execute the same command-isolation helper used by Gazebo."""
from pathlib import Path
import subprocess


def test_mode_switch_removes_stale_pd_and_effort_without_breaking_mixed_control(tmp_path):
    root = Path(__file__).resolve().parents[3]
    include = root/'src/quadruped_ros2_control/hardwares/gz_quadruped_hardware/include'
    source = tmp_path/'ownership.cpp'
    source.write_text(r'''
#include <cassert>
#include <string>
#include "gz_quadruped_hardware/command_ownership.hpp"
struct Joint {
  std::string name = "FR_hip_joint";
  double joint_position = .7, joint_velocity = .1;
  double joint_position_cmd = 1., joint_velocity_cmd = 0.;
  double joint_effort_cmd = 2., joint_kp_cmd = 130., joint_kd_cmd = 5.;
  gz_quadruped_hardware::CommandOwnership ownership;
};
int main() {
  Joint joint;
  joint.ownership.switch_mode(joint, {"position", "kp", "kd"}, {});
  assert(joint.joint_effort_cmd == 0.);
  joint.joint_position_cmd = 1.; joint.joint_kp_cmd = 130.; joint.joint_kd_cmd = 5.;
  joint.ownership.switch_mode(joint, {"effort"}, {"position", "kp", "kd"});
  assert(joint.joint_kp_cmd == 0. && joint.joint_kd_cmd == 0.);
  joint.joint_effort_cmd = 4.;
  joint.joint_kp_cmd = 999.; // Inactive stale storage must never contribute.
  assert(joint.ownership.effort(joint) == 4.);
  joint.ownership.switch_mode(joint, {"position", "kp", "kd"}, {"effort"});
  assert(joint.joint_effort_cmd == 0. && joint.joint_position_cmd == joint.joint_position);
  joint.joint_kp_cmd = 100.; joint.joint_position_cmd = .8; joint.joint_kd_cmd = 0.;
  assert(joint.ownership.effort(joint) > 9.9 && joint.ownership.effort(joint) < 10.1);
  joint.ownership.switch_mode(joint, {"effort", "velocity"}, {});
  joint.joint_effort_cmd = 2.;
  assert(joint.ownership.effort(joint) > 11.9); // Legacy mixed guide control.
  joint.ownership.switch_mode(joint, {}, {"effort", "position", "velocity", "kp", "kd"});
  assert(joint.ownership.effort(joint) == 0.);
  joint.ownership.switch_mode(joint, {"position"}, {}, 30., 2.);
  assert(joint.joint_kp_cmd == 30. && joint.joint_kd_cmd == 2.);
  joint.ownership.switch_mode(joint, {}, {"position"});
  assert(joint.ownership.effort(joint) == 0.);
  joint.ownership.switch_mode(joint, {"position"}, {}, 30., 2.);
  assert(joint.joint_kp_cmd == 30. && joint.joint_kd_cmd == 2.);
  joint.ownership.switch_mode(joint, {"position", "kp", "kd"}, {"position"}, 130., 5.);
  assert(joint.joint_position_cmd == joint.joint_position);
  assert(joint.joint_kp_cmd == 130. && joint.joint_kd_cmd == 5.);
  joint.joint_velocity = 0.;
  assert(joint.ownership.effort(joint) == 0.);
  joint.joint_position -= .01; // Safe measured hold until the RL output gate opens.
  assert(joint.ownership.effort(joint) > 1.29);
}
''')
    executable = tmp_path/'ownership'
    subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                    '-I', str(include), str(source), '-o', str(executable)], check=True)
    subprocess.run([str(executable)], check=True)
