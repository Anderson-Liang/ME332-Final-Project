"""Check packaged demo assets and launch wiring without starting Gazebo."""
import importlib.util
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters

PROJECT = Path(__file__).resolve().parents[3]
LAUNCH = PROJECT / 'src/me332_project/launch'
WORLDS = PROJECT / 'src/me332_nav/worlds'


def load_launch(name, *, package='me332_project', log_dir=None, **overrides):
    os.environ.setdefault('ROS_LOG_DIR', '/tmp/me332-standard-launch-test-log')
    path = PROJECT / 'src' / package / 'launch' / name
    assert path.is_file(), f'Packaged launch entry is missing: {path}'
    spec = importlib.util.spec_from_file_location(name.replace('.', '_'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if log_dir is not None:
        module.launch_config = SimpleNamespace(log_dir=str(log_dir))
    actions = module.generate_launch_description().entities
    context = LaunchContext()
    context.launch_configurations.update(overrides)
    for action in actions:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    return context, actions


def pilot_module():
    path = PROJECT / 'src/me332_project/me332_project/standard_maze_demo.py'
    assert path.is_file(), f'Packaged pilot is missing: {path}'
    spec = importlib.util.spec_from_file_location('standard_maze_demo_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_slow_but_advancing_standard_course_can_finish_after_255_wall_seconds():
    pilot = pilot_module()
    clock = pilot.RouteClock(0., pilot.parse_arguments([]).timeout)
    for second in range(341):
        assert clock.expired(second, .38 * second) is None
    assert clock.expired(341., 256.)


def test_stair_course_clock_still_stops_on_stalls_resets_and_explicit_wall_limit():
    pilot = pilot_module()
    assert pilot.RouteClock(0.).expired(95., None)
    clock = pilot.RouteClock(0.)
    assert clock.expired(12., 1.) is None
    assert clock.expired(18., 1.)
    clock = pilot.RouteClock(0.)
    assert clock.expired(2., 3.) is None
    assert clock.expired(3., 2.)
    clock = pilot.RouteClock(0., pilot.parse_arguments(['--timeout', '10']).timeout)
    assert clock.expired(8., 2.) is None
    assert clock.expired(10., 3.)


def test_slow_gazebo_does_not_alternate_motion_and_mux_timeouts():
    # Observed odometry period 34 ms at real-time factor 0.20. Skipping
    # every other sample leaves the hybrid mux without a command for 340 ms.
    clock = pilot_module().RouteClock(0.)
    issued = []
    for i in range(10):
        for offset in (0., .02, .05):
            now = .17*i + offset
            assert clock.expired(now, .034*i) is None
            if clock.take_sample():
                issued.append(now)
    assert len(issued) == 10
    assert max(b-a for a, b in zip(issued, issued[1:])) < .30
    assert not clock.take_sample()


def test_slow_gui_refreshes_commands_between_odometry_frames_but_not_on_a_stall():
    clock = pilot_module().RouteClock(0.)
    sent = []
    for i in range(5):
        for tick in range(20):
            now = i*.4 + tick*.02
            assert clock.expired(now, i*.034) is None
            if clock.take_sample() or clock.refresh_due(now):
                sent.append(now)
    assert max(b-a for a, b in zip(sent, sent[1:])) < .30
    assert not clock.refresh_due(2.3)


def test_final_approach_keeps_a_forward_stride_and_corrects_drift_on_the_goal_disc():
    from me332_nav.controller import Pose

    follower = pilot_module().goal_approach([(-6., -2.4), (-6., -6.)])
    assert not follower.step(Pose(-5.93, -2.419, -3.10)).done
    assert follower.step(Pose(-5.93, -2.419, -3.10)).angular > 0
    follower.step(Pose(-6., -2.4, -math.pi/2))
    # At this pose in Gazebo the old bearing-to-goal turn stopped forward
    # travel for several seconds while the rear feet caught the disc lip.
    command = follower.step(Pose(-5.911, -5.712, -1.53))
    assert .20 <= command.linear <= .50
    assert abs(command.angular) < .10
    assert command.lateral < 0.
    assert not follower.step(Pose(-6., -5.88, -math.pi/2)).done
    assert follower.step(Pose(-6., -5.96, -math.pi/2)).done
    assert not follower.step(Pose(-6., -5.88, -math.pi/2)).done


def test_isolated_demo_keeps_proven_staircase_and_places_three_colors_at_both_entrances():
    path = WORLDS / 'me332_steps_demo.sdf'
    assert path.is_file(), 'The colored isolated demo world has not been packaged'
    world = ET.parse(path).find('world')
    original = ET.parse(PROJECT / '标准迷宫仿真/楼梯隔离测试.sdf').find('world')
    for name in ('ground_plane', 'standard_maze_double_sided_stairs'):
        assert ET.tostring(world.find(f"model[@name='{name}']")) == ET.tostring(
            original.find(f"model[@name='{name}']"))
    treads = world.findall("model[@name='standard_maze_double_sided_stairs']/link")
    assert len(treads) == 5
    assert [float(t.find('collision/geometry/box/size').text.split()[2]) for t in treads] == [
        .1, .2, .3, .2, .1]
    for direction, edge in (('east', -2.885), ('west', -1.585)):
        models = [world.find(f"model[@name='me332_{color}_cube_{direction}']")
                  for color in ('red', 'green', 'blue')]
        assert all(model is not None for model in models)
        for color_index, model in enumerate(models):
            x, y, z, *_ = map(float, model.findtext('pose').split())
            assert x < edge if direction == 'east' else x > edge
            assert abs(y + 3.6) >= .70  # Outside the one-metre stair lane.
            assert z == .025
            rgb = list(map(float, model.findtext('link/visual/material/diffuse').split()))[:3]
            assert rgb[color_index] == max(rgb)
            assert model.findtext('link/collision/geometry/box/size') == '0.05 0.05 0.05'


def test_semantic_world_publishes_contacts_for_every_scene_object():
    model_names = (
        'start_red_ball', 'start_green_ball', 'start_blue_ball',
        'target_red_ball', 'target_green_cyl', 'target_blue_cube',
    )
    for world_path in (PROJECT / 'src/me332_nav/worlds/me332_standard_stairs.sdf',
                       PROJECT / '标准迷宫台阶仿真/标准迷宫台阶仿真.sdf'):
        world = ET.parse(world_path).getroot().find('world')
        assert any(plugin.get('filename') == 'gz-sim-contact-system'
                   for plugin in world.findall('plugin'))
        for model_name in model_names:
            sensor = world.find(f"model[@name='{model_name}']/link/sensor")
            assert sensor is not None and sensor.get('type') == 'contact'
            assert sensor.findtext('contact/topic') == f'/me332/contacts/{model_name}'
    launch = (PROJECT / 'src/me332_project/launch/hybrid_base.launch.py').read_text()
    for model_name in model_names:
        assert f'/me332/contacts/{model_name}@ros_gz_interfaces/msg/Contacts' in launch
    package = ET.parse(PROJECT / 'src/me332_project/package.xml').getroot()
    assert package.find("exec_depend[.='ros_gz_interfaces']") is not None


@pytest.mark.parametrize('color', ['red', 'green', 'blue'])
def test_staggered_pickup_routes_clear_the_actual_world_geometry(color):
    from me332_interaction.maze_semantics import pickup_dock
    from me332_interaction.standard_maze import (
        OBJECTS, POINTS, OBJECT_CLEARANCE_M, ROBOT_NAV_RADIUS_M,
        boxes, check_scene, dynamic_obstacles, safe_transport_route,
    )

    path = WORLDS / 'me332_standard_stairs.sdf'
    check_scene(path)
    world = ET.parse(path).find('world')
    blocks = [block for model in world.findall('model')
              if model.get('name') in (
                  'wall_simple', 'maze_walls', 'standard_maze_double_sided_stairs')
              for block in boxes(model)]
    objects = {
        model.get('name'): tuple(map(float, model.findtext('pose').split()[:3]))
        for model in world.findall('model') if model.get('name').startswith('target_')
    }
    selected = OBJECTS['east', color][0]
    dock = pickup_dock('east', color)[:2]
    for start, destination, held in (
        (POINTS['east'], dock, None),
        (dock, POINTS['east'], selected),
        (POINTS['east'], POINTS['turn'], selected),
    ):
        route = [start, *safe_transport_route(start, destination, objects, held)]
        obstacles = dynamic_obstacles(objects, held)
        for first, last in zip(route, route[1:]):
            count = max(1, math.ceil(math.dist(first, last) / .002))
            for index in range(count + 1):
                x, y = [a + (b - a) * index / count for a, b in zip(first, last)]
                for cx, cy, hw, hh, _height in blocks:
                    assert math.hypot(max(abs(x - cx) - hw, 0.),
                                      max(abs(y - cy) - hh, 0.)) > (
                                          ROBOT_NAV_RADIUS_M + OBJECT_CLEARANCE_M)
                for obstacle in obstacles:
                    assert math.hypot(x - obstacle.x, y - obstacle.y) >= (
                        ROBOT_NAV_RADIUS_M + OBJECT_CLEARANCE_M + obstacle.radius)


@pytest.mark.parametrize('course', ['isolated_east', 'isolated_west'])
def test_isolated_launch_uses_the_installed_demo_world_from_any_working_directory(course, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    context, actions = load_launch('stairs.launch.py', stair_course=course)
    assert context.launch_configurations['world'].endswith('/me332_nav/worlds/me332_steps_demo.sdf')
    simulation = next(action for action in actions if isinstance(action, IncludeLaunchDescription))
    forwarded = dict(simulation.launch_arguments)
    assert forwarded['world'].perform(context) == context.launch_configurations['world']
    assert forwarded['stair_controller'].perform(context) == 'rl'
    navigator = next(action for action in actions if isinstance(action, Node))
    parameters, = evaluate_parameters(context, navigator._Node__parameters)
    assert parameters['traverse_timeout'] == 50.0
    assert parameters['finish_recovery_timeout'] == 8.0


def test_long_stair_timeout_remains_unchanged():
    context, actions = load_launch('stairs.launch.py', stair_course='long')
    navigator = next(action for action in actions if isinstance(action, Node))
    parameters, = evaluate_parameters(context, navigator._Node__parameters)
    assert parameters['traverse_timeout'] == 300.0


def test_standard_demo_launch_forwards_configuration_without_a_shell(tmp_path):
    context, actions = load_launch('standard_maze_demo.launch.py', output=str(tmp_path / 'out'),
                                   gui='true', workspace_root=str(tmp_path))
    process = next(action for action in actions if isinstance(action, ExecuteProcess))
    description = process.process_description
    description.prepare(context, process)
    command = description.final_cmd
    assert command[1:3] == ['-m', 'me332_project.standard_maze_demo']
    assert command[command.index('--output') + 1] == str(tmp_path / 'out')
    assert command[command.index('--gui') + 1] == 'true'
    assert command[command.index('--workspace-root') + 1] == str(tmp_path)
    assert command[command.index('--swing-height') + 1] == '0.03'
    assert command[command.index('--goal-high-step') + 1] == 'true'
    assert command[command.index('--record') + 1] == 'false'
    assert process.shell is False


def test_standard_demo_command_uses_packaged_launch_and_world(tmp_path):
    module = pilot_module()
    args = module.parse_arguments(['--workspace-root', str(tmp_path), '--output', str(tmp_path / 'out'),
                                   '--gui', 'true'])
    command = module.build_launch_command(args, PROJECT / 'src/me332_nav', PROJECT / 'src/me332_go2')
    assert command[:4] == ['ros2', 'launch', 'me332_project', 'hybrid_base.launch.py']
    assert f'world:={WORLDS}/me332_standard_stairs.sdf' in command
    assert 'world_name:=standard_maze' in command
    assert 'swing_height:=0.03' in command
    assert 'goal_camera:=true' in command
    assert 'rl_entry_duration:=1.2' in command
    assert f'champ_profile:={tmp_path}/out/champ-speed-profile' in command
    assert 'gui:=true' in command
    assert not any(value.startswith('record_dir:=') for value in command)
    assert f'rl_root:={tmp_path}/.local/rl' in command
    assert f'rl_head:={PROJECT}/src/me332_go2/config/rl_residual.json' in command
    assert ET.tostring(ET.parse(WORLDS / 'me332_standard_stairs.sdf').getroot()) == ET.tostring(
        ET.parse(PROJECT / '标准迷宫台阶仿真/标准迷宫台阶仿真.sdf').getroot())


def test_stair_demo_can_keep_a_fixed_height_without_starting_the_camera(tmp_path):
    context, actions = load_launch('standard_maze_demo.launch.py', output=str(tmp_path),
                                   goal_high_step='false', swing_height='0.035')
    pilot = next(action for action in actions if isinstance(action, ExecuteProcess))
    pilot.process_description.prepare(context, pilot)
    module = pilot_module()
    args = module.parse_arguments(pilot.process_description.final_cmd[3:])
    command = module.build_launch_command(args, PROJECT / 'src/me332_nav', PROJECT / 'src/me332_go2')
    assert 'goal_camera:=false' in command
    assert 'swing_height:=0.035' in command


def standard_sample(crossing, clock, now, x, z, *, load=20., delayed=False, forefoot=.19):
    from me332_go2.stairs import JOINTS, LEGS, Point, Quaternion, inverse_leg

    def header(t):
        return SimpleNamespace(stamp=SimpleNamespace(sec=int(t), nanosec=round(t%1*1e9)))

    feet = [Point(forefoot, -.14, -.28), Point(forefoot, .14, -.28),
            Point(-.19, -.14, -.28), Point(-.19, .14, -.28)]
    joints = [v for i, foot in enumerate(feet) for v in inverse_leg(i, foot)]
    assert clock.expired(now, now) is None
    crossing.receive_joints(SimpleNamespace(header=header(now), name=JOINTS, position=joints))
    if delayed:
        assert not clock.take_sample(crossing)
    crossing.receive_loads(SimpleNamespace(header=header(now), joint_names=['foot_force'],
        interface_values=[SimpleNamespace(interface_names=[f'{leg}_foot_force' for leg in LEGS],
                                         values=[load]*4)]))
    assert clock.take_sample(crossing)
    assert not clock.take_sample(crossing)
    return crossing.update(now, Point(x, -3.60, z), Quaternion(0., 0., 1., 0.), 0., 0., True)


def test_standard_demo_uses_late_force_feedback_without_losing_stationary_window():
    module = pilot_module()
    clock, crossing = module.RouteClock(0.), module.standard_crossing()
    assert standard_sample(crossing, clock, 1., -1., .30).linear > 0.
    for tick in range(18):
        decision = standard_sample(crossing, clock, 1.1+.034*tick, -1.28, .30, delayed=tick>0)
        if tick < 17:
            assert decision.switch is None and decision.linear == 0.
    assert decision.switch == 'rl'


def test_standard_approach_walks_through_the_old_stop_and_eases_into_a_run_up():
    module = pilot_module()
    clock, crossing = module.RouteClock(0.), module.standard_crossing()
    # Stay in stride down the lane. The front foot is .635 m from the
    # riser at the old waypoint, then .305 m away just before braking.
    assert standard_sample(crossing, clock, .5, 0., .30).linear == pytest.approx(.50)
    cruise = standard_sample(crossing, clock, 1., -.76, .30)
    braking = standard_sample(crossing, clock, 2., -1.09, .30)
    assert .30 <= cruise.linear <= .32
    assert .12 <= braking.linear < cruise.linear
    stopped = standard_sample(crossing, clock, 2.2, -1.14, .30)
    assert stopped.linear == 0. and stopped.switch is None


def test_standard_stair_route_limits_champ_without_slowing_rl():
    module = pilot_module()
    assert module.STANDARD_ROUTE_ANGULAR_SPEED == pytest.approx(1.80)
    assert module.STANDARD_STAIR_SPEED == pytest.approx(.88)
    assert module.STANDARD_STANCE_DURATION == pytest.approx(.14)
    assert module.STANDARD_ROUTE_ACCELERATION == pytest.approx(2.0)
    assert module.STANDARD_ROUTE_ANGULAR_ACCELERATION == pytest.approx(4.0)
    assert module.STANDARD_APPROACH_TOLERANCE == pytest.approx(.14)
    assert module.STANDARD_DEPARTURE_TOLERANCE == pytest.approx(.16)
    assert module.STANDARD_STARTUP_SETTLE == pytest.approx(1.6)
    assert module.STANDARD_LANDING_SETTLE == pytest.approx(.25)
    crossing = module.standard_crossing()
    assert crossing.speed == pytest.approx(.88)
    straight = module.route_command(0., 0., 0., -3.6, -math.pi/2)
    assert straight[0] == pytest.approx(.50)
    assert straight[1:] == pytest.approx((0., 0.))
    turning = module.route_command(0., 0., 0., -3.6, 0.)
    assert turning[0] == 0.
    assert turning[2] == pytest.approx(-1.80)
    assert module.slew_route_command(0., 0., 2., 0., .034) == pytest.approx((.068, 0.))
    assert module.slew_route_command(1., .4, 2., 1.44, .5) == pytest.approx((1.2, .8))
    assert module.route_command(-3.486, -2.545, -3.49, -2.40, 1.769,
                                module.STANDARD_DEPARTURE_TOLERANCE) is None
    assert module.route_command(-3.486, -2.545, -3.49, -2.40, 1.769, .075) is not None
    assert module.route_command(0., -3.465, 0., -3.60, -math.pi/2,
                                module.STANDARD_APPROACH_TOLERANCE) is None
    assert module.route_command(0., -3.465, 0., -3.60, -math.pi/2, .075) is not None
    assert module.route_command(0., 0., 0., -.05, -math.pi/2, .075) is None


def test_standard_demo_speed_profile_limits_champ_without_changing_shared_config(tmp_path):
    import yaml

    module = pilot_module()
    source = PROJECT / 'src/me332_go2/config/champ'
    original_gait = (source / 'gait.yaml').read_bytes()
    original_tracking = (source / 'tracking.yaml').read_bytes()
    args = module.parse_arguments(['--workspace-root', str(PROJECT), '--output', str(tmp_path)])
    profile = module.prepare_champ_speed_profile(args)
    gait = yaml.safe_load((profile / 'gait.yaml').read_text())
    tracking = yaml.safe_load((profile / 'tracking.yaml').read_text())
    assert gait['max_linear_velocity_x'] == pytest.approx(.50)
    assert gait['max_angular_velocity_z'] == pytest.approx(1.80)
    assert gait['stance_duration'] == pytest.approx(.14)
    assert tracking['champ_straight_tracker']['ros__parameters']['max_longitudinal_speed'] == pytest.approx(.50)
    assert (source / 'gait.yaml').read_bytes() == original_gait
    assert (source / 'tracking.yaml').read_bytes() == original_tracking


@pytest.mark.parametrize('stop_x', [-1.28, -1.14])
def test_approach_foot_retraction_cannot_restart_champ_or_skip_measured_support(stop_x):
    module = pilot_module()
    clock, crossing = module.RouteClock(0.), module.standard_crossing()
    # Recorded stop / walk / stop occurred 68 ms apart as the leading
    # foot retracted. No new stride is safe once the brake has fired.
    stopped = standard_sample(crossing, clock, 1., stop_x, .30, load=0.)
    assert stopped.linear == 0. and stopped.switch is None
    for tick in range(10):
        d = standard_sample(crossing, clock, 1.068+.068*tick, stop_x, .30, load=0., forefoot=.15)
        assert d.linear == d.angular == d.lateral == 0. and d.switch is None
    for tick in range(7):
        d = standard_sample(crossing, clock, 1.75+.1*tick, stop_x, .30, forefoot=.15)
        assert d.linear == 0.
        if tick < 6:
            assert d.switch is None
    assert d.switch == 'rl'


def test_standard_demo_keeps_rl_moving_over_crest_and_requires_loaded_far_ground():
    module = pilot_module()
    clock, crossing = module.RouteClock(0.), module.standard_crossing()
    for tick in range(7):
        decision = standard_sample(crossing, clock, 1.+.1*tick, -1.28, .30)
    assert decision.switch == 'rl'
    crossing.switched('rl')
    for tick, (x, z) in enumerate([(-1.8, .4), (-2.22, .60), (-2.26, .60),
                                    (-2.48, .55), (-2.94, .38), (-3.24, .30)]):
        decision = standard_sample(crossing, clock, 2.+.1*tick, x, z)
        assert decision.switch is None and decision.linear > 0.
        assert crossing.traversal.mode == 'rl'
    for tick in range(8):
        decision = standard_sample(crossing, clock, 3.+.1*tick, -3.35, .30, load=0.)
        assert decision.switch is None and decision.linear == 0.
    for tick in range(7):
        decision = standard_sample(crossing, clock, 4.+.1*tick, -3.35, .30)
    assert decision.switch == 'champ'
    crossing.switched('champ')
    assert standard_sample(crossing, clock, 4.7, -3.35, .30).done
    assert crossing.traversal.transitions == ('champ->rl', 'rl->champ')


def test_grasp_verification_uses_flat_champ_base(tmp_path):
    from types import SimpleNamespace

    path = PROJECT / 'scripts/verify_grasp_task.py'
    spec = importlib.util.spec_from_file_location('verify_grasp_task_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    command = module.build_base_launch_command(SimpleNamespace(
        world=tmp_path / 'world.sdf', world_name='test_world', x=0.2, y=0.3, yaw=1.2,
    ))

    assert command[:4] == ['ros2', 'launch', 'me332_go2', 'base.launch.py']
    assert f'world:={(tmp_path / "world.sdf").resolve()}' in command
    assert 'stairs_mode:=false' in command
    assert 'stair_controller:=rl' not in command
    assert 'rl_rate_z:=imu_delta' not in command


def test_semantic_sim_launches_hybrid_base_for_level_routes(tmp_path, monkeypatch):
    from me332_project import semantic_sim_window

    commands = []
    monkeypatch.setattr(semantic_sim_window.subprocess, 'Popen',
                        lambda command, **kwargs: commands.append(command))
    semantic_sim_window.Simulation(PROJECT, tmp_path, False).start()
    assert commands[0][:4] == ['ros2', 'launch', 'me332_project', 'hybrid_base.launch.py']


def test_level_route_selects_champ_before_corridor_and_flat_motion(tmp_path, monkeypatch):
    from time import monotonic

    import rclpy

    from me332_interaction.standard_maze import POINTS
    from me332_project.semantic_robot import SCENE_OBJECT_MODELS, make_robot

    rclpy.init(args=[])
    robot = make_robot(tmp_path, hybrid_control=True)
    try:
        robot.pose = (0., 0., .32, 0., 0.)
        robot.pose_at = robot.observation_at = monotonic()
        robot.gait, robot.held = 'idle', 'empty'
        robot.objects = {name: (0., 0.) for name in SCENE_OBJECT_MODELS}
        events = []
        monkeypatch.setattr(robot.hybrid, 'set', lambda mode: events.append(('mode', mode)))
        monkeypatch.setattr(robot, 'guard', lambda: None)
        monkeypatch.setattr(robot, 'move', lambda points, yaw, **kw:
                            events.append(('move', points[-1])))
        robot.reserve(at_start=True)
        robot.run_plan([
            dict(action='move', via='corridor', to='east', waypoints=[POINTS['east']]),
            dict(action='move', via='flat', to='turn', waypoints=[POINTS['turn']]),
        ])
        assert robot.state['phase'] == 'completed'
        assert events == [('mode', 'champ'), ('move', POINTS['east']), ('move', POINTS['turn'])]
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


@pytest.mark.parametrize('entry', ['stairs.launch.py', 'speech_transport.launch.py'])
def test_stair_entries_include_arm_observations_once(entry):
    context, actions = load_launch(entry)

    def included_files(entities):
        for action in entities:
            if isinstance(action, IncludeLaunchDescription):
                source = action.launch_description_source
                child = source.get_launch_description(context)
                yield Path(source.location).name
                yield from included_files(child.entities)

    assert list(included_files(actions)).count('arm.launch.py') == 1


def test_speech_transport_only_offers_hybrid_rl_stair_mode():
    context, actions = load_launch('speech_transport.launch.py')
    argument = next(action for action in actions
                    if isinstance(action, DeclareLaunchArgument)
                    and action.name == 'stair_controller')
    assert context.launch_configurations['stair_controller'] == 'rl'
    assert argument.choices == ['rl']


def test_speech_transport_defaults_match_continuous_voice_trial():
    context, actions = load_launch('speech_transport.launch.py')
    configs = context.launch_configurations
    assert configs['rl_alpha'] == '0.65'
    assert configs['crossing_speed'] == '0.20'
    assert Path(configs['rl_head']).name == 'rl_residual.json'
    assert Path(configs['rl_head']).is_file()
    include = next(action for action in actions if isinstance(action, IncludeLaunchDescription))
    arguments = dict(include.launch_arguments)
    for name in ('rl_alpha', 'crossing_speed', 'rl_head'):
        assert arguments[name].perform(context) == configs[name]


def test_speech_transport_policy_arguments_can_be_overridden():
    overrides = {'rl_alpha': '1.0', 'crossing_speed': '0.12', 'rl_head': 'none'}
    context, actions = load_launch('speech_transport.launch.py', **overrides)
    include = next(action for action in actions if isinstance(action, IncludeLaunchDescription))
    arguments = dict(include.launch_arguments)
    for name, value in overrides.items():
        assert context.launch_configurations[name] == value
        assert arguments[name].perform(context) == value


@pytest.mark.parametrize('height', ['-0.1', '0', 'nan', 'inf', 'xyz'])
def test_standard_demo_rejects_invalid_swing_height_before_starting_processes(height):
    module = pilot_module()
    with pytest.raises(SystemExit):
        module.parse_arguments(['--swing-height', height])


def test_standard_demo_cleanup_stops_only_the_process_group_it_started():
    module = pilot_module()
    unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
    managed = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
    try:
        module.stop_simulation(managed)
        assert managed.poll() is not None
        assert unrelated.poll() is None
    finally:
        for process in (managed, unrelated):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=3)


def check_go2_camera(robot):
    from ament_index_python.packages import get_package_share_directory
    from me332_go2 import front_camera

    # Compare with the installed Go2 model, independent of our projection math.
    vendor = Path(get_package_share_directory('go2_description')) / 'xacro/gazebo.xacro'
    native = ET.parse(vendor).find(".//gazebo[@reference='front_camera']/sensor[@name='front_camera']")
    sensor, = robot.findall(".//sensor[@type='camera']")
    assert sensor is robot.find("./gazebo[@reference='front_camera']/sensor[@name='maze_rgb']")
    mount = robot.find("./joint[@name='camera_joint_front']/origin")
    assert tuple(map(float, mount.get('xyz').split())) == front_camera.OFFSET
    assert tuple(map(float, mount.get('rpy').split())) == (0., 0., 0.)
    assert sensor.find('pose') is None
    assert sensor.findtext('gz_frame_id') == sensor.findtext('camera/optical_frame_id') == 'front_camera'
    assert sensor.findtext('topic') == '/maze/camera'
    assert sensor.findtext('camera/camera_info_topic') == '/maze/camera_info'
    for tag in ('update_rate', 'camera/horizontal_fov', 'camera/image/width', 'camera/image/height',
                'camera/clip/near', 'camera/clip/far', 'camera/noise/mean', 'camera/noise/stddev'):
        assert float(sensor.findtext(tag)) == float(native.findtext(tag)), tag
    assert sensor.findtext('camera/noise/type') == native.findtext('camera/noise/type')


@pytest.mark.parametrize('options,camera', [({}, False), ({'goal_camera': 'true'}, True)])
def test_hybrid_base_defaults_prepare_exclusive_champ_and_rl_controllers_without_starting_gazebo(options, camera):
    from launch.actions import OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable
    from launch.events.process import ProcessExited
    from launch_ros.actions import Node
    from launch_ros.utilities import evaluate_parameters

    context, actions = load_launch('hybrid_base.launch.py',
                                   world=str(WORLDS / 'me332_standard_stairs.sdf'), **options)
    prepared = []
    for action in actions:
        if isinstance(action, OpaqueFunction):
            for entity in action.execute(context):
                if isinstance(entity, SetEnvironmentVariable):
                    entity.execute(context)
                else:
                    prepared.append(entity)
    champ = next(a for a in prepared if isinstance(a, Node) and a.node_executable.endswith('/quadruped_controller_node'))
    params, = evaluate_parameters(context, champ._Node__parameters)
    assert params['gait.swing_height'] == .03
    robot = ET.fromstring(params['urdf'])
    rgb = robot.find("./gazebo[@reference='front_camera']/sensor[@name='maze_rgb']")
    assert (rgb is not None) is camera
    bridge = next(a for a in prepared if isinstance(a, Node) and a.node_executable == 'parameter_bridge')
    bridge.process_description.prepare(context, bridge)
    assert ('/maze/camera@sensor_msgs/msg/Image[gz.msgs.Image' in bridge.process_description.final_cmd) is camera
    assert ('/maze/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo' in bridge.process_description.final_cmd) is camera
    if camera:
        from launch.logging import launch_config
        check_go2_camera(robot)
        world = ET.parse(Path(launch_config.log_dir) / 'champ-world.sdf').find('world')
        source = ET.parse(WORLDS / 'me332_standard_stairs.sdf').find('world')
        assert world.find("./plugin[@name='gz::sim::systems::Sensors']") is not None
        for tag in ('physics', "model[@name='goal_marker']", "model[@name='standard_maze_double_sided_stairs']"):
            assert ET.tostring(world.find(tag)) == ET.tostring(source.find(tag))
    spawn = next(a for a in prepared if isinstance(a, Node) and a.node_executable == 'create')
    handlers = [a.event_handler for a in prepared if isinstance(a, RegisterEventHandler)]
    spawned = ProcessExited(action=spawn, returncode=0, name='spawn', cmd=['spawn'], cwd=None, env=None, pid=123)
    controllers, = next(h for h in handlers if h.matches(spawned)).handle(spawned, context)
    controllers.process_description.prepare(context, controllers)
    command = controllers.process_description.final_cmd
    assert 'stair_leg_controller' in command
    assert 'rl_kp' in command and 'rl_kd' in command
    assert 'joint_group_effort_controller' in command
    assert '--inactive' in command
    controlled = ProcessExited(action=controllers, returncode=0, name='controllers', cmd=command,
                               cwd=None, env=None, pid=124)
    activate, = next(h for h in handlers if h.matches(controlled)).handle(controlled, context)
    activation = ProcessExited(action=activate, returncode=0, name='activation', cmd=['activate'],
                               cwd=None, env=None, pid=125)
    adapters = list(next(h for h in handlers if h.matches(activation)).handle(activation, context))
    assert len(adapters) == 2
    rl = next(a for a in adapters if not isinstance(a, Node))
    rl.process_description.prepare(context, rl)
    assert '/cmd_vel:=/hybrid/rl_cmd' in rl.process_description.final_cmd
    assert 'rl_hybrid_control:=true' in rl.process_description.final_cmd
    assert '/rl_kp/commands:=/hybrid/rl_kp' not in rl.process_description.final_cmd
    assert '/me332/base_stand:=/me332/hybrid/rl/base_stand' in rl.process_description.final_cmd


def test_hybrid_base_flat_mode_starts_only_flat_controllers_and_champ_adapter():
    from launch.actions import OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable
    from launch.events.process import ProcessExited
    from launch_ros.actions import Node

    context, actions = load_launch('hybrid_base.launch.py', stairs_mode='false',
                                   world=str(WORLDS / 'me332_standard_stairs.sdf'))
    prepared = []
    for action in actions:
        if isinstance(action, OpaqueFunction):
            for entity in action.execute(context):
                if isinstance(entity, SetEnvironmentVariable):
                    entity.execute(context)
                else:
                    prepared.append(entity)
    spawn = next(a for a in prepared if isinstance(a, Node) and a.node_executable == 'create')
    handlers = [a.event_handler for a in prepared if isinstance(a, RegisterEventHandler)]
    spawned = ProcessExited(action=spawn, returncode=0, name='spawn', cmd=['spawn'], cwd=None, env=None, pid=123)
    controllers, = next(h for h in handlers if h.matches(spawned)).handle(spawned, context)
    controllers.process_description.prepare(context, controllers)
    command = controllers.process_description.final_cmd
    assert 'joint_group_effort_controller' in command
    assert 'stair_leg_controller' not in command
    assert 'rl_kp' not in command and 'rl_kd' not in command
    assert '--inactive' in command
    controlled = ProcessExited(action=controllers, returncode=0, name='controllers', cmd=command,
                               cwd=None, env=None, pid=124)
    activate, = next(h for h in handlers if h.matches(controlled)).handle(controlled, context)
    activation = ProcessExited(action=activate, returncode=0, name='activation', cmd=['activate'],
                               cwd=None, env=None, pid=125)
    adapters = list(next(h for h in handlers if h.matches(activation)).handle(activation, context))
    assert len(adapters) == 1
    assert isinstance(adapters[0], Node)
    assert adapters[0].node_executable == 'champ_adapter'


def test_recording_is_opt_in_and_retains_the_selected_output_path(tmp_path):
    module = pilot_module()
    args = module.parse_arguments(['--output', str(tmp_path), '--record', 'true'])
    command = module.build_launch_command(args, PROJECT / 'src/me332_nav', PROJECT / 'src/me332_go2')
    assert f'record_dir:={tmp_path}/replay' in command


def test_environment_inherits_explicit_ros_domain_and_selects_a_private_default(tmp_path):
    module = pilot_module()
    args = module.parse_arguments(['--workspace-root', str(tmp_path)])
    explicit = module.run_environment(args, {'ROS_DOMAIN_ID': '167'}, active_domains={167, 198})
    assert explicit['ROS_DOMAIN_ID'] == '167'
    private = module.run_environment(args, {}, active_domains={221, 231})
    assert int(private['ROS_DOMAIN_ID']) in range(1, 233)
    assert int(private['ROS_DOMAIN_ID']) not in {221, 231}
    assert private['GZ_PARTITION'].startswith('me332_standard_maze_')


@pytest.mark.parametrize('record', ['false', 'true'])
def test_launch_argv_has_no_empty_values_and_is_accepted_by_ros2_parser(tmp_path, record):
    from ros2launch.api.api import parse_launch_arguments
    module = pilot_module()
    args = module.parse_arguments(['--output', str(tmp_path/'out with spaces'), '--record', record])
    command = module.build_launch_command(args, PROJECT / 'src/me332_nav', PROJECT / 'src/me332_go2')
    parsed = dict(parse_launch_arguments(command[4:]))
    assert all(name and value for name, value in parsed.items())
    assert parsed['gui'] == 'false'
    if record == 'true':
        assert parsed['record_dir'] == str(tmp_path/'out with spaces/replay')
    else:
        assert 'record_dir' not in parsed


def test_standard_launch_default_root_is_found_from_its_file_with_environment_and_explicit_overrides(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('ME332_WORKSPACE_ROOT', raising=False)
    context, _ = load_launch('standard_maze_demo.launch.py')
    assert context.launch_configurations['workspace_root'] == str(PROJECT)
    monkeypatch.setenv('ME332_WORKSPACE_ROOT', str(tmp_path/'environment'))
    context, _ = load_launch('standard_maze_demo.launch.py')
    assert context.launch_configurations['workspace_root'] == str(tmp_path/'environment')
    context, _ = load_launch('standard_maze_demo.launch.py', workspace_root=str(tmp_path/'explicit'))
    assert context.launch_configurations['workspace_root'] == str(tmp_path/'explicit')
    module = pilot_module()
    assert module.parse_arguments([]).workspace_root == tmp_path/'environment'


def test_finalization_keeps_process_cleanup_and_results_when_ros_publish_raises(tmp_path):
    import json
    from rclpy._rclpy_pybind11 import RCLError
    module = pilot_module()
    proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
    log = (tmp_path/'launch.log').open('w')

    def stopped_ros():
        raise RCLError('publisher context is invalid')

    def failed_destroy():
        raise RuntimeError('node already destroyed')

    try:
        module.finalize_run(tmp_path, 'interrupted', [], [], proc, log,
                            [stopped_ros], failed_destroy, lambda: None)
        assert proc.poll() is not None
        assert log.closed
        result = json.loads((tmp_path/'result.json').read_text())
        assert result['outcome'] == 'interrupted'
        assert result['samples'] == 0
        assert len(result['cleanup_errors']) == 2
        assert (tmp_path/'path.csv').read_text().startswith('sim,x,y,z')
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=3)
        log.close()


def test_main_writes_failure_result_if_process_creation_fails(tmp_path, monkeypatch):
    import json
    module = pilot_module()

    def failed_start(_args):
        return subprocess.Popen(['/missing-me332-executable'])

    monkeypatch.setattr(module, 'run', failed_start)
    assert module.main(['--output', str(tmp_path/'failure')]) == 1
    result = json.loads((tmp_path/'failure/result.json').read_text())
    assert result['outcome'].startswith('FileNotFoundError')
    assert result['samples'] == 0


@pytest.mark.parametrize('pilot_exit,expected_launch_exit', [(0, 0), (7, 1)])
def test_standard_launch_propagates_pilot_exit_through_real_launch_service(tmp_path, pilot_exit, expected_launch_exit):
    # A harmless process replaces only the external pilot, preserving its real event handler.
    path = LAUNCH/'standard_maze_demo.launch.py'
    script = '''import importlib.util, sys
from launch import LaunchDescription, LaunchService
from launch.actions import ExecuteProcess, RegisterEventHandler
spec=importlib.util.spec_from_file_location('standard_launch', sys.argv[1])
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
actions=module.generate_launch_description().entities
process=next(a for a in actions if isinstance(a, ExecuteProcess))
handler=next(a.event_handler for a in actions if isinstance(a, RegisterEventHandler))
replacement=ExecuteProcess(cmd=[sys.executable, '-c', 'raise SystemExit('+sys.argv[2]+')'])
# Replay the harmless child's exit through the launch file's registered event handler.
from launch.event_handlers import OnProcessExit
from launch.events.process import ProcessExited
def registered_exit(event, context):
 original=ProcessExited(action=process,returncode=event.returncode,name='pilot',
  cmd=['pilot'],cwd=None,env=None,pid=event.pid)
 return handler.handle(original,context)
service=LaunchService()
service.include_launch_description(LaunchDescription([
 RegisterEventHandler(OnProcessExit(target_action=replacement,on_exit=registered_exit)),replacement]))
sys.exit(service.run())
'''
    environment = dict(os.environ, ROS_LOG_DIR=str(tmp_path/'ros'))
    completed = subprocess.run([sys.executable, '-c', script, str(path), str(pilot_exit)],
                               env=environment, capture_output=True, text=True, timeout=15)
    assert completed.returncode == expected_launch_exit, completed.stdout+completed.stderr


def test_finalization_saves_results_and_destroys_ros_if_process_cleanup_raises(tmp_path, monkeypatch):
    import json
    module = pilot_module()
    proc = subprocess.Popen([sys.executable, '-c', 'pass'], start_new_session=True)
    proc.wait(timeout=3)

    def failed_cleanup(_process):
        raise RuntimeError('cleanup failure')

    monkeypatch.setattr(module, 'stop_simulation', failed_cleanup)
    module.finalize_run(tmp_path, 'failed', [], [], proc, None, [],
                        lambda: (tmp_path/'destroyed').write_text('yes'), lambda: None)
    assert (tmp_path/'destroyed').read_text() == 'yes'
    result = json.loads((tmp_path/'result.json').read_text())
    assert result['outcome'] == 'failed'
    assert any('cleanup failure' in error for error in result['cleanup_errors'])


@pytest.mark.parametrize('outcome,cleanup_fails,expected_exit', [
    ('reached_goal', True, 1), ('reached_goal', False, 0), ('timeout', False, 1),
])
def test_finalization_exit_status_requires_goal_and_successful_cleanup(tmp_path, monkeypatch,
                                                                      outcome, cleanup_fails, expected_exit):
    import json
    module = pilot_module()
    proc = subprocess.Popen([sys.executable, '-c', 'pass'], start_new_session=True)
    proc.wait(timeout=3)
    if cleanup_fails:
        def failed_cleanup(_process):
            raise RuntimeError('process group cleanup failed')
        monkeypatch.setattr(module, 'stop_simulation', failed_cleanup)
    status = module.finalize_run(tmp_path, outcome, [], [], proc, None, [], lambda: None, lambda: None)
    assert status == expected_exit
    result = json.loads((tmp_path/'result.json').read_text())
    assert result['outcome'] == outcome
    assert bool(result.get('cleanup_errors')) is cleanup_fails


@pytest.mark.parametrize('options,enabled', [
    ({}, True),
    ({'world': str(WORLDS/'me332_backtrack.sdf'), 'gui': 'true'}, True),
    ({'goal_high_step': 'false'}, False),
])
def test_standard_flat_links_camera_and_goal_gait(options, enabled):
    context, actions = load_launch('standard_flat.launch.py', **options)
    base = next(a for a in actions if isinstance(a, IncludeLaunchDescription))
    arguments = dict(base.launch_arguments)
    nav = next(a for a in actions if isinstance(a, Node) and a.node_executable == 'navigator')
    params, = evaluate_parameters(context, nav._Node__parameters)
    assert params.get('goal_high_step') is enabled
    assert arguments['online_maze'] == 'true'
    assert params['online_maze'] is True
    if 'world' in options:
        assert arguments['world'].perform(context) == options['world']
    assert 'standard_world' not in params and 'world' not in params
    assert not any('.sdf' in str(value) for value in params.values())
    mapper = next(a for a in actions if isinstance(a, ExecuteProcess) and not isinstance(a, Node))
    mapper.process_description.prepare(context, mapper)
    args = mapper.process_description.final_cmd
    assert args[1:3] == ['-m', 'me332_nav.maze_mapper']
    assert 'use_sim_time:=true' in args
    assert not any('.sdf' in arg for arg in args)
    assert params['dock_tolerance'] == .055
    assert params['settle_time'] == .8


def test_exploration_shuts_down_only_its_isolated_gazebo_recording():
    from launch.actions import EmitEvent, TimerAction

    source = PROJECT / 'src/me332_go2/launch/base.launch.py'
    spec = importlib.util.spec_from_file_location('base_lidar_launch', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    context = SimpleNamespace(is_shutdown=False, environment={})
    for shared in ('', 'lab', 'me332_vision_maze_shared'):
        context.environment['GZ_PARTITION'] = shared
        action, = module.finish_exploration(None, context)
        assert isinstance(action, EmitEvent)
    context.environment['GZ_PARTITION'] = 'me332_vision_maze_2042'
    stop, fallback = module.finish_exploration(None, context)
    assert isinstance(stop, ExecuteProcess) and isinstance(fallback, TimerAction)
    runtime = LaunchContext()
    stop.process_description.prepare(runtime, stop)
    assert {'gz', '/server_control', 'stop: true'} <= set(stop.process_description.final_cmd)
    context.is_shutdown = True
    assert module.finish_exploration(None, context) == []


@pytest.mark.parametrize('mode,gui,display', [
    ('online', True, ':1'), ('online', False, ':1'), ('online', False, ''),
    ('explore', False, ''), ('explore', False, ':1'), ('off', True, ':1'),
])
def test_flat_gui_rviz_uses_the_live_lidar_without_changing_world_physics(
        tmp_path, monkeypatch, mode, gui, display):
    from launch.actions import OpaqueFunction, SetEnvironmentVariable
    import yaml

    monkeypatch.setenv('DISPLAY', display)
    source = PROJECT / '标准迷宫仿真/标准迷宫仿真.sdf'
    enabled = mode != 'off'
    context, actions = load_launch('base.launch.py', package='me332_go2', log_dir=tmp_path, world=str(source),
                                   world_name='standard_maze_flat', x='0', y='0', gui=str(gui).lower(),
                                   online_maze=str(mode == 'online').lower(),
                                   maze_explore_dir=str(tmp_path) if mode == 'explore' else '')
    nodes = {}
    for action in actions:
        if isinstance(action, OpaqueFunction):
            for entity in action.execute(context):
                if isinstance(entity, SetEnvironmentVariable):
                    entity.execute(context)
                if isinstance(entity, IncludeLaunchDescription):
                    gz_args = dict(entity.launch_arguments)['gz_args']
                if isinstance(entity, Node):
                    nodes[entity.node_executable] = entity
    params, = evaluate_parameters(context, nodes['robot_state_publisher']._Node__parameters)
    robot = ET.fromstring(params['robot_description'])
    lidar = robot.find("./gazebo[@reference='lidar']/sensor[@type='gpu_lidar']")
    assert (lidar is not None) is enabled
    assert (robot.find(".//sensor[@name='maze_rgb']") is not None) is enabled
    bridge = nodes['parameter_bridge']
    bridge.process_description.prepare(context, bridge)
    args = bridge.process_description.final_cmd
    assert ('/scan/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked' in args) is enabled
    assert not any(arg.startswith('/scan@') for arg in args)
    assert ('/maze/camera@sensor_msgs/msg/Image[gz.msgs.Image' in args) is enabled
    assert ('/maze/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo' in args) is enabled
    assert ('rviz2' in nodes) is (gui and mode == 'online')
    if enabled:
        from me332_go2.front_lidar import OFFSET, RPY
        check_go2_camera(robot)
        joint = robot.find("./joint[@name='lidar_joint'][@type='fixed']")
        assert joint.find('parent').get('link') == 'trunk'
        assert joint.find('child').get('link') == lidar.findtext('gz_frame_id') == 'lidar'
        assert tuple(map(float, joint.find('origin').get('xyz').split())) == OFFSET
        assert tuple(map(float, joint.find('origin').get('rpy').split())) == RPY
        assert lidar.get('name') == 'L1_lidar' and lidar.find('pose') is None
        assert len(robot.findall(".//sensor[@type='gpu_lidar']")) == 1
        assert robot.find("link[@name='me332_lidar']") is None
        assert lidar.findtext('topic') == '/scan'
        assert lidar.findtext('update_rate') == '10'
        for axis, values in [('horizontal', (640, 1.396263, 4.8869)),
                             ('vertical', (16, -.261799, .261799))]:
            scan = lidar.find('lidar/scan/'+axis)
            assert tuple(float(scan.findtext(k)) for k in ('samples', 'min_angle', 'max_angle')) == values
        assert tuple(float(lidar.findtext('lidar/range/'+k)) for k in ('min', 'max', 'resolution')) == (.05, 10., .01)
        generated = ET.parse(tmp_path / 'champ-world.sdf').find('world')
        assert generated.findtext("plugin[@name='gz::sim::systems::Sensors']/render_engine") == 'ogre2'
        assert '--render-engine-server ogre ' not in gz_args + ' '
        assert ('--headless-rendering' in gz_args) is (not gui and not display)
        if gui:
            assert '--render-engine-gui ogre ' in gz_args
        original = ET.parse(source).find('world')
        for tag in ('physics', "model[@name='goal_marker']", "model[@name='maze_walls']"):
            assert ET.tostring(generated.find(tag)) == ET.tostring(original.find(tag))
        assert generated.find("model[@name='standard_maze_double_sided_stairs']") is None
    if mode == 'online' and gui:
        viewer = nodes['rviz2']
        params, = evaluate_parameters(context, viewer._Node__parameters)
        assert params['use_sim_time'] is True
        viewer.process_description.prepare(context, viewer)
        cmd = viewer.process_description.final_cmd
        config = yaml.safe_load(Path(cmd[cmd.index('-d') + 1]).read_text())['Visualization Manager']
        assert config['Global Options']['Fixed Frame'] == 'odom'
        displays = {d['Class']: d for d in config['Displays'] if d['Enabled']}
        assert displays['rviz_default_plugins/LaserScan']['Topic']['Value'] == '/scan'
        assert displays['rviz_default_plugins/PointCloud2']['Topic']['Value'] == '/scan/points'
        maps = {d['Topic']['Value']: d for d in config['Displays']
                if d['Enabled'] and d['Class'] == 'rviz_default_plugins/Map'}
        assert maps['/map']['Color Scheme'] == 'map' and maps['/map']['Draw Behind']
        assert maps['/maze/costmap']['Color Scheme'] == 'costmap'
        assert not maps['/maze/costmap']['Draw Behind']
        assert 0 < maps['/maze/costmap']['Alpha'] < 1
        for layer in maps.values():
            assert layer['Topic']['Durability Policy'] == 'Transient Local'
        assert displays['rviz_default_plugins/Marker']['Topic']['Value'] == '/maze/rays'
        assert displays['rviz_default_plugins/Path']['Topic']['Value'] == '/plan'
        assert displays['rviz_default_plugins/RobotModel']['Description Topic']['Value'] == '/robot_description'
