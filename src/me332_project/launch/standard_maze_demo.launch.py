"""Run the known-route, empty-load standard stair-maze demonstration."""
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution

from me332_project.standard_maze_demo import STANDARD_SWING_HEIGHT, default_workspace_root


def pilot_exited(event, _context):
    if event.returncode != 0:
        raise RuntimeError(f'Standard stair-maze pilot exited with code {event.returncode}')
    return [EmitEvent(event=Shutdown(reason='Standard stair-maze pilot finished'))]


def generate_launch_description():
    root = LaunchConfiguration('workspace_root')
    pilot = ExecuteProcess(
        cmd=[sys.executable, '-m', 'me332_project.standard_maze_demo',
             '--output', LaunchConfiguration('output'),
             '--gui', LaunchConfiguration('gui'), '--workspace-root', root,
             '--swing-height', LaunchConfiguration('swing_height'),
             '--goal-high-step', LaunchConfiguration('goal_high_step'),
             '--record', LaunchConfiguration('record')],
        cwd=root, output='screen',
    )
    return LaunchDescription([
        DeclareLaunchArgument('workspace_root', default_value=str(default_workspace_root()),
            description='Project root containing .local/rl and prepared CHAMP dependencies'),
        DeclareLaunchArgument('output', default_value=PathJoinSubstitution([
            root, 'outputs', 'standard-maze-demo'])),
        DeclareLaunchArgument('gui', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('swing_height', default_value=str(STANDARD_SWING_HEIGHT)),
        DeclareLaunchArgument('goal_high_step', default_value='true', choices=['true', 'false'],
                              description='Raise the CHAMP stride near the detected goal disc'),
        DeclareLaunchArgument('record', default_value='false', choices=['true', 'false'],
                              description='Opt in to Gazebo state recording when disk space permits'),
        RegisterEventHandler(OnProcessExit(target_action=pilot, on_exit=pilot_exited)),
        pilot,
    ])
