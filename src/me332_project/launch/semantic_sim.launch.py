"""Launch the isolated, confirmed-plan standard-maze simulator window."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def _launch(context):
    workspace = Path(LaunchConfiguration('workspace_root').perform(context)).expanduser().resolve()
    python = workspace / '.venv-perception/bin/python'
    if not python.is_file():
        raise FileNotFoundError(f'找不到项目感知虚拟环境：{python}')
    return [ExecuteProcess(
        cmd=[str(python), '-m', 'me332_project.semantic_sim_window',
             '--workspace-root', str(workspace),
             '--port', LaunchConfiguration('port').perform(context),
             '--model-port', LaunchConfiguration('model_port').perform(context),
             '--output', LaunchConfiguration('output').perform(context),
             *(('--shared-controls',) if LaunchConfiguration('use_control_arbiter').perform(context).lower()
               in ('true', '1') else ()),
             *(('--gui',) if LaunchConfiguration('gui').perform(context).lower() in ('true', '1') else ())],
        cwd=str(workspace),
        additional_env={
            'ROS_DOMAIN_ID': LaunchConfiguration('ros_domain_id').perform(context),
            'GZ_PARTITION': LaunchConfiguration('gz_partition').perform(context),
            'GZ_IP': '127.0.0.1',
            'ROS_AUTOMATIC_DISCOVERY_RANGE': 'LOCALHOST',
            'ROS_LOG_DIR': str(Path(LaunchConfiguration('output').perform(context)).expanduser().resolve() / 'ros'),
        },
        # The window stops two private launch groups after pausing the scene.
        sigterm_timeout='35', output='screen',
    )]


def generate_launch_description():
    project = next((path for path in Path(__file__).resolve().parents
                    if (path / 'src/me332_interaction/package.xml').is_file()), Path.cwd())
    return LaunchDescription([
        DeclareLaunchArgument('workspace_root', default_value=str(project)),
        DeclareLaunchArgument('port', default_value='18765'),
        DeclareLaunchArgument('model_port', default_value='18766'),
        DeclareLaunchArgument('output', default_value=str(project / 'outputs/semantic_sim_20261214')),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('use_control_arbiter', default_value='false'),
        DeclareLaunchArgument('ros_domain_id', default_value='186'),
        DeclareLaunchArgument('gz_partition', default_value='me332_qwen_sim_20261214'),
        OpaqueFunction(function=_launch),
    ])
