# Source this file from Bash to load the project in a new terminal.
me332_workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash

if [[ ! -r /opt/ros/jazzy/share/gz_ros2_control/package.xml ]]; then
  me332_deps="$me332_workspace/.preflight/root"
  me332_ros="$me332_deps/opt/ros/jazzy"
  if [[ ! -r "$me332_ros/share/gz_ros2_control/package.xml" ]]; then
    printf >&2 'Gazebo controller packages are missing. See README.md.\n'
    return 1
  fi
  export AMENT_PREFIX_PATH="$me332_ros:${AMENT_PREFIX_PATH:-}"
  export LD_LIBRARY_PATH="$me332_ros/lib:$me332_deps/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="$me332_deps/usr/lib/python3/dist-packages:$me332_ros/lib/python3.12/site-packages:$me332_ros/local/lib/python3.12/dist-packages:${PYTHONPATH:-}"
  export GZ_SIM_SYSTEM_PLUGIN_PATH="$me332_ros/lib:${GZ_SIM_SYSTEM_PLUGIN_PATH:-}"
  unset me332_deps me332_ros
fi

source "$me332_workspace/install/local_setup.bash"
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
unset me332_workspace
