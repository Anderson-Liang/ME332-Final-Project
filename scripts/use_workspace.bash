# Source this file from Bash to load the project in a new terminal.
me332_workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
me332_system_prefix="${ME332_ROS_PREFIX:-/opt/ros/jazzy}"
source "$me332_system_prefix/setup.bash"

me332_deps="$me332_workspace/.preflight/root"
me332_ros="$me332_deps/opt/ros/jazzy"
me332_fallback_needed=0
for me332_package in gz_ros2_control imu_sensor_broadcaster; do
  case "$me332_package" in
    gz_ros2_control)
      me332_library=libgz_ros2_control-system.so
      me332_plugin_resource=gz_ros2_control__pluginlib__plugin
      ;;
    imu_sensor_broadcaster)
      me332_library=libimu_sensor_broadcaster.so
      me332_plugin_resource=controller_interface__pluginlib__plugin
      ;;
  esac
  me332_plugin_file="$me332_plugin_resource/$me332_package"
  if [[ ! -r "$me332_system_prefix/share/$me332_package/package.xml" \
     || ! -r "$me332_system_prefix/lib/$me332_library" \
     || ! -r "$me332_system_prefix/share/ament_index/resource_index/$me332_plugin_file" ]]; then
    if [[ ! -r "$me332_ros/share/$me332_package/package.xml" \
       || ! -r "$me332_ros/lib/$me332_library" \
       || ! -r "$me332_ros/share/ament_index/resource_index/$me332_plugin_file" ]]; then
      printf >&2 'Required ROS package %s is incomplete in %s and the project fallback. See README.md.\n' "$me332_package" "$me332_system_prefix"
      unset me332_workspace me332_package me332_deps me332_ros me332_library me332_plugin_resource me332_plugin_file me332_system_prefix me332_fallback_needed
      return 1
    fi
    me332_fallback_needed=1
  fi
done

if ((me332_fallback_needed)); then
  export AMENT_PREFIX_PATH="$me332_ros:${AMENT_PREFIX_PATH:-}"
  export CMAKE_PREFIX_PATH="$me332_ros:${CMAKE_PREFIX_PATH:-}"
  export LD_LIBRARY_PATH="$me332_ros/lib:$me332_deps/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="$me332_deps/usr/lib/python3/dist-packages:$me332_ros/lib/python3.12/site-packages:$me332_ros/local/lib/python3.12/dist-packages:${PYTHONPATH:-}"
  export GZ_SIM_SYSTEM_PLUGIN_PATH="$me332_ros/lib:${GZ_SIM_SYSTEM_PLUGIN_PATH:-}"
fi

source "$me332_workspace/install/local_setup.bash"
for me332_package in gz_ros2_control imu_sensor_broadcaster; do
  if ! ros2 pkg prefix "$me332_package" >/dev/null 2>&1; then
    printf >&2 'ROS package %s is not resolvable after loading the project environment.\n' "$me332_package"
    unset me332_workspace me332_package me332_deps me332_ros me332_library me332_plugin_resource me332_plugin_file me332_system_prefix me332_fallback_needed
    return 1
  fi
done
export ME332_CHAMP_ROOT="${ME332_CHAMP_ROOT:-$me332_workspace/evidence/local-reproduction/go2-controller-comparison/champ}"
export ME332_RL_ROOT="${ME332_RL_ROOT:-$me332_workspace/.local/rl}"
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
export ME332_WORKSPACE_ENV_LOADED="$me332_workspace"
unset me332_workspace me332_package me332_deps me332_ros me332_library me332_plugin_resource me332_plugin_file me332_system_prefix me332_fallback_needed
