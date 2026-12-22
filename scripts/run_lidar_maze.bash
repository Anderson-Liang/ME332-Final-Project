#!/usr/bin/env bash
# Flat standard maze: simulated lidar + RGB camera, no prior path or goal coordinates.
set -e
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
source scripts/use_workspace.bash
out="$(realpath -m "${1:-$PWD/.local/lidar-maze/$(date +%Y%m%d-%H%M%S)}")"
test ! -e "$out" || { echo "Evidence directory already exists: $out"; exit 2; }
build="$PWD/.local/maze-physics-lidar"
plugin="${ME332_MAZE_LIDAR_PLUGIN:-$build/libme332_physics_lidar.so}"
if [[ ! -r "$plugin" ]]; then
  cmake -S src/me332_go2/gz_lidar -B "$build"
  cmake --build "$build" --parallel 2
fi
mkdir -p "$out"
export GZ_PARTITION="me332_vision_maze_$$" GZ_IP=127.0.0.1 ROS_DOMAIN_ID="${MAZE_ROS_DOMAIN:-226}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
# OGRE camera uses the active X display, even though the Gazebo GUI stays closed.
export QT_QPA_PLATFORM=xcb MESA_LOADER_DRIVER_OVERRIDE=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LP_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export ROS_LOG_DIR="$out/ros"
timeout -s INT "${MAZE_WALL_TIMEOUT:-400}" nice -n 7 ros2 launch me332_go2 base.launch.py \
  world:="$PWD/标准迷宫仿真/标准迷宫仿真.sdf" world_name:=standard_maze_flat x:=0 y:=0 yaw:=0 \
  maze_lidar_plugin:="$plugin" maze_explore_dir:="$out" record_dir:="$out/replay" 2>&1 | tee "$out/launch.log"
exit "${PIPESTATUS[0]}"
