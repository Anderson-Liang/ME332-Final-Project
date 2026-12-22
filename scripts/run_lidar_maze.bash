#!/usr/bin/env bash
# Flat standard maze: simulated lidar + RGB camera, no prior path or goal coordinates.
set -e
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
source scripts/use_workspace.bash
out="$(realpath -m "${1:-$PWD/.local/lidar-maze/$(date +%Y%m%d-%H%M%S)}")"
test ! -e "$out" || { echo "Evidence directory already exists: $out"; exit 2; }
mkdir -p "$out"
export GZ_PARTITION="me332_vision_maze_$$" GZ_IP=127.0.0.1 ROS_DOMAIN_ID="${MAZE_ROS_DOMAIN:-226}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
# Use the same Go2 L1 GPU lidar and OGRE 2 sensor renderer as standard_flat.
export LP_NUM_THREADS="${LP_NUM_THREADS:-4}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export ROS_LOG_DIR="$out/ros"
# ros_gz_sim may terminate its shell while the rendering server keeps running.
# This partition belongs solely to the current invocation.
stop_maze_server() {
  gz service -s /server_control --reqtype gz.msgs.ServerControl --reptype gz.msgs.Boolean \
    --timeout 2000 --req 'stop: true' >/dev/null 2>&1 || true
}
trap stop_maze_server EXIT
timeout -s INT "${MAZE_WALL_TIMEOUT:-1500}" nice -n 7 ros2 launch me332_go2 base.launch.py \
  world:="$PWD/标准迷宫仿真/标准迷宫仿真.sdf" world_name:=standard_maze_flat x:=0 y:=0 yaw:=0 \
  maze_explore_dir:="$out" record_dir:="$out/replay" 2>&1 | tee "$out/launch.log"
exit "${PIPESTATUS[0]}"
