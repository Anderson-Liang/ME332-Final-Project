#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /etc/os-release
if [[ "$ID" != ubuntu || "$VERSION_ID" != 24.04 ]]; then
  printf >&2 'This workspace targets Ubuntu 24.04 and ROS 2 Jazzy.\n'
  exit 2
fi
if [[ ! -r /opt/ros/jazzy/setup.bash ]]; then
  printf >&2 'Install ROS 2 Jazzy first. See the workspace README.\n'
  exit 2
fi
source /opt/ros/jazzy/setup.bash
bash scripts/fetch_go2.sh
if [[ ! -r /etc/ros/rosdep/sources.list.d/20-default.list ]]; then
  sudo rosdep init
fi
rosdep update --rosdistro jazzy
rosdep install --from-paths src --ignore-src --rosdistro jazzy -y
bash scripts/prepare_champ.bash
colcon build --base-paths src --symlink-install --executor sequential
