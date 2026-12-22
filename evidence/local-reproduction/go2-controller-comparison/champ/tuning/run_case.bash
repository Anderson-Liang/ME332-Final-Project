#!/usr/bin/env bash
set -eo pipefail
champ_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
project_root="$(cd -- "$champ_root/../../../.." && pwd)"
profile="$1"
output="$2"
case_name="$3"
domain="$4"
controller_overlay="${5:-upstream}"
straight_profile="${6:-none}"
source "$project_root/scripts/use_workspace.bash"
source "$champ_root/install/local_setup.bash"
if [[ "$controller_overlay" != upstream ]]; then
  source "$controller_overlay/local_setup.bash"
fi
export ROS_DOMAIN_ID="$domain" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_IP=127.0.0.1 GZ_PARTITION="me332_champ_tune_${domain}_$$"
mkdir -p "$output"
args=(--output "$output" --controller-variant environment)
if [[ "$profile" != upstream ]]; then
  args+=(--gait-profile "$profile")
fi
if [[ "$straight_profile" != none ]]; then
  args+=(--straight-profile "$straight_profile")
fi
python3 -Bu "$champ_root/run_probe.py" "${args[@]}" "$case_name"
