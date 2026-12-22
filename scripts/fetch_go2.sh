#!/usr/bin/env bash
set -euo pipefail

source_path="${BASH_SOURCE[0]}"
if [[ "$source_path" != /* ]]; then
  source_path="$PWD/$source_path"
fi
workspace="$(cd -- "${source_path%/*}/.." && pwd)"
checkout="$workspace/src/quadruped_ros2_control"
patches="$workspace/src/me332_go2/patches"
revision=5434c5810d1a7fe223bcfd04550e9d3bfdd4b458
remote=https://github.com/legubiao/quadruped_ros2_control.git

if [[ ! -d "$checkout/.git" ]]; then
  git init --quiet "$checkout"
  git -C "$checkout" remote add origin "$remote"
fi

if ! git -C "$checkout" cat-file -e "$revision^{commit}" 2>/dev/null; then
  git -C "$checkout" fetch --depth=1 --filter=blob:none origin "$revision"
fi
if [[ "$(git -C "$checkout" rev-parse --verify HEAD 2>/dev/null || true)" != "$revision" ]]; then
  git -C "$checkout" sparse-checkout init --cone
  git -C "$checkout" sparse-checkout set commands/control_input_msgs \
    controllers/unitree_guide_controller descriptions/unitree/go2_description \
    hardwares/gz_quadruped_hardware libraries/controller_common LICENSES
  git -C "$checkout" checkout --detach "$revision"
fi

# Motor and ownership patches extend the same simulation code. A later layer
# can change context used to detect an earlier layer's reverse application.
patches_to_apply=()
if git -C "$checkout" apply --reverse --check "$patches/go2-hybrid-ownership.patch" 2>/dev/null; then
  printf 'Go2 motor and ownership layers are already applied\n'
  patches_to_apply+=("$patches/go2-gait-clock.patch")
else
  if ! git -C "$checkout" apply --reverse --check "$patches/go2-rl-motor.patch" 2>/dev/null; then
    patches_to_apply+=("$patches/go2-simulation.patch")
  fi
  patches_to_apply+=("$patches/go2-gait-clock.patch" "$patches/go2-rl-motor.patch"
                    "$patches/go2-hybrid-ownership.patch")
fi
for patch in "${patches_to_apply[@]}"; do
  if git -C "$checkout" apply --reverse --check "$patch" >/dev/null 2>&1; then
    printf '%s is already applied\n' "${patch##*/}"
  else
    git -C "$checkout" apply --check "$patch"
    git -C "$checkout" apply "$patch"
    printf '%s applied\n' "${patch##*/}"
  fi
done
printf 'Go2 source %s available at %s\n' "$revision" "$checkout"
