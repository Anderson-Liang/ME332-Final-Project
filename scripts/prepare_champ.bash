#!/usr/bin/env bash
# Restore the pinned Gazebo CHAMP dependencies for a new project checkout.
set -eo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
champ="$project/evidence/local-reproduction/go2-controller-comparison/champ"
per_foot="$champ/tuning/reverse-stop-per-foot"
patch="$project/src/me332_go2/patches/champ-per-foot.patch"
runtime_patch="$project/src/me332_go2/patches/champ-runtime-gait.patch"
source_stamp="$per_foot/runtime/champ_base/share/me332/champ-source.sha256"
revision=55ff151632a0220bf3ae0c0772392615d86da7a8
mkdir -p "$champ"
if [[ ! -d "$champ/upstream/.git" ]]; then
    git clone --no-checkout https://github.com/khaledgabr77/unitree_go2_ros2.git "$champ/upstream"
    git -C "$champ/upstream" checkout --detach "$revision"
fi
if [[ "$(git -C "$champ/upstream" rev-parse HEAD)" != "$revision" ]] ||
   ! git -C "$champ/upstream" diff --quiet HEAD -- champ champ_msgs champ_base unitree_go2_sim/config; then
    echo "Expected clean CHAMP sources at revision $revision in $champ/upstream" >&2
    exit 1
fi

# Tie the binary cache to both tracked patches, including runtime gait updates.
source_fingerprint="$( { printf '%s\n' "$revision"; cat "$patch" "$runtime_patch"; } | sha256sum | cut -d ' ' -f 1)"

# Prefer the exact binaries from the scored local release when they are available.
if [[ -f "$champ/install/local_setup.bash" && -f "$source_stamp" ]] &&
    [[ "$(cat "$source_stamp")" == "$source_fingerprint" ]] &&
    (cd "$per_foot" && sha256sum -c --quiet "$project/src/me332_go2/config/champ/release-binaries.sha256") 2>/dev/null; then
    exit 0
fi

source /opt/ros/jazzy/setup.bash
work="$champ/build-project"
mkdir -p "$work"
# Recreate generated controller sources from the pinned tree for every rebuild.
# Retain an earlier generated tree if its contents differ, so local experiments survive.
prepared="$(mktemp -d "$work/prepared.XXXXXX")"
trap 'rm -rf -- "$prepared"' EXIT
cp -a "$champ/upstream/champ_base" "$prepared/champ_base"
(cd "$prepared/champ_base" && patch --quiet --batch --forward -p1 < "$patch")
(cd "$prepared/champ_base" && patch --quiet --batch --forward -p1 < "$runtime_patch")
if [[ -d "$work/champ_base" ]] && ! diff -qr "$work/champ_base" "$prepared/champ_base" >/dev/null; then
    previous="$(mktemp -d "$work/previous.XXXXXX")"
    mv "$work/champ_base" "$previous/champ_base"
    echo "Preserved previous generated CHAMP sources in $previous/champ_base"
fi
if [[ ! -d "$work/champ_base" ]]; then
    mv "$prepared/champ_base" "$work/champ_base"
fi
(cd "$work" && colcon build --base-paths "$champ/upstream/champ" "$champ/upstream/champ_msgs" \
    --build-base "$work/common" --install-base "$champ/install" \
    --executor sequential --cmake-args -DBUILD_TESTING=OFF)
source "$champ/install/local_setup.bash"
(cd "$work" && colcon build --base-paths "$work/champ_base" --build-base "$work/controller" \
    --install-base "$per_foot/runtime" --executor sequential --cmake-args -DBUILD_TESTING=OFF)
cmake -S "$per_foot/observer" -B "$per_foot/observer/build" -DBUILD_TESTING=OFF
cmake --build "$per_foot/observer/build" --target me332_foot_support_observer

mkdir -p "$(dirname "$source_stamp")"
printf '%s\n' "$source_fingerprint" > "$source_stamp"
