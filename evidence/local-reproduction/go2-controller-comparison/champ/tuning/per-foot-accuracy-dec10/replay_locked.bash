#!/usr/bin/env bash
# Replay the pre-promotion validation without changing the project's active launchers.
set -euo pipefail

stage="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(git -C "$stage" rev-parse --show-toplevel)"
relative_champ=evidence/local-reproduction/go2-controller-comparison/champ
champ="$repo/$relative_champ"
revision=1cc7895ab1230f7f05742a0fb2e7c55e3ad39d32
mirror="$(mktemp -d)"
trap 'rm -rf -- "$mirror"' EXIT
frozen="$mirror/$relative_champ"
frozen_stage="$frozen/tuning/per-foot-accuracy-dec10"
mkdir -p "$frozen_stage/profiles" "$frozen_stage/locked-a" "$frozen/tuning/precision-tracking" "$mirror/scripts"

# Restore the executable entrypoints at their original relative paths. Share the
# installed ROS overlay, Gazebo assets and locked profiles without copying recordings.
for file in scripts/use_workspace.bash "$relative_champ"/{champ_test.launch.py,run_probe.py} \
    "$relative_champ/tuning/precision-tracking/run_trial.bash" \
    "$relative_champ/tuning/per-foot-accuracy-dec10"/{profiles/swing018.yaml,run_calibrated.bash,locked-a/{tracking.yaml,source.sha256,validate.bash}}; do
    git -C "$repo" show "$revision:$file" > "$mirror/$file"
done
ln -s "$repo/install" "$mirror/install"
ln -s "$repo/.preflight" "$mirror/.preflight"
ln -s "$repo/evidence/local-reproduction/go2-gait-2026-12-06" "$mirror/evidence/local-reproduction/"
for name in install upstream; do ln -s "$champ/$name" "$frozen/$name"; done
for name in straight_tracker.py reverse-stop-per-foot; do
    ln -s "$champ/tuning/$name" "$frozen/tuning/$name"
done
(cd "$frozen_stage" && sha256sum --check --quiet locked-a/source.sha256)
if [[ "${1:-}" == --check ]]; then
    echo "Verified the frozen 1cc7895 Gazebo validation inputs."
    exit 0
fi
bash "$frozen_stage/locked-a/validate.bash" "${1:?new output directory}" "${2:?ROS domain}"
