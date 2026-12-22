#!/usr/bin/env bash
# Cache the upstream visual meshes without editing the checkout. Run bash scripts/rl/flat_meshes.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
revision=6c95d9feef4814c25eb6536e61bb38e1d1d718d4
repo=.local/rl/go2_rl_lab
cache=.local/rl/flat_assets
[[ "$(git -C "$repo" rev-parse HEAD)" == "$revision" ]]
mkdir -p "$cache"
for file in "$repo"/deploy/deploy_mujoco/assets/go2/*.obj; do
    name="${file##*/}"
    local_mesh="$cache/$name"
    digest=$(sed -n 's/^oid sha256://p' "$file")
    if [[ -z "$digest" ]]; then
        digest=$(sha256sum "$file" | cut -d' ' -f1)
        [[ -f "$local_mesh" ]] || cp "$file" "$local_mesh"
    fi
    if [[ ! -f "$local_mesh" ]]; then
        curl --proto '=https' -fLsS --max-time 60 --retry 2 \
            "https://media.githubusercontent.com/media/wty-yy/go2_rl_lab/$revision/deploy/deploy_mujoco/assets/go2/$name" \
            -o "$local_mesh.part"
        echo "$digest  $local_mesh.part" | sha256sum -c -
        mv "$local_mesh.part" "$local_mesh"
    fi
    echo "$digest  $local_mesh" | sha256sum -c -
done
