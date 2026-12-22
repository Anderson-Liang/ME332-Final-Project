#!/usr/bin/env bash
# From the workspace root, install the isolated CPU runtime and obtain verified weights.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p .local/rl
cd .local/rl
revision=6c95d9feef4814c25eb6536e61bb38e1d1d718d4
if [[ ! -d go2_rl_lab/.git ]]; then
  git init --quiet go2_rl_lab
  git -C go2_rl_lab remote add origin https://github.com/wty-yy/go2_rl_lab.git
  git -C go2_rl_lab fetch --depth 1 origin "$revision"
  GIT_LFS_SKIP_SMUDGE=1 git -C go2_rl_lab checkout --detach "$revision"
fi
[[ "$(git -C go2_rl_lab rev-parse HEAD)" == "$revision" ]] || {
  echo "Existing checkout differs from $revision. Preserve local edits and use a clean directory." >&2
  exit 1
}
echo '2debbfa70b38f0188743c8e68e6e600064cace459afc22af4ca4c26c7f2267ca  go2_rl_lab/deploy/deploy_mujoco/config.yaml' | sha256sum -c -
# The same manifest and verifier serve the standalone RL setup and the full wizard.
# Running this script explicitly already requests the policy download.
/usr/bin/python3 ../../scripts/setup_environment.py --models-only rl --yes
[[ -x env/bin/python ]] || /usr/bin/python3 -m venv --system-site-packages env
env/bin/python -m pip install --disable-pip-version-check --only-binary=:all: --no-cache-dir \
  numpy==1.26.4 onnxruntime==1.32.0 mujoco==3.5.0
