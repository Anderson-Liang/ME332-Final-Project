"""Exercise cache invalidation and source preparation with real patch application."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess


PROJECT = Path(__file__).resolve().parents[1]
REVISION = '55ff151632a0220bf3ae0c0772392615d86da7a8'


def write_patch(path, before, after):
    path.write_text(f'--- a/value\n+++ b/value\n@@ -1 +1 @@\n-{before}\n+{after}\n')


def fixture_project(tmp_path):
    project = tmp_path / 'project'
    (project / 'scripts').mkdir(parents=True)
    shutil.copy(PROJECT / 'scripts/prepare_champ.bash', project / 'scripts/prepare_champ.bash')
    champ = project / 'evidence/local-reproduction/go2-controller-comparison/champ'
    (champ / 'upstream/.git').mkdir(parents=True)
    (champ / 'upstream/champ_base').mkdir()
    (champ / 'upstream/champ_base/value').write_text('original\n')
    patches = project / 'src/me332_go2/patches'
    patches.mkdir(parents=True)
    write_patch(patches / 'champ-per-foot.patch', 'original', 'per-foot')
    write_patch(patches / 'champ-runtime-gait.patch', 'per-foot', 'runtime')
    manifest = project / 'src/me332_go2/config/champ/release-binaries.sha256'
    manifest.parent.mkdir(parents=True)
    manifest.write_text(''.join(f'{hashlib.sha256(content.encode()).hexdigest()}  {name}\n' for name, content in (
        ('runtime/champ_base/lib/champ_base/quadruped_controller_node', 'node\n'),
        ('runtime/champ_base/lib/libquadruped_controller.so', 'library\n'),
        ('observer/build/libme332_foot_support_observer.so', 'observer\n'),
    )))
    binary = tmp_path / 'bin'
    binary.mkdir()
    commands = {
        'git': f'#!/bin/bash\n[[ "$*" == *rev-parse* ]] && echo {REVISION}\nexit 0\n',
        'colcon': '''#!/bin/bash
set -e
printf 'build\n' >> "$ME332_TEST_BUILD_LOG"
while (($#)); do
    if [[ "$1" == --install-base ]]; then target="$2"; break; fi
    shift
done
mkdir -p "$target"
touch "$target/local_setup.bash"
if [[ "$target" == */runtime ]]; then
    mkdir -p "$target/champ_base/lib/champ_base"
    printf 'node\n' > "$target/champ_base/lib/champ_base/quadruped_controller_node"
    printf 'library\n' > "$target/champ_base/lib/libquadruped_controller.so"
fi
''',
        'cmake': '''#!/bin/bash
if [[ "$1" == --build ]]; then
    mkdir -p "$2"
    printf 'observer\n' > "$2/libme332_foot_support_observer.so"
fi
''',
    }
    for name, content in commands.items():
        command = binary / name
        command.write_text(content)
        command.chmod(0o755)
    environment = os.environ.copy()
    environment['PATH'] = str(binary) + ':' + environment['PATH']
    environment['ME332_TEST_BUILD_LOG'] = str(tmp_path / 'build.log')
    return project, champ, environment


def prepare(project, environment):
    result = subprocess.run(['bash', str(project / 'scripts/prepare_champ.bash')],
        env=environment, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_new_runtime_patch_invalidates_binary_cache_and_preserves_generated_sources(tmp_path):
    project, champ, environment = fixture_project(tmp_path)
    prepare(project, environment)
    build_log = Path(environment['ME332_TEST_BUILD_LOG'])
    assert build_log.read_text().splitlines() == ['build', 'build']
    source = champ / 'build-project/champ_base/value'
    assert source.read_text() == 'runtime\n'
    prepare(project, environment)
    assert build_log.read_text().splitlines() == ['build', 'build']

    write_patch(project / 'src/me332_go2/patches/champ-runtime-gait.patch', 'per-foot', 'runtime-v2')
    prepare(project, environment)
    assert build_log.read_text().splitlines() == ['build'] * 4
    assert source.read_text() == 'runtime-v2\n'
    previous = list((champ / 'build-project').glob('previous.*/champ_base/value'))
    assert [path.read_text() for path in previous] == ['runtime\n']


def test_corrupted_cached_library_is_rebuilt(tmp_path):
    project, champ, environment = fixture_project(tmp_path)
    prepare(project, environment)
    library = champ / 'tuning/reverse-stop-per-foot/runtime/champ_base/lib/libquadruped_controller.so'
    library.write_text('corrupted\n')
    prepare(project, environment)
    assert library.read_text() == 'library\n'
    assert Path(environment['ME332_TEST_BUILD_LOG']).read_text().splitlines() == ['build'] * 4
