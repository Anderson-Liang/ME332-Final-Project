#!/usr/bin/env python3
"""Run two recorded speech tasks using formal launch defaults and save evidence."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def source_snapshot():
    paths = [ROOT / 'pytest.ini']
    for directory in ('src', 'scripts', 'repro'):
        paths.extend(path for path in (ROOT / directory).rglob('*')
                     if path.is_file() and '__pycache__' not in path.parts
                     and '.pytest_cache' not in path.parts and path.suffix != '.pyc')
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def check_readbacks(snapshots, *, crossings=2, continuous_rl=False):
    required = {'champ': {'joint_group_effort_controller'},
                'rl': {'stair_leg_controller', 'rl_kp', 'rl_kd'}}
    errors = []
    modes = []
    for index, snapshot in enumerate(snapshots):
        mode = snapshot.get('mode')
        states = snapshot.get('states', {})
        if mode not in required:
            errors.append(f'readback {index}: unexpected mode {mode!r}')
            continue
        other = 'rl' if mode == 'champ' else 'champ'
        if (any(states.get(name) != 'active' for name in required[mode])
                or any(states.get(name) != 'inactive' for name in required[other])):
            errors.append(f'readback {index}: missing or nonexclusive controller states')
        if not modes or modes[-1] != mode:
            modes.append(mode)
    if continuous_rl:
        expected = ['champ'] + ['rl', 'champ'] * crossings
    else:
        # The speech observer may subscribe after the initial CHAMP readback.
        if modes and modes[0] == 'champ':
            modes.pop(0)
        expected = ['rl', 'champ', 'rl', 'champ'] * crossings
    if modes != expected:
        errors.append(f'expected {expected} handoffs, observed {modes}')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--second-audio', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=600.)
    parser.add_argument('--domain', type=int)
    parser.add_argument('--gui', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    out = args.output.resolve()
    before = source_snapshot()
    (out / 'source-before.sha256.json').write_text(json.dumps(before, indent=2) + '\n')
    for name, command in [('head-before.txt', ['git', 'rev-parse', 'HEAD']),
                          ('status-before.txt', ['git', 'status', '--short']),
                          ('diff-before.patch', ['git', 'diff', '--binary'])]:
        (out / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    cmd = [sys.executable, str(ROOT / 'scripts/speech_acceptance.py'),
           '--audio', str(args.audio.resolve()), '--second-audio', str(args.second_audio.resolve()),
           '--output', str(out / 'trial'), '--timeout', str(args.timeout),
           '--launch-defaults', '--controller-readbacks']
    if args.domain is not None:
        cmd.extend(['--domain', str(args.domain)])
    if args.gui:
        cmd.append('--gui')
    (out / 'command.json').write_text(json.dumps(cmd, indent=2) + '\n')
    with (out / 'console.log').open('w') as log:
        result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    after = source_snapshot()
    (out / 'source-after.sha256.json').write_text(json.dumps(after, indent=2) + '\n')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip()
    (out / 'head-after.txt').write_text(head + '\n')
    readbacks = out / 'trial/controller-readbacks.json'
    errors = check_readbacks(json.loads(readbacks.read_text())) if readbacks.exists() else ['readbacks missing']
    if before != after:
        errors.append('source snapshot changed during trial')
    if (out / 'head-before.txt').read_text().strip() != head:
        errors.append('HEAD changed during trial')
    if result.returncode:
        errors.append(f'speech acceptance returned {result.returncode}')
    report = {'outcome': 'succeeded' if not errors else 'failed', 'errors': errors,
              'acceptance_exit_code': result.returncode, 'source_unchanged': before == after}
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    return 0 if not errors else 1


if __name__ == '__main__':
    sys.exit(main())
