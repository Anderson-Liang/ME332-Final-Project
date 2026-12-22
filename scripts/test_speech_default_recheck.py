from types import SimpleNamespace

from speech_acceptance import build_launch_args
from speech_default_recheck import check_readbacks


def snapshot(mode):
    champ = mode == 'champ'
    return {'mode': mode, 'states': {
        'joint_group_effort_controller': 'active' if champ else 'inactive',
        **{name: 'inactive' if champ else 'active'
           for name in ('stair_leg_controller', 'rl_kp', 'rl_kd')},
    }}


def test_default_launch_has_no_stair_parameter_override():
    args = SimpleNamespace(launch_defaults=True, gui=False, launch_arg=[])
    assert build_launch_args(args) == ['gui:=false']
    args.launch_defaults = False
    assert 'crossing_speed:=0.20' in build_launch_args(args)


def test_two_crossings_require_eight_exclusive_readbacks():
    records = [snapshot(mode) for mode in ['rl', 'champ', 'rl', 'champ'] * 2]
    assert check_readbacks(records) == []
    assert check_readbacks(records[:-1])
    records[0]['states']['joint_group_effort_controller'] = 'active'
    assert check_readbacks(records)
    records[0].pop('states')
    assert check_readbacks(records)


def test_one_crossing_needs_explicit_inactive_states_and_exact_mode_order():
    records = [snapshot(mode) for mode in ['champ', 'rl', 'rl', 'champ', 'rl', 'champ']]
    assert check_readbacks(records, crossings=1) == []
    assert check_readbacks([*records, snapshot('rl')], crossings=1)
    del records[1]['states']['joint_group_effort_controller']
    assert check_readbacks(records, crossings=1)
