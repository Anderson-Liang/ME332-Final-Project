import pytest

from me332_interaction.maze_semantics import compile_plan, label_violations, schema_matches


@pytest.mark.parametrize(('direction', 'degrees'), [
    ('left', 90),
    ('right', 45),
    ('right', 270),
])
def test_rotation_actions_are_valid_and_preserved_for_execution(direction, degrees):
    label = {
        'intent': 'navigate',
        'target': None,
        'actions': [{'action': 'rotate', 'direction': direction, 'degrees': degrees}],
        'issue': None,
    }

    assert schema_matches(label)
    assert label_violations(label) == ()
    assert compile_plan(label) == [label['actions'][0]]


@pytest.mark.parametrize(('direction', 'degrees'), [
    ('left', 0), ('right', 361), ('around', 90), ('left', True),
])
def test_invalid_rotation_action_is_not_executable(direction, degrees):
    label = {
        'intent': 'navigate',
        'target': None,
        'actions': [{'action': 'rotate', 'direction': direction, 'degrees': degrees}],
        'issue': None,
    }

    assert not schema_matches(label)
    assert label_violations(label) == ('schema_error',)
    with pytest.raises(ValueError):
        compile_plan(label)
