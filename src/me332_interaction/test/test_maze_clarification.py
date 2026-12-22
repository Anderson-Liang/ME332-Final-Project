import json
import pytest
from me332_interaction.maze_semantics import decode_prediction, label_violations, scene_schema, STANDARD, STANDARD_MOTION


@pytest.mark.parametrize('issue', ['angle', 'direction'])
def test_rotation_clarification_is_valid_for_motion_scene(issue):
    label = dict(intent='clarify', target=None, actions=[], issue=issue)
    payload = {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(label)}}]}
    prediction = decode_prediction(payload, STANDARD_MOTION)
    assert prediction.error is None
    assert prediction.label == label
    assert label_violations(label, STANDARD) == ('schema_error',)


def test_rotation_clarification_cannot_contain_actions():
    label = dict(intent='clarify', target=None, actions=[dict(action='rotate', direction='left', degrees=90)], issue='angle')
    assert label_violations(label, STANDARD_MOTION) == ('nonexecution_fields',)
