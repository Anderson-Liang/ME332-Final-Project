import pytest

from me332_interaction.rotation_text import validate_rotation_text


def navigate(*actions):
    return dict(intent='navigate', target=None, actions=list(actions), issue=None)


def rotate(direction, degrees):
    return dict(action='rotate', direction=direction, degrees=degrees)


LEFT = rotate('left', 90)
RIGHT = rotate('right', 45)
MOVE = dict(action='move', via='corridor', to='east')


@pytest.mark.parametrize(('text', 'label'), [
    ('先左转90度再右转四十五度', navigate(LEFT, RIGHT)),
    ('先向右旋转 ４５°，到楼梯东侧，最后逆时针转九十度。', navigate(RIGHT, MOVE, LEFT)),
    ('顺时针旋转两百七十度', navigate(rotate('right', 270))),
    ('原地向左转半圈，再右转一圈', navigate(rotate('left', 180), rotate('right', 360))),
    ('逆时针转一圈', navigate(rotate('left', 360))),
    ('按逆时针方向转三百六十度', navigate(rotate('left', 360))),
    ('向左旋转一百零五度', navigate(rotate('left', 105))),
    ('順時針轉十度', navigate(rotate('right', 10))),
    ('左转一度', navigate(rotate('left', 1))),
    ('往右转四十五点五度', navigate(rotate('right', 45.5))),
    ('原地左转90.5度', navigate(rotate('left', 90.5))),
    ('不要左转90度，只右转45度', navigate(RIGHT)),
    ('别向右转，沿起点通道到东侧', navigate(MOVE)),
    ('到南侧转身区再去楼梯东南边的转身点', navigate(MOVE)),
    ('拿起起点红球，左转九十度，不要放下', dict(
        intent='transport', target=dict(source='start', color='red'),
        actions=[dict(action='pick'), LEFT], issue=None)),
    ('把起点红球转运到楼梯东侧', dict(
        intent='transport', target=dict(source='start', color='red'),
        actions=[dict(action='pick'), MOVE], issue=None)),
    ('左转90度', dict(intent='clarify', target=None, actions=[], issue='source')),
    ('左转90度', dict(intent='reject', target=None, actions=[], issue='unsupported_task')),
])
def test_preserves_matched_plans_and_non_executable_labels(text, label):
    assert validate_rotation_text(text, label) is label


@pytest.mark.parametrize(('text', 'issue'), [
    ('先左转90度再右转', 'angle'),
    ('先左转再右转45度', 'angle'),
    ('去东侧后左转', 'angle'),
    ('向左转一会儿', 'angle'),
    ('顺时针旋转', 'angle'),
    ('先右转45度再逆时针', 'angle'),
    ('转九十度', 'direction'),
    ('先左转90度，再原地旋转45度', 'direction'),
])
def test_missing_arguments_cannot_be_inferred_from_adjacent_turns(text, issue):
    label = navigate(LEFT, rotate('right', 180))
    assert validate_rotation_text(text, label) == dict(
        intent='clarify', target=None, actions=[], issue=issue)


@pytest.mark.parametrize(('text', 'label'), [
    ('左转0度', navigate(LEFT)),
    ('左转0.5度', navigate(LEFT)),
    ('左转-90度', navigate(LEFT)),
    ('左转三百六十一度', navigate(LEFT)),
    ('左转两圈', navigate(LEFT)),
    ('左转负九十度', navigate(LEFT)),
    ('左转一圈半', navigate(rotate('left', 360))),
    ('左转90度', navigate(rotate('right', 90))),
    ('原地左转90度', navigate(rotate('left', 89))),
    ('不要左转90度，只右转45度', navigate(LEFT, RIGHT)),
    ('禁止原地向左转90度', navigate(LEFT)),
    ('请到楼梯东侧', navigate(MOVE, RIGHT)),
    ('请到楼梯东侧，再左转90度', navigate(MOVE)),
    ('左转90度再右转45度', navigate(RIGHT, LEFT)),
])
def test_rejected_plans_never_retain_executable_actions(text, label):
    result = validate_rotation_text(text, label)
    assert result == dict(intent='reject', target=None, actions=[], issue=result['issue'])
    assert result['issue'] in ('unsupported_task', 'contradiction')
    assert label['actions']
