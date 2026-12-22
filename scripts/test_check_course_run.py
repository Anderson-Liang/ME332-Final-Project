"""Re-check original evidence without a running model or Gazebo."""
import json

import pytest

import check_course_run as review


def write(path, obj):
    path.write_text(json.dumps(obj)+'\n')


def test_flat_review_rejects_a_two_map_run_missing_the_second_result(tmp_path):
    write(tmp_path/'summary.json', dict(flat_maps=['flat', 'backtrack'],
                                      results={'flat': {'outcome': 'passed'}}, asr='skipped'))
    with pytest.raises(ValueError, match='Incomplete or failed'):
        review.review(tmp_path, 'flat')


def test_backtrack_review_requires_the_second_world_to_be_in_scope(tmp_path):
    write(tmp_path/'summary.json', dict(flat_maps=['flat'],
                                       results={'backtrack': {'outcome': 'passed'}}, asr='skipped'))
    with pytest.raises(ValueError, match='backtrack'):
        review.review(tmp_path, 'backtrack')


def test_full_review_refuses_a_truncated_or_failed_run(tmp_path):
    for results in ({}, {'flat': {'outcome': 'passed'}}, {'language': {'outcome': 'failed'}}):
        write(tmp_path/'summary.json', {'results': results, 'asr': 'skipped'})
        with pytest.raises(ValueError, match='Incomplete'):
            review.review(tmp_path)


def test_recheck_uses_the_original_language_requests_and_labels(tmp_path, monkeypatch):
    text = '把红球拿走。'
    monkeypatch.setattr(review, 'CASES', [(text, 'clarify')])
    label = dict(intent='clarify', issue='source', target=None, actions=[])
    row = dict(text=text, expected='clarify', label=label)
    path = tmp_path/'cases.jsonl'
    write(path, row)
    assert review.check_language(tmp_path) == {'passed': 1}
    for bad in (dict(row, text='别的句子'), dict(row, expected='reject'),
                dict(row, label=dict(label, issue='color')), dict(row, error='timeout')):
        write(path, bad)
        with pytest.raises(ValueError):
            review.check_language(tmp_path)
    path.write_text('')
    with pytest.raises(ValueError):
        review.check_language(tmp_path)


def test_clearance_summary_cannot_mask_changed_measurements():
    actual = dict(samples=1320, supports=[{'legs': ('RL',)}], min_clearance_m=.085)
    stored = dict(json.loads(json.dumps(actual)), wall_s=310., outcome='passed', domain=77)
    review.compare('target_blue_cube', actual, stored)
    for bad in (dict(stored, min_clearance_m=.042), dict(stored, samples=0), {}):
        with pytest.raises(ValueError):
            review.compare('target_blue_cube', actual, bad)


def test_recheck_requires_the_same_prediction_and_all_four_execution_stages(tmp_path):
    case = 'start_red_ball'
    text = review.DELIVERIES[case]
    label = dict(intent='transport', target=dict(source='start', color='red'), issue=None,
                 actions=[dict(action='pick'), dict(action='move', via='corridor', to='east'),
                          dict(action='move', via='stairs', to='west'), dict(action='place', at='west')])
    plan = dict(label=label, token='a'*32, executable=True)
    final = dict(phase='completed', step=4, total=4, busy=False, held='empty', gait='idle',
                 object_motion_events=[], contact_events=[])
    write(tmp_path/'request.json', dict(text=text, plan=plan))
    write(tmp_path/'result.json', dict(text=text, plan=plan, steps=review.verify_plan(plan, case),
                                       initial=dict(phase='idle'), final=final))
    (tmp_path/'scene').mkdir()
    predictions = tmp_path/'scene/predictions.jsonl'
    write(predictions, dict(text=text, **plan))
    states = tmp_path/'state.jsonl'
    for sequence in ([1, 2, 4], [1, 3, 2, 4], [1, 2, 3, 4]):
        events = [dict(final, phase='running', step=i, busy=True) for i in sequence] + [final]
        states.write_text(''.join(json.dumps(ev)+'\n' for ev in events))
        if sequence != [1, 2, 3, 4]:
            with pytest.raises(ValueError):
                review.check_delivery(case, tmp_path)
    assert review.check_delivery(case, tmp_path) == dict(text=text, label=label)
    write(predictions, dict(text='拿起点的绿球', **plan))
    with pytest.raises(ValueError):
        review.check_delivery(case, tmp_path)
