"""Short treads need loaded foot evidence while the body spans several steps."""
import math

import pytest

from me332_go2.stairs import Point
from me332_nav.stairs import STAIR_COURSES, StairSample, StairWitness


def sample(course, seconds, body_x, body_z, contacts):
    pose = StairSample(seconds, body_x, 0., body_z, 0.)
    feet = tuple(Point(course.origin[0]+course.direction*x,
                       course.origin[1]+course.direction*y, z)
                 for x, y, z in contacts)
    return pose, (feet, (15., 18., 16., 17.))


def observe(witness, pose, support):
    try:
        return witness.observe(pose, foot_support=support)
    except TypeError as error:
        pytest.fail(f'short-tread evidence cannot receive measured support: {error}')


@pytest.mark.parametrize('course_name', ['isolated_east', 'isolated_west'])
def test_short_treads_record_loaded_contacts_despite_body_height_mismatch(course_name):
    course = STAIR_COURSES[course_name]
    witness = StairWitness(.237, course=course)
    events = []
    # The failed east run reached base z=.593 at progress=.357 while the
    # front feet were on tread03 and the rear feet were on tread02. This
    # fixture reconstructs tread contacts, not a raw FK replay of that run.
    contacts = [
        ((.08, -.14, .12), (.08, .14, .12), (-.25, -.14, .02), (-.25, .14, .02)),
        ((.27, -.14, .22), (.27, .14, .22), (.08, -.14, .12), (.08, .14, .12)),
        ((.55, -.14, .32), (.55, .14, .32), (.27, -.14, .22), (.27, .14, .22)),
        ((1.05, -.14, .22), (1.05, .14, .22), (.75, -.14, .32), (.75, .14, .32)),
        ((1.23, -.14, .12), (1.23, .14, .12), (1.05, -.14, .22), (1.05, .14, .22)),
        ((1.62, -.14, .02), (1.62, .14, .02), (1.23, -.14, .12), (1.23, .14, .12)),
    ]
    body_progress = (.05, .20, .357, .85, 1.06, 1.42)
    body_height = (.45, .55, .593, .60, .55, .40)
    for index, feet in enumerate(contacts):
        for offset in (0., .1, .2, .31):
            pose, support = sample(course, 10.+index+offset, body_progress[index], body_height[index], feet)
            event = observe(witness, pose, support)
            if event is not None:
                events.append(event)
    assert [event.surface for event in events] == [
        'ascending_1', 'ascending_2', 'ascending_3',
        'descending_1', 'descending_2', 'descending_3']
    assert witness.done
    assert [round(event.measured_support_height, 2) for event in events] == [.1, .2, .3, .2, .1, 0.]
    assert all(event.evidence_method == 'loaded_foot_contact' for event in events)


@pytest.mark.parametrize('defect', ['flat', 'unloaded', 'high', 'edge', 'lateral', 'nan', 'missing'])
def test_body_rising_without_valid_tread_contacts_cannot_certify_first_step(defect):
    course = STAIR_COURSES['isolated_east']
    witness = StairWitness(.237, course=course)
    contacts = [(.08, -.14, .12), (.08, .14, .12), (-.25, -.14, .02), (-.25, .14, .02)]
    if defect == 'flat':
        contacts = [(x, y, .02) for x, y, z in contacts]
    elif defect == 'high':
        contacts = [(x, y, .16) for x, y, z in contacts]
    elif defect == 'edge':
        contacts = [(.005, y, z) for x, y, z in contacts]
    elif defect == 'lateral':
        contacts = [(x, .6, z) for x, y, z in contacts]
    for offset in (0., .1, .2, .31):
        pose, support = sample(course, 10.+offset, .05, .593, contacts)
        if defect == 'unloaded':
            support = (support[0], (0., 0., 0., 0.))
        elif defect == 'nan':
            support = (support[0], (math.nan,)*4)
        elif defect == 'missing':
            support = None
        assert observe(witness, pose, support) is None
    assert witness.index == 0


def test_skipping_first_tread_contact_still_fails_before_further_progress():
    course = STAIR_COURSES['isolated_east']
    witness = StairWitness(.237, course=course)
    feet = ((.55, -.14, .32), (.55, .14, .32), (.27, -.14, .22), (.27, .14, .22))
    pose, support = sample(course, 10., .357, .593, feet)
    with pytest.raises(ValueError, match='ascending_1'):
        observe(witness, pose, support)


def test_repeated_odometry_or_long_gaps_do_not_build_contact_duration():
    course = STAIR_COURSES['isolated_east']
    witness = StairWitness(.237, course=course)
    feet = ((.08, -.14, .12), (.08, .14, .12), (-.25, -.14, .02), (-.25, .14, .02))
    for seconds in (10., 10., 10., 11., 12., 13.):
        pose, support = sample(course, seconds, .05, .593, feet)
        assert observe(witness, pose, support) is None
    assert witness.index == 0


def test_late_feedback_for_same_odometry_can_complete_contact_without_counting_twice():
    course = STAIR_COURSES['isolated_east']
    witness = StairWitness(.237, course=course)
    feet = ((.08, -.14, .12), (.08, .14, .12), (-.25, -.14, .02), (-.25, .14, .02))
    for seconds in (10., 10.1, 10.2):
        pose, support = sample(course, seconds, .05, .593, feet)
        assert observe(witness, pose, support) is None
    pose, support = sample(course, 10.31, .05, .593, feet)
    assert observe(witness, pose, None) is None
    event = observe(witness, pose, support)
    assert event is not None
    assert event.surface == 'ascending_1'
    assert observe(witness, pose, support) is None


def test_one_missing_feedback_sample_cannot_certify_but_preserves_bounded_contact_history():
    course = STAIR_COURSES['isolated_east']
    witness = StairWitness(.237, course=course)
    feet = ((.08, -.14, .12), (.08, .14, .12), (-.25, -.14, .02), (-.25, .14, .02))
    for seconds in (10., 10.1):
        pose, support = sample(course, seconds, .05, .593, feet)
        assert observe(witness, pose, support) is None
    pose, _ = sample(course, 10.15, .05, .593, feet)
    assert observe(witness, pose, None) is None
    pose, support = sample(course, 10.2, .05, .593, feet)
    assert observe(witness, pose, support) is None
    pose, support = sample(course, 10.31, .05, .593, feet)
    assert observe(witness, pose, support).surface == 'ascending_1'
