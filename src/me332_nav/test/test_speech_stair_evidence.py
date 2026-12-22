"""Foot evidence for the speech cargo course remains geometric and load based."""
from pathlib import Path
from xml.etree import ElementTree

import pytest

from me332_go2.stairs import FOOT_RADIUS, Point
from me332_nav.stairs import STAIR_COURSES, StairSample, StairWitness
from me332_nav.stairs_navigator import course_for_stair_evidence


def test_speech_course_preserves_geometry_and_other_courses_default():
    long = STAIR_COURSES['long']
    speech = course_for_stair_evidence('long', True)
    assert speech.foot_contact_evidence
    assert not long.foot_contact_evidence
    assert speech.surfaces == long.surfaces
    assert course_for_stair_evidence('long', False) == long
    assert course_for_stair_evidence('isolated_east', False).foot_contact_evidence


def test_speech_world_collision_treads_match_witness_geometry():
    world = ElementTree.parse(Path(__file__).resolve().parents[1] / 'worlds/me332_steps_cargo.sdf').find('world')
    for surface in STAIR_COURSES['long'].surfaces[:-1]:
        model = world.find(f"model[@name='stair_{surface.name}']")
        x, y, z, *_ = map(float, model.findtext('pose').split())
        dx, dy, dz = map(float, model.findtext('link/collision/geometry/box/size').split())
        assert x - dx / 2 == pytest.approx(surface.left)
        assert x + dx / 2 == pytest.approx(surface.right)
        assert z + dz / 2 == pytest.approx(surface.height)
        assert y == pytest.approx(.80)
        assert dy == pytest.approx(1.45)
    surface = STAIR_COURSES['long'].surfaces[-1]
    floor = world.find("model[@name='steps_floor']")
    x, _, z, *_ = map(float, floor.findtext('pose').split())
    dx, _, dz = map(float, floor.findtext('link/collision/geometry/box/size').split())
    assert x-dx/2 <= surface.left < surface.right <= x+dx/2
    assert z+dz/2 == pytest.approx(surface.height)


def test_only_sustained_ordered_loaded_contacts_verify_long_surfaces():
    course = course_for_stair_evidence('long', True)
    witness = StairWitness(.237, course=course)
    for index, surface in enumerate(course.surfaces):
        midpoint = (surface.left + surface.right) / 2
        feet = tuple(Point(midpoint, .8, surface.height + FOOT_RADIUS) for _ in range(4))
        for offset in (0., .1, .2, .31):
            pose = StairSample(index * 3 + offset, midpoint, .8, .452, 0.)
            result = witness.observe(pose, foot_support=(feet, (10.,) * 4))
        assert result is not None and result.surface == surface.name
    assert witness.done


def test_long_contact_requires_correct_height_and_load():
    course = course_for_stair_evidence('long', True)
    for foot_z, load in ((.02, 10.), (.12, 0.)):
        witness = StairWitness(.237, course=course)
        feet = tuple(Point(2.1, .8, foot_z) for _ in range(4))
        for t in (1., 1.1, 1.2, 1.31):
            assert witness.observe(StairSample(t, 2.1, .8, .452, 0.),
                                   foot_support=(feet, (load,) * 4)) is None
        assert witness.index == 0


def test_speech_launch_enables_contact_evidence():
    import importlib.util
    from launch.actions import IncludeLaunchDescription

    launch_path = Path(__file__).resolve().parents[2] / 'me332_project/launch/speech_transport.launch.py'
    spec = importlib.util.spec_from_file_location('speech_stair_evidence_launch', launch_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    include, = [entity for entity in module.generate_launch_description().entities
                if isinstance(entity, IncludeLaunchDescription)]
    assert dict(include.launch_arguments)['foot_contact_evidence'] == 'true'
