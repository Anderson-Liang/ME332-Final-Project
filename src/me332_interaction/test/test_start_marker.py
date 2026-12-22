"""The start landmark must remain visible without creating a walking obstacle."""
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest


ROOT = Path(__file__).resolve().parents[3]
WORLDS = (
    ROOT / '标准迷宫台阶仿真/标准迷宫台阶仿真.sdf',
    ROOT / 'src/me332_nav/worlds/me332_standard_stairs.sdf',
)


@pytest.mark.parametrize('path', WORLDS)
def test_start_marker_is_visible_at_ground_level_without_collision(path):
    world = ET.parse(path).getroot().find('world')
    marker = world.find("model[@name='start_marker']")
    assert marker is not None
    pose = list(map(float, marker.findtext('pose').split()))
    assert pose[:2] == [0.0, 0.0]
    assert not marker.findall('.//collision')
    visual = marker.find('link/visual')
    assert visual is not None
    cylinder = visual.find('geometry/cylinder')
    assert cylinder is not None
    assert float(cylinder.findtext('radius')) == 0.3
    assert visual.find('material/diffuse') is not None
    # Keep the top just above the plane to avoid z-fighting without presenting
    # a raised platform to the viewer.
    top = pose[2] + float(cylinder.findtext('length')) / 2
    assert 0.0 < top <= 0.002
