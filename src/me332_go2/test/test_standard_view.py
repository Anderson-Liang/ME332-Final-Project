"""Both standard worlds should open on the maze, without editing users' Gazebo settings."""
from pathlib import Path
from xml.etree import ElementTree as ET
import math
import shlex

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["standard_maze", "standard_maze_flat"])
def test_maze_gui_profile_is_used_only_for_visible_standard_worlds(name):
    from me332_go2.champ_project import gazebo_view

    flags = shlex.split(gazebo_view(ROOT, name, False))
    assert flags[flags.index('--render-engine-gui')+1] == 'ogre'
    config = Path(flags[flags.index('--gui-config')+1])
    assert config.parent == ROOT/'config'
    gui = ET.fromstring('<root>'+config.read_text()+'</root>')
    plugins = {p.get('filename'): p for p in gui.findall('plugin')}
    assert {'GzSceneManager', 'MinimalScene', 'InteractiveViewControl',
            'CameraTracking', 'WorldStats', 'WorldControl'} <= plugins.keys()
    assert not {'ComponentInspector', 'EntityTree'}.intersection(plugins)
    scene = plugins['MinimalScene']
    assert scene.findtext('engine') == 'ogre'
    x, y, z, _, pitch, yaw = map(float, scene.findtext('camera_pose').split())
    assert abs(pitch - math.pi/2) < .15 and 8 <= z <= 9
    center = (x + z*math.cos(yaw)/math.tan(pitch), y + z*math.sin(yaw)/math.tan(pitch))
    assert math.dist(center, (-2.8, -2.8)) < .5
    assert gazebo_view(ROOT, name, True) == '-s'
    assert gazebo_view(ROOT, 'me332_maze', False) == ''
    assert gazebo_view(ROOT, 'me332_maze', True) == '-s'
