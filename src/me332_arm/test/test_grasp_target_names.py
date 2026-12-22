"""Keep the grasp plugin's supported targets aligned with delivered worlds."""

from pathlib import Path
import re
import unittest
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[3]


class GraspTargetNamesTests(unittest.TestCase):
    def test_every_delivered_pickup_object_is_supported(self):
        source = (ROOT / 'src/me332_arm/src/grasp_system.cpp').read_text()
        supported = set(re.findall(r'"((?:me332|start|target)_[a-z_]+)"', source))
        expected = set()
        for filename in ('me332_standard_stairs.sdf', 'me332_steps_demo.sdf'):
            world = ET.parse(ROOT / 'src/me332_nav/worlds' / filename)
            expected.update(model.attrib['name'] for model in world.findall('.//world/model')
                            if re.fullmatch(r'(?:me332_(?:red|green|blue)_cube(?:_east|_west)?|'
                                            r'(?:start|target)_(?:red|green|blue)_(?:ball|cyl|cube))',
                                            model.attrib['name']))
        self.assertEqual(len(expected), 12)
        self.assertFalse(expected - supported, f'Unsupported pickup objects: {expected - supported}')


if __name__ == '__main__':
    unittest.main()
