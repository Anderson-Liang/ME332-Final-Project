"""Run the C++ attachment policy used by the Gazebo system."""
from pathlib import Path
import subprocess

import pytest


@pytest.fixture(scope='module')
def policy(tmp_path_factory):
    directory = tmp_path_factory.mktemp('grasp-policy')
    source = directory / 'policy.cpp'
    source.write_text('''
#include "grasp_policy.hpp"
#include <cstdlib>
int main(int argc, char **argv) {
  return me332::canAttach(argv[1], std::atof(argv[2]), std::atof(argv[3]),
    std::atof(argv[4]), std::atof(argv[5]), std::atof(argv[6]),
    std::atoi(argv[7]), std::atoi(argv[8])) ? 0 : 1;
}
''')
    subprocess.run(['g++', '-std=c++17', '-I', str(Path(__file__).resolve().parents[1] / 'src'),
                    str(source), '-o', str(directory / 'policy')], check=True)
    return lambda *args: subprocess.run([str(directory / 'policy'), *map(str, args)]).returncode == 0


@pytest.mark.parametrize('name,z,axis_z,left,right,expected', [
    ('target_green_cyl', .18, 0., 1, 0, True),
    ('target_green_cyl', .18, 0., 0, 1, True),
    ('target_green_cyl', .045, 0., 1, 1, False),
    ('target_green_cyl', .18, 0., 0, 0, False),
    ('target_green_cyl', .18, 1., 1, 1, False),
    ('me332_green_cube', .025, 1., 1, 0, False),
    ('me332_green_cube', .025, 1., 1, 1, True),
])
def test_attachment_requires_physical_lift_for_cylinder(policy, name, z, axis_z, left, right, expected):
    assert policy(name, .09, 0., 0., z, axis_z, left, right) == expected


@pytest.mark.parametrize('x,y,z', [(.03, 0., 0.), (.15, 0., 0.), (.09, .05, 0.), (.09, 0., .06)])
def test_remote_object_cannot_attach(policy, x, y, z):
    assert not policy('target_green_cyl', x, y, z, .18, 0., 1, 1)
