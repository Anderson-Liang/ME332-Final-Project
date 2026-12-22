import pytest
import yaml

from me332_go2.champ_project import flat_profile_for_course


@pytest.fixture
def flat_profiles(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'gait.yaml').write_text(yaml.safe_dump({
        'swing_height': .018,
        'stance_duration': .27,
    }))
    (source / 'controllers.yaml').write_text('controller_manager: {}\n')
    return source


def test_standard_flat_course_gets_a_private_profile_with_standard_swing_height(
        tmp_path, flat_profiles):
    output = tmp_path / 'launch'
    output.mkdir()

    profile = flat_profile_for_course(flat_profiles, output, 'standard_maze_flat', False)

    assert profile == output / 'standard_flat_gait'
    gait = yaml.safe_load((profile / 'gait.yaml').read_text())
    assert gait == {'swing_height': .03, 'stance_duration': .27}
    assert yaml.safe_load((flat_profiles / 'gait.yaml').read_text())['swing_height'] == .018
    assert (profile / 'controllers.yaml').is_file()


def test_lidar_flat_course_keeps_its_existing_clearance_profile(tmp_path, flat_profiles):
    output = tmp_path / 'launch'
    output.mkdir()

    profile = flat_profile_for_course(flat_profiles, output, 'standard_maze_flat', True)

    assert profile == output / 'lidar_flat_gait'
    assert yaml.safe_load((profile / 'gait.yaml').read_text())['swing_height'] == .04


def test_other_flat_world_keeps_the_shared_ordinary_gait(tmp_path, flat_profiles):
    profile = flat_profile_for_course(flat_profiles, tmp_path, 'standard_maze', False)

    assert profile == flat_profiles
    assert not (tmp_path / 'standard_flat_gait').exists()
    assert yaml.safe_load((profile / 'gait.yaml').read_text())['swing_height'] == .018


def test_spawn_on_start_collision_only(tmp_path):
    from me332_go2.champ_project import start_surface
    world = tmp_path / 'flat.sdf'
    world.write_text("""<sdf><world name="standard_maze_flat"><model name="start_marker">
        <pose>0 0 .011 0 0 0</pose><link><collision><geometry><cylinder>
        <length>.02</length></cylinder></geometry></collision></link></model></world></sdf>""")
    assert start_surface(world, 'standard_maze_flat', '0', '0') == pytest.approx(.021)
    assert start_surface(world, 'standard_maze_flat', '1', '0') == 0
    assert start_surface(world, 'standard_maze', '0', '0') == 0
    world.write_text('<sdf><world name="standard_maze_flat"/></sdf>')
    assert start_surface(world, 'standard_maze_flat', '0', '0') == 0
