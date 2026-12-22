import numpy as np
import pytest
from me332_nav.lidar_search import Mapping,astar,scan_match,rot,cell
from me332_nav.lidar_explore import floor_center,magenta

def test_empty_map_and_no_path_through_unknown_or_diagonal_corner():
    m=Mapping()
    assert not np.any(m.grid)
    allowed=np.ones((6,6),dtype=bool)
    allowed[0,1]=allowed[1,0]=False
    assert astar(allowed,(0,0),(3,3)) is None
    allowed[0,1]=True
    path=astar(allowed,(0,0),(3,3))
    assert path[1]==(0,1)

def test_scan_matching_rotation_and_translation():
    t=np.linspace(-1,1,125)
    ref=np.unique(np.round(np.r_[np.c_[t,t*0],np.c_[t*0+1,t],np.c_[t,t*0+1.0]],8),axis=0)
    true=np.array([.08,-.035,.045])
    local=(ref-true[:2])@rot(true[2])
    got,ok=scan_match(local,ref,np.zeros(3))
    assert ok
    np.testing.assert_allclose(got,true,atol=.008)

def test_project_and_recover_circle_center_not_a_goal_coordinate():
    t=np.linspace(0,2*np.pi,100)
    c=np.array([1.08,.07])
    f=c+.4*np.c_[np.cos(t),np.sin(t)]
    x=f[:,0]-.19; y=f[:,1]; h=.36; a=.36
    depth=x*np.cos(a)+h*np.sin(a)
    v=(-x*np.sin(a)+h*np.cos(a))/depth
    u=y/depth
    fx=160/np.tan(1.22/2)
    im=np.c_[160-fx*u,120+fx*v]
    np.testing.assert_allclose(floor_center(im,320,240),c,atol=.002)

def test_magenta_disc_not_cyan_start():
    import cv2
    im=np.zeros((240,320,3),np.uint8)
    cv2.ellipse(im,(200,170),(34,18),0,0,360,(0,255,255),-1)
    assert magenta(im) is None
    cv2.ellipse(im,(200,170),(34,18),0,0,360,(255,0,255),-1)
    assert magenta(im) is not None

def test_sideways_jitter_does_not_count_as_progress():
    from me332_nav.lidar_search import ProgressWatch
    w=ProgressWatch([[0.,0.],[1.,0.],[1.,1.]],0.)
    assert not w.stalled([.30,0.],2.)
    assert not w.stalled([.30,.13],5.)
    assert w.stalled([.30,-.12],10.)
    assert not w.stalled([1.,.26],11.)

def test_abandoned_viewpoint_has_a_neighborhood_not_a_single_cell():
    from me332_nav.lidar_search import excluded_frontiers
    pts=np.array([[20,20],[24,20],[31,20]])
    assert excluded_frontiers(pts,[(20,20)],.50).tolist()==[True,True,False]

def test_route_cost_penalizes_short_straight_line_across_wall():
    from me332_nav.lidar_search import route_costs
    free=np.ones((12,12),dtype=bool)
    free[5,:9]=False
    cost=route_costs(free,(4,1),np.full(free.shape,.6))
    # Two cells across the wall are farther by walking than five along the corridor.
    assert cost[6,1]>cost[4,6]

def test_corridor_steering_returns_toward_center_but_not_at_open_junction():
    from me332_nav.lidar_search import corridor_heading
    x=np.linspace(-.25,1.05,80)
    left=np.c_[x,np.full_like(x,.35)]
    right=np.c_[x,np.full_like(x,-.65)]
    points=np.r_[left,right,[[.16,.23],[.2,.26]]]
    assert -.35<corridor_heading(points,0.)<-.13
    # Measured arm echo is dense but occupies only a ~5 cm band.
    arm=np.c_[np.linspace(.37,.41,15),np.linspace(.01,.06,15)]
    assert -.35<corridor_heading(np.r_[points,arm],0.)<-.13
    assert corridor_heading(left,0.) is None
    assert corridor_heading(points,1.3) is None
    # A nearby headwall must not be mistaken for another side wall.
    assert corridor_heading(np.r_[left,right,np.c_[np.full_like(x,.52),x-.4]],0.) is None

def test_opening_uses_longer_viewpoint_when_reachable():
    from me332_nav.lidar_search import xy,plan
    free=np.zeros((80,80),np.int16)
    free[24:63,33:46]=-5
    start=(29,39)
    pose=np.r_[xy(start),0.]
    _,normal=plan(free,pose,pose[:2],[],search_goal=False)
    _,opening=plan(free,pose,pose[:2],[],search_goal=False,startup=True)
    assert np.linalg.norm(xy(normal[-1])-pose[:2])<.65
    assert np.linalg.norm(xy(opening[-1])-pose[:2])>=.65

def test_opening_can_use_short_viewpoint_when_space_limited():
    from me332_nav.lidar_search import xy,plan
    free=np.zeros((80,80),np.int16)
    free[24:34,34:45]=-5
    pose=np.r_[xy((29,39)),0.]
    _,opening=plan(free,pose,pose[:2],[],search_goal=False,startup=True)
    assert opening
    assert np.linalg.norm(xy(opening[-1])-pose[:2])<.65


def test_isolated_holes_in_a_mapped_room_are_not_exploration_goals():
    from me332_nav.lidar_search import plan
    grid = np.full((320, 320), 8, np.int16)
    grid[130:190, 130:190] = -6
    grid[166, 160] = 0
    grid[150:152, 175] = 0
    assert plan(grid, np.zeros(3), np.zeros(2), [], search_goal=False) == (None, None)


def test_continue_down_corridor_but_backtrack_when_its_only_exit_is_behind():
    from me332_nav.lidar_search import plan
    grid = np.full((320, 320), 8, np.int16)
    grid[124:202, 153:168] = 0
    grid[144:184, 153:168] = -4
    pose = np.zeros(3)
    mode, path = plan(grid, pose, pose[:2], [], clear=.30, search_goal=False)
    assert mode == 'frontier' and path[-1][0] > 160
    grid[184:, :] = 8
    _, path = plan(grid, pose, pose[:2], [], clear=.30, search_goal=False)
    assert path[-1][0] < 160


def test_unknown_space_behind_a_wall_has_no_visible_gain():
    from me332_nav import lidar_search as nav
    grid = np.full((60, 60), -5, np.int16)
    grid[32:, :] = 0
    grid[31, :] = 5
    assert nav.visible_gain(grid, (26, 30)) == 0
    grid[31, 23:38] = -4
    assert nav.visible_gain(grid, (26, 30)) > 0


def test_previously_walked_corridor_is_still_passable_but_less_attractive():
    from me332_nav.lidar_search import plan
    grid = np.full((320, 320), 8, np.int16)
    grid[153:168, 110:211] = 0
    grid[153:168, 138:183] = -5
    trail = [(160, y) for y in range(160, 184)]
    _, path = plan(grid, np.zeros(3), None, [], search_goal=False, trail=trail)
    assert path[-1][1] < 160
    grid[:, :138] = 8
    _, path = plan(grid, np.zeros(3), None, [], search_goal=False, trail=trail)
    assert path[-1][1] > 160


def test_path_revalidation_checks_inflation_and_corner_cutting():
    from me332_nav import lidar_search as nav
    grid = np.full((64, 64), -5, np.int16)
    path = [(10, 10), (11, 11), (12, 11)]
    assert nav.path_clear(grid, path)
    grid[11, 10] = 0
    assert not nav.path_clear(grid, path)
    grid[11, 10] = -5
    grid[12, 14] = 7
    assert not nav.path_clear(grid, path)
    grid[12, 14] = -5
    grid[12, 15] = 7
    assert nav.path_clear(grid, path)


def test_fixed_gripper_returns_do_not_build_a_wall_in_front_of_the_dog():
    from me332_nav.lidar_search import path_clear
    angles = np.linspace(-np.pi, np.pi, 720)
    ranges = np.full(720, 2.)
    # Stationary gripper silhouette measured across trials with different headings.
    ranges[346:361] = [.481, .383, .480, .480, .481, .485, .490, .489,
                       .489, .489, .489, .489, .489, .489, .489]
    m = Mapping()
    for _ in range(9):
        assert m.update(angles, ranges)
    assert path_clear(m.grid, [(i, 160) for i in range(160, 174)])


def test_gripper_filter_retains_a_wall_or_obstacle_in_front_of_the_arm():
    from me332_nav.lidar_search import returns
    angles = np.linspace(-np.pi, np.pi, 720)
    ranges = .48 / np.maximum(.1, np.cos(angles))
    visible = returns(angles, ranges)
    assert visible[365:390].all()
    ranges[346:361] = .30
    assert returns(angles, ranges)[346:361].all()


@pytest.mark.parametrize("no_return", [np.inf, 4.0])
def test_scan_beams_without_a_hit_clear_space_only_to_sensor_range(no_return):
    from me332_nav.lidar_search import MOUNT, Mapping
    angles = np.linspace(-np.pi, np.pi, 720)
    ranges = np.full(720, .6)
    ranges[360] = no_return
    direction = np.array([np.cos(angles[360]), np.sin(angles[360])])

    mapping = Mapping()
    assert mapping.update(angles, ranges, range_max=4.0)

    assert mapping.grid[cell(MOUNT + 2. * direction)] < 0
    assert mapping.grid[cell(MOUNT + 4. * direction)] < 4
    assert mapping.grid[cell(MOUNT + 4.3 * direction)] == 0
