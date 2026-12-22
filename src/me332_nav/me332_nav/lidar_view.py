"""RViz layers from the same measurements used for exploration."""
import math

import numpy as np
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import Marker

from .lidar_search import WALL_COST_RADIUS, WALL_MARGIN, obstacle_distance


def clearance_costmap(occupancy):
    """Encode the flat planner's wall margin and linear penalty in RViz costmap colours."""
    info = occupancy.info
    cells = np.frombuffer(occupancy.data, np.int8).reshape(info.height, info.width)
    walls = cells == 100
    distance = obstacle_distance(walls, info.resolution)
    # Reserve 99 and 100 for the exclusion margin and measured walls.
    weight = (WALL_COST_RADIUS - distance) / (WALL_COST_RADIUS - WALL_MARGIN)
    costs = np.ceil(98 * np.clip(weight, 0., 1.)).astype(np.int8)
    costs[distance < WALL_MARGIN] = 99
    costs[walls] = 100
    costs[cells < 0] = -1
    overlay = OccupancyGrid(header=occupancy.header, info=info)
    overlay.data.frombytes(costs.tobytes())
    return overlay


def scan_lines(scan):
    """Sample the measured rays. The full LaserScan remains visible as dots."""
    lines = Marker(header=scan.header, ns='rays', type=Marker.LINE_LIST)
    lines.pose.orientation.w = 1.
    lines.scale.x = .008
    lines.color.r, lines.color.g, lines.color.b, lines.color.a = .08, .88, .85, .35
    lines.lifetime.nanosec = 450_000_000
    for i in range(0, len(scan.ranges), 10):
        distance = scan.ranges[i]
        if not max(.26, scan.range_min) < distance < scan.range_max:
            continue
        angle = scan.angle_min + i*scan.angle_increment
        c, s = math.cos(angle), math.sin(angle)
        # Keep the robot silhouette legible at the centre of the scan.
        lines.points.extend([Point(x=.26*c, y=.26*s), Point(x=distance*c, y=distance*s)])
    return lines


class LidarView:
    def __init__(self, node, map_qos):
        self.costmap = node.create_publisher(OccupancyGrid, '/maze/costmap', map_qos)
        self.rays = node.create_publisher(Marker, '/maze/rays', 1)

    def publish(self, scan, occupancy):
        if self.costmap.get_subscription_count():
            self.costmap.publish(clearance_costmap(occupancy))
        if self.rays.get_subscription_count():
            self.rays.publish(scan_lines(scan))
