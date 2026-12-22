"""Register onboard observations in odometry coordinates, without a world model."""
import math

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .lidar_search import integrate_beams


LIDAR_OFFSET = (0., 0., .36)


def integrate_scan(grid, xyz, attitude, bearings, ranges, maximum):
    """Level the scan at its acquisition pose, rejecting self and ground hits."""
    if (len(bearings) != len(ranges) or not .3 < maximum <= 30.
            or not np.isfinite(bearings).all()):
        return False
    start = xyz + attitude.apply(LIDAR_OFFSET)
    beams = attitude.apply(np.c_[np.cos(bearings), np.sin(bearings), np.zeros(len(bearings))])
    clear = np.isposinf(ranges) | (ranges >= maximum - 1.e-5)
    distance = np.where(clear, maximum, ranges)
    height = start[2] + beams[:, 2] * distance
    good = np.flatnonzero((distance > .25) & (height > .33) & (height < 1.4))
    if len(good) < 60:
        return False
    use = good[::2]
    return integrate_beams(grid, start[:2], beams[use, :2], distance[use], ~clear[use])


def red_ball(rgb, xyz, attitude):
    """Project the centre ray onto the plane of the 90 mm pickup ball's centre."""
    red, green, blue = rgb.transpose(2, 0, 1).astype(float)
    mask = (red > 72) & (red > 1.8*green) & (red > 1.8*blue)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = rgb.shape[:2]
    focal = w / (2 * math.tan(1.22 / 2))
    camera = xyz + attitude.apply([.19, 0., .14])
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        (u, v), radius = cv2.minEnclosingCircle(contour)
        if radius < 4 or cv2.contourArea(contour) < .72*math.pi*radius**2:
            continue
        ray = [1., (w/2-u)/focal, (h/2-v)/focal]
        world = attitude.apply(Rotation.from_euler('y', .36).apply(ray))
        if world[2] >= -.08:
            continue
        depth = (.045-camera[2])/world[2]
        if .028 < depth*radius/focal < .061:
            return camera[:2] + depth*world[:2]
    return None
