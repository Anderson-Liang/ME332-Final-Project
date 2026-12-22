"""Go2 front_camera calibration, in trunk coordinates (+X forward, +Y left, +Z up).

Matches camera_joint_front and the optional RGB sensor in go2_description.
Keep the other EXTERNAL_SENSORS disabled so they don't duplicate the maze lidar.
"""
import math

OFFSET = (.32715, 0., .04297)
HORIZONTAL_FOV = 2.094  # radians
WIDTH, HEIGHT = 1280, 720
NEAR, FAR = .1, 15.
RATE = 15
IMAGE_TOPIC = '/maze/camera'
INFO_TOPIC = '/maze/camera_info'
CAMERA_BRIDGE = (
    f'{IMAGE_TOPIC}@sensor_msgs/msg/Image[gz.msgs.Image',
    f'{INFO_TOPIC}@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
)


def focal_length(width):
    """Gazebo pinhole focal length in pixels for square pixels."""
    return width / (2 * math.tan(HORIZONTAL_FOV / 2))
