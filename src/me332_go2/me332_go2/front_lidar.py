"""Go2 L1 calibration and Gazebo wiring for the existing fixed lidar link."""
from pathlib import Path
from xml.etree import ElementTree as ET

OFFSET = (.28945, 0., -.046825)
RPY = (0., 2.8782, 0.)
COLUMNS, ROWS = 640, 16
MIN_RANGE, MAX_RANGE = .05, 10.
RATE = 10
SCAN_TOPIC = '/scan'
CLOUD_TOPIC = SCAN_TOPIC + '/points'
CLOUD_BRIDGE = f'{CLOUD_TOPIC}@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked'


def attach_lidar(robot):
    """Use only the model's L1, without enabling its D435 or second RGB camera."""
    from ament_index_python.packages import get_package_share_directory

    joint = robot.find("./joint[@name='lidar_joint'][@type='fixed']")
    if (joint is None or joint.find("parent[@link='trunk']") is None
            or joint.find("child[@link='lidar']") is None or joint.find('origin') is None
            or tuple(map(float, joint.find('origin').get('xyz', '').split())) != OFFSET
            or tuple(map(float, joint.find('origin').get('rpy', '').split())) != RPY):
        raise ValueError("Go2 lidar_joint does not match the scan calibration")
    source = Path(get_package_share_directory('go2_description')) / 'xacro/gazebo.xacro'
    sensor = ET.parse(source).find(".//gazebo[@reference='lidar']/sensor[@name='L1_lidar']")
    if (sensor is None or sensor.get('type') != 'gpu_lidar'
            or sensor.findtext('gz_frame_id') != 'lidar' or sensor.find('pose') is not None):
        raise ValueError(f"Missing Go2 L1_lidar in {source}")
    for tag, expected in [('update_rate', RATE), ('lidar/scan/horizontal/samples', COLUMNS),
                          ('lidar/scan/vertical/samples', ROWS), ('lidar/range/min', MIN_RANGE),
                          ('lidar/range/max', MAX_RANGE)]:
        if float(sensor.findtext(tag, 'nan')) != expected:
            raise ValueError(f"Go2 L1 {tag} does not match the scan calibration")
    sensor.find('topic').text = SCAN_TOPIC
    sensor.find('visualize').text = 'false'  # RViz displays the cloud and projected rays.
    ET.SubElement(robot, 'gazebo', reference='lidar').append(sensor)
