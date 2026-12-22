"""Checks startup invariants for the Gazebo controller and IMU stack."""

from collections import deque
from unittest.mock import Mock

import pytest

from me332_go2.champ_startup import require_active_imu_controller, validate_imu_samples


def test_late_controller_service_discovery_does_not_send_duplicate_activation_requests():
    from me332_go2.champ_startup import controller_client, SwitchController
    node, stale, ready = Mock(), Mock(), Mock()
    stale.wait_for_service.return_value = False
    ready.wait_for_service.return_value = True
    node.create_client.side_effect = [stale, ready]
    client = controller_client(node, SwitchController, 'switch_controller')
    assert client is ready
    node.destroy_client.assert_called_once_with(stale)
    node.create_client.assert_called_with(SwitchController, '/controller_manager/switch_controller')
    stale.call_async.assert_not_called()
    ready.call_async.assert_not_called()


def test_missing_controller_service_fails_before_unpausing():
    from me332_go2.champ_startup import controller_client, ListControllers
    node = Mock()
    node.create_client.return_value.wait_for_service.return_value = False
    with pytest.raises(RuntimeError, match='/controller_manager/list_controllers'):
        controller_client(node, ListControllers, 'list_controllers')
    assert 1 < node.create_client.call_count <= 3
    assert node.create_client.call_count == node.destroy_client.call_count


def test_startup_requires_an_active_imu_broadcaster():
    require_active_imu_controller({'imu_sensor_broadcaster': 'active'})

    with pytest.raises(RuntimeError, match='imu_sensor_broadcaster.*inactive'):
        require_active_imu_controller({'imu_sensor_broadcaster': 'inactive'})

    with pytest.raises(RuntimeError, match='imu_sensor_broadcaster.*missing'):
        require_active_imu_controller({})


def test_imu_stream_requires_multiple_fresh_and_increasing_samples():
    validate_imu_samples([(1.0, 10.0), (1.1, 10.1), (1.2, 10.2)], now=10.3)

    with pytest.raises(RuntimeError, match='at least 3'):
        validate_imu_samples([(1.0, 10.0), (1.1, 10.1)], now=10.2)

    with pytest.raises(RuntimeError, match='strictly increasing'):
        validate_imu_samples([(1.0, 10.0), (1.0, 10.1), (1.2, 10.2)], now=10.3)

    with pytest.raises(RuntimeError, match='gap'):
        validate_imu_samples([(1.0, 10.0), (1.1, 10.1), (1.2, 11.0)], now=11.1)

    with pytest.raises(RuntimeError, match='stale'):
        validate_imu_samples([(1.0, 10.0), (1.1, 10.1), (1.2, 10.2)], now=11.0)

    with pytest.raises(RuntimeError, match='received continuously'):
        validate_imu_samples([(1.0, 10.0), (1.1, 10.0), (1.2, 10.1)], now=10.2,
                             max_age=2.0)

    with pytest.raises(RuntimeError, match='receipt gap'):
        validate_imu_samples([(1.0, 10.0), (1.1, 10.1), (1.2, 11.0)], now=11.1)

    validate_imu_samples(deque([(2.0, 20.0), (2.1, 20.1), (2.2, 20.2)]), now=20.3)


def test_go2_manifest_declares_both_runtime_controller_plugins():
    from pathlib import Path
    from xml.etree import ElementTree

    package_xml = Path(__file__).parents[1] / 'package.xml'
    root = ElementTree.parse(package_xml).getroot()
    dependencies = {item.text for item in root.findall('exec_depend')}
    assert 'gz_ros2_control' in dependencies
    assert 'imu_sensor_broadcaster' in dependencies
