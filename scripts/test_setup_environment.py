import io
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import setup_environment


class SetupEnvironmentTests(unittest.TestCase):
    def test_installer_uses_committed_environment_manifest(self):
        manifest = json.loads(
            (Path(setup_environment.PROJECT_ROOT) / "repro/environment.json").read_text()
        )

        self.assertEqual(
            tuple(manifest["installer"]["apt_packages"]), setup_environment.CORE_APT_PACKAGES
        )
        self.assertEqual(
            manifest["installer"]["recommended_hardware"]["cpu_cores"], 8
        )
        self.assertIn("python3-opencv", manifest["installer"]["apt_packages"])
        self.assertIn("cv2", manifest["installer"]["system_python_modules"])

    def test_requirement_checker_finds_missing_and_wrong_versions(self):
        required = {
            "opencv-contrib-python": "4.11.0.86",
            "mediapipe": "0.10.32",
            "numpy": "1.26.4",
        }
        installed = {"opencv-contrib-python": "4.11.0.86", "numpy": "2.0.0"}

        self.assertEqual(
            setup_environment.missing_python_requirements(required, installed),
            ["mediapipe (缺少，要求 0.10.32)", "numpy (已安装 2.0.0，要求 1.26.4)"],
        )

    def test_virtual_environment_package_wins_over_system_site_package(self):
        installed = setup_environment.preferred_python_versions(
            [
                ("setuptools", "79.0.1"),
                ("setuptools", "68.1.2"),
                ("opencv-contrib-python", "4.11.0.86"),
            ]
        )

        self.assertEqual(installed["setuptools"], "79.0.1")
        self.assertEqual(installed["opencv-contrib-python"], "4.11.0.86")

    def test_missing_packages_ignores_installed_and_preserves_order(self):
        self.assertEqual(
            setup_environment.missing_packages(
                ["git", "cmake", "git", "python3-venv"],
                {"git", "python3-venv"},
            ),
            ["cmake"],
        )

    def test_core_profile_contains_project_build_dependencies(self):
        plan = setup_environment.installation_plan("core")

        self.assertIn("ros-jazzy-desktop", plan.apt_packages)
        self.assertIn("ros-jazzy-ros-gz", plan.apt_packages)
        self.assertTrue(plan.build_workspace)
        self.assertFalse(plan.install_perception)
        self.assertFalse(plan.install_rl)

    def test_full_profile_adds_optional_python_environments(self):
        plan = setup_environment.installation_plan("full")

        self.assertTrue(plan.install_perception)
        self.assertTrue(plan.install_rl)
        self.assertTrue(plan.build_workspace)

    def test_install_plan_says_existing_apt_packages_are_preserved(self):
        output = io.StringIO()
        setup_environment.print_plan(setup_environment.installation_plan("core"), output)

        self.assertIn("只安装尚未安装的项目", output.getvalue())
        self.assertIn("不会删除", output.getvalue())

    def test_resource_report_warns_below_recommended_limits(self):
        warnings = setup_environment.resource_warnings(
            architecture="x86_64", cpu_cores=4, ram_gib=8.0, disk_gib=20.0
        )

        self.assertEqual(len(warnings), 3)
        self.assertTrue(any("CPU" in warning for warning in warnings))
        self.assertTrue(any("内存" in warning for warning in warnings))
        self.assertTrue(any("磁盘" in warning for warning in warnings))

    def test_unsupported_architecture_is_reported_as_blocker(self):
        result = setup_environment.platform_support(
            os_id="ubuntu", os_version="24.04", architecture="aarch64"
        )

        self.assertFalse(result.supported)
        self.assertIn("x86_64", result.reason)

    def test_confirmation_requires_explicit_yes(self):
        self.assertTrue(setup_environment.confirm_install(io.StringIO("y\n")))
        self.assertTrue(setup_environment.confirm_install(io.StringIO("YES\n")))
        self.assertFalse(setup_environment.confirm_install(io.StringIO("\n")))
        self.assertFalse(setup_environment.confirm_install(io.StringIO("no\n")))

    def test_declined_installation_runs_no_commands(self):
        commands = []

        installed = setup_environment.run_installation(
            "core", confirmed=False, runner=lambda command: commands.append(command)
        )

        self.assertFalse(installed)
        self.assertEqual(commands, [])

    def test_failed_nvidia_probe_is_reported_as_unavailable_driver(self):
        output = io.StringIO()
        failure = subprocess.CompletedProcess(
            args=["nvidia-smi"], returncode=1, stdout="could not communicate with driver\n"
        )
        with (
            patch.object(setup_environment, "read_os_release", return_value={"ID": "ubuntu", "VERSION_ID": "24.04", "PRETTY_NAME": "Ubuntu 24.04"}),
            patch.object(setup_environment, "cpu_memory_disk", return_value=(8, 16.0, 60.0)),
            patch.object(setup_environment, "get_installed_packages", return_value=set(setup_environment.CORE_APT_PACKAGES)),
            patch.object(setup_environment, "command_exists", side_effect=lambda name: name in {"git", "colcon", "rosdep", "nvidia-smi"}),
            patch.object(setup_environment.subprocess, "run", return_value=failure),
        ):
            setup_environment.print_audit(output)

        self.assertIn("驱动未正常工作", output.getvalue())


if __name__ == "__main__":
    unittest.main()
