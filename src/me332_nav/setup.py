from glob import glob

from setuptools import find_packages, setup


package_name = "me332_nav"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml", "README.md"]),
        (f"share/{package_name}/config", glob("config/*.json")),
        (f"share/{package_name}/worlds", glob("worlds/*.sdf")),
    ],
    install_requires=["setuptools"],
    tests_require=["pytest"],
    maintainer="ME332 project team",
    maintainer_email="robotics@example.invalid",
    description="Course Gazebo worlds and Go2 maze navigation",
    license="Apache-2.0",
    entry_points={"console_scripts": [
        "navigator=me332_nav.navigator:main",
        "stairs_navigator=me332_nav.stairs_navigator:main",
    ]},
)
