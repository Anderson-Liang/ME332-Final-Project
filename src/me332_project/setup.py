from glob import glob

from setuptools import find_packages, setup


setup(
    name='me332_project',
    version='0.1.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/me332_project']),
        ('share/me332_project', ['package.xml']),
        ('share/me332_project/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    license='Apache-2.0',
    entry_points={'console_scripts': ['mission = me332_project.mission:main']},
)
