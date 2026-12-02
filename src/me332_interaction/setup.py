from setuptools import find_packages, setup


setup(
    name='me332_interaction', version='0.1.0', packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/me332_interaction']),
        ('share/me332_interaction', ['package.xml']),
    ],
    install_requires=['setuptools'],
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'transport_mission=me332_interaction.transport:main',
        'gesture_motion=me332_interaction.motion:main',
        'speech_input=me332_interaction.speech:main',
        'gesture_input=me332_interaction.gesture:main',
    ]},
)
