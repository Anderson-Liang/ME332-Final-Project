from setuptools import find_packages, setup


setup(
    name='me332_interaction', version='0.1.0', packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/me332_interaction']),
        ('share/me332_interaction', ['package.xml']),
    ],
    install_requires=['setuptools'],
    tests_require=['pytest'],
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'transport_mission=me332_interaction.transport:main',
        'gesture_motion=me332_interaction.motion:main',
        'speech_input=me332_interaction.speech:main',
        'gesture_input=me332_interaction.gesture:main',
        'gesture_tap_input=me332_interaction.gesture_tap_input:main',
        'gesture_tap_train=me332_interaction.gesture_tap_train:main',
        'gesture_tap_capture=me332_interaction.gesture_tap_capture:main',
        'gesture_tap_record_ui=me332_interaction.gesture_tap_record_ui:main',
        'gesture_tap_preview=me332_interaction.gesture_tap_preview:main',
        'gesture_areslstm_train=me332_interaction.gesture_areslstm_train:main',
        'gesture_areslstm_preview=me332_interaction.gesture_areslstm_preview:main',
        'gesture_areslstm_right_train=me332_interaction.gesture_areslstm_right_train:main',
    ]},
)
