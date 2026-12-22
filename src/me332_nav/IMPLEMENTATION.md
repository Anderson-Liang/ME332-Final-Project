# Maze navigation implementation

The course demonstration starts with Go2 at (0.8, 0.8) in a known 4 × 4 maze. A* plans a route from its measured odometry position to the pickup dock. A feedback controller commands forward velocity and yaw rate at each waypoint. The final approach aligns the robot for the arm.

1. Specify the 16 accessible cells, walls, pickup dock and cubes in the course maze data. Check the planned path against the generated collision walls and verify the staircase dimensions independently.
2. Test path search, heading wrap and full-route feedback with a kinematic plant. Test Gazebo world reproducibility by building both worlds from their source geometry and comparing the installed SDF files.
3. Register the navigation node and Gazebo worlds as an ament Python package. Verify the ROS interfaces and actual Go2 motion on the Ubuntu simulator.
