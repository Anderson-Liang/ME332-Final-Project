cmake_minimum_required(VERSION 3.16)
project(me332_arm)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(gz_sim_vendor REQUIRED)
find_package(gz_plugin_vendor REQUIRED)
find_package(gz-sim REQUIRED)
find_package(gz-plugin REQUIRED COMPONENTS register)

add_library(me332_gripper SHARED src/grasp_system.cpp)
target_compile_features(me332_gripper PRIVATE cxx_std_17)
target_link_libraries(me332_gripper PRIVATE gz-sim::gz-sim gz-plugin::register)

install(TARGETS me332_gripper LIBRARY DESTINATION lib)
ament_python_install_package(${PROJECT_NAME})
file(COPY scripts/arm_node DESTINATION ${CMAKE_CURRENT_BINARY_DIR}
  FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
install(PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/arm_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch urdf DESTINATION share/${PROJECT_NAME})
ament_environment_hooks(hooks/gazebo_paths.dsv.in)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(kinematics test/test_kinematics.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR})
  ament_add_pytest_test(target_configuration test/test_target_configuration.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR})
  ament_add_pytest_test(grasp_target_names test/test_grasp_target_names.py)
  ament_add_pytest_test(cargo_deposit test/test_cargo_deposit.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR})
  ament_add_pytest_test(cylinder_grasp test/test_cylinder_grasp.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR})
  ament_add_pytest_test(grasp_policy test/test_grasp_policy.py)
endif()

ament_package()
