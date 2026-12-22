cmake_minimum_required(VERSION 3.8)
project(me332_go2)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(gz_sim_vendor REQUIRED)
find_package(gz_plugin_vendor REQUIRED)
find_package(gz-sim REQUIRED)
find_package(gz-plugin REQUIRED COMPONENTS register)

add_library(me332_balance_assist SHARED src/balance_assist.cpp)
target_compile_features(me332_balance_assist PRIVATE cxx_std_17)
target_link_libraries(me332_balance_assist PRIVATE gz-sim::gz-sim gz-plugin::register)
add_library(me332_rl_contacts SHARED src/rl_contacts.cpp)
target_compile_features(me332_rl_contacts PRIVATE cxx_std_17)
target_link_libraries(me332_rl_contacts PRIVATE gz-sim::gz-sim gz-plugin::register)
install(TARGETS me332_balance_assist me332_rl_contacts LIBRARY DESTINATION lib)

ament_python_install_package(${PROJECT_NAME})
file(COPY scripts/base_adapter scripts/champ_adapter scripts/champ_joint_handoff scripts/stair_gait DESTINATION ${CMAKE_CURRENT_BINARY_DIR}
  FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
install(PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/base_adapter ${CMAKE_CURRENT_BINARY_DIR}/champ_adapter ${CMAKE_CURRENT_BINARY_DIR}/champ_joint_handoff ${CMAKE_CURRENT_BINARY_DIR}/stair_gait
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch urdf DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  file(GLOB go2_test_files CONFIGURE_DEPENDS test/test_*.py)
  foreach(test_file ${go2_test_files})
    get_filename_component(test_name ${test_file} NAME_WE)
    ament_add_pytest_test(${test_name} ${test_file}
      TIMEOUT 180
      APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR})
  endforeach()
endif()

ament_package()
