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
install(TARGETS me332_balance_assist LIBRARY DESTINATION lib)

ament_python_install_package(${PROJECT_NAME})
file(COPY scripts/base_adapter scripts/stair_gait DESTINATION ${CMAKE_CURRENT_BINARY_DIR}
  FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
install(PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/base_adapter ${CMAKE_CURRENT_BINARY_DIR}/stair_gait
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch urdf DESTINATION share/${PROJECT_NAME})

ament_package()
