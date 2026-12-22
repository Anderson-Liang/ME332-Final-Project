cmake_minimum_required(VERSION 3.16)
project(me332_physics_lidar LANGUAGES CXX)

find_package(gz_sim_vendor REQUIRED)
find_package(gz_plugin_vendor REQUIRED)
find_package(gz_transport_vendor REQUIRED)
find_package(gz_msgs_vendor REQUIRED)
find_package(gz-sim REQUIRED)
find_package(gz-plugin REQUIRED COMPONENTS register)
find_package(gz-transport REQUIRED)
find_package(gz-msgs REQUIRED)

add_library(me332_physics_lidar SHARED physics_lidar.cpp)
target_compile_features(me332_physics_lidar PRIVATE cxx_std_17)
target_link_libraries(me332_physics_lidar PRIVATE
  gz-sim::gz-sim gz-plugin::register gz-transport::gz-transport gz-msgs::gz-msgs)
