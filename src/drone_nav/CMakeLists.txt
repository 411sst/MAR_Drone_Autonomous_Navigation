cmake_minimum_required(VERSION 3.8)
project(drone_nav)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  launch
  urdf
  config
  maps
  scripts
  DESTINATION share/${PROJECT_NAME}/
)

install(PROGRAMS
  scripts/fake_drone_node.py
  scripts/waypoint_nav.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
