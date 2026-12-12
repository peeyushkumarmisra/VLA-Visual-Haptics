# ==================================================================================================
# FILE: ws/src/vh_interfaces/CMakeLists.txt
# BIG PICTURE:
#   Generates C++17 (`vh_interfaces::msg::*`, `vh_interfaces::srv::*`) and Python bindings from our
#   `.msg` and `.srv` contracts, and runs an automated `colcon test` check proving 1-for-1 enum
#   parity between ROS 2 wire constants and `vh_vla/core/contracts.py`.
# ==================================================================================================

cmake_minimum_required(VERSION 3.16)
project(vh_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ProbeObservation.msg"
  "msg/DesiredAction.msg"
  "msg/ExecutorStatus.msg"
  "srv/StartEpisode.srv"
  DEPENDENCIES std_msgs
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_interfaces test/test_interfaces.py
    TIMEOUT 30
    ENV ROS_PYTHON_CHECK_FIELDS=1
  )
endif()

ament_export_dependencies(rosidl_default_runtime std_msgs)
ament_package()