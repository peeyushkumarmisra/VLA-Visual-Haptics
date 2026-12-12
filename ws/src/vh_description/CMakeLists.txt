# ==================================================================================================
# FILE: ws/src/vh_description/CMakeLists.txt
# BIG PICTURE:
#   Installs our modular `.urdf.xacro` and `.sdf.xacro` models into the ROS 2 share index and
#   wires an automated `colcon test` suite that expands every Xacro and audits kinematic tree
#   connectivity, TCP frames, rigid-body inertia tensors and `system_spec.toml` consistency.
# ==================================================================================================

cmake_minimum_required(VERSION 3.16)
project(vh_description)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY urdf
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_description test/test_description.py
    TIMEOUT 30
  )
endif()

ament_package()