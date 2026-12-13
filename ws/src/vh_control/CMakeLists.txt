# ==================================================================================================
# FILE: ws/src/vh_control/CMakeLists.txt
# BIG PICTURE:
#   Builds `vh_control_core` as a pure, position-independent C++17 library with ZERO `rclcpp` or
#   Gazebo linkage so every physics, kinematic and safety invariant can be fuzz-tested offline in
#   milliseconds via GoogleTest (`colcon test`), then linked directly into 1 kHz / 50 Hz nodes.
# ==================================================================================================

cmake_minimum_required(VERSION 3.16)
project(vh_control)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(vh_interfaces REQUIRED)

# 1. PURE SANS-I/O C++17 CORE LIBRARY (ZERO ROS RUNTIME DEPENDENCY) ================================
add_library(vh_control_core STATIC
  src/core/system_config.cpp
)
target_compile_features(vh_control_core PUBLIC cxx_std_17)
set_target_properties(vh_control_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(vh_control_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

install(
  DIRECTORY include/
  DESTINATION include
)
install(
  TARGETS vh_control_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

# 2. C++17 GOOGLETEST SUITE =======================================================================
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_contracts_config
    test/test_contracts_config.cpp
  )
  target_link_libraries(test_contracts_config vh_control_core)
  ament_target_dependencies(test_contracts_config vh_interfaces)
  target_compile_definitions(test_contracts_config PRIVATE
    VH_SPEC_TOML_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../vh_vla/config/system_spec.toml"
  )
endif()

ament_export_include_directories(include)
ament_export_libraries(vh_control_core)
ament_package()