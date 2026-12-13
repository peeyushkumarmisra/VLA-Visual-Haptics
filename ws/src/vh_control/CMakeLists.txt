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
find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(urdfdom_headers REQUIRED)
find_package(urdfdom REQUIRED)
find_package(vh_interfaces REQUIRED)

# 1. PURE SANS-I/O C++17 CORE LIBRARY (ZERO ROS RUNTIME DEPENDENCY) ================================
add_library(vh_control_core STATIC
  src/core/system_config.cpp
  src/core/urdf_kinematics.cpp
)
target_compile_features(vh_control_core PUBLIC cxx_std_17)
target_include_directories(vh_control_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(vh_control_core PUBLIC Eigen3::Eigen)

if(TARGET urdfdom::urdf_parser)
  target_link_libraries(vh_control_core PRIVATE urdfdom::urdf_parser)
elseif(TARGET urdfdom::urdfdom_model)
  target_link_libraries(vh_control_core PRIVATE urdfdom::urdfdom_model)
else()
  target_include_directories(vh_control_core PRIVATE
    ${urdfdom_INCLUDE_DIRS}
    ${urdfdom_headers_INCLUDE_DIRS}
  )
  target_link_libraries(vh_control_core PRIVATE ${urdfdom_LIBRARIES})
endif()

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
  # Step 4 test: Contracts, wire-enum parity & zero-default `system_spec.toml` loader.
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_contracts_config
    test/test_contracts_config.cpp
  )
  target_link_libraries(test_contracts_config vh_control_core)
  ament_target_dependencies(test_contracts_config vh_interfaces)
  target_compile_definitions(test_contracts_config PRIVATE
    VH_SPEC_TOML_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../vh_vla/config/system_spec.toml"
  )

  # Step 5 test: Expand real `vh_description` Xacro -> URDF and test SE(3) FK, Jacobian, IK & Shield
  find_program(VH_XACRO_BIN xacro REQUIRED)
  set(VH_ROBOT_XACRO
    "${CMAKE_CURRENT_SOURCE_DIR}/../vh_description/urdf/open_manipulator_dual_cam.urdf.xacro"
  )
  set(VH_ARM_XACRO
    "${CMAKE_CURRENT_SOURCE_DIR}/../vh_description/urdf/open_manipulator_x_arm.urdf.xacro"
  )
  set(VH_EXPANDED_URDF "${CMAKE_CURRENT_BINARY_DIR}/open_manipulator_dual_cam.urdf")

  add_custom_command(
    OUTPUT "${VH_EXPANDED_URDF}"
    COMMAND "${VH_XACRO_BIN}" "${VH_ROBOT_XACRO}" -o "${VH_EXPANDED_URDF}"
    DEPENDS "${VH_ROBOT_XACRO}" "${VH_ARM_XACRO}"
    COMMENT "Expanding real vh_description Xacro into URDF for C++17 kinematics tests"
    VERBATIM
  )
  add_custom_target(vh_expanded_test_urdf DEPENDS "${VH_EXPANDED_URDF}")

  ament_add_gtest(test_urdf_kinematics
    test/test_urdf_kinematics.cpp
  )
  add_dependencies(test_urdf_kinematics vh_expanded_test_urdf)
  target_link_libraries(test_urdf_kinematics vh_control_core)
  target_compile_definitions(test_urdf_kinematics PRIVATE
    VH_TEST_URDF_PATH="${VH_EXPANDED_URDF}"
    VH_SPEC_TOML_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../vh_vla/config/system_spec.toml"
  )
endif()

ament_export_include_directories(include)
ament_export_libraries(vh_control_core)
ament_export_libraries(vh_control_core)
ament_export_dependencies(eigen3_cmake_module Eigen3)
ament_package()