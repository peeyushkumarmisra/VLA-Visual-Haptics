# CMakeLists.txt: builds vh_control_core, a C++17 library without ROS, and its GTest tests.

# --- Project ---
cmake_minimum_required(VERSION 3.16)
project(vh_control)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# --- Dependencies ---
find_package(ament_cmake REQUIRED)
find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(urdfdom_headers REQUIRED)
find_package(urdfdom REQUIRED)
find_package(vh_interfaces REQUIRED)

# --- Library ---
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

# the urdfdom target name differs between versions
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

# --- Install ---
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

# --- Tests ---
if(BUILD_TESTING)
    # --- Test: enums and config loader ---
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(test_contracts_config
        test/test_contracts_config.cpp
    )
    target_link_libraries(test_contracts_config vh_control_core)
    ament_target_dependencies(test_contracts_config vh_interfaces)
    target_compile_definitions(test_contracts_config PRIVATE
        VH_SPEC_TOML_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../vh_vla/config/system_spec.toml"
    )

    # --- Test: kinematics on the real URDF ---
    find_program(VH_XACRO_BIN xacro REQUIRED)
    set(VH_ROBOT_XACRO
        "${CMAKE_CURRENT_SOURCE_DIR}/../vh_description/urdf/open_manipulator_dual_cam.urdf.xacro"
    )
    set(VH_ARM_XACRO
        "${CMAKE_CURRENT_SOURCE_DIR}/../vh_description/urdf/open_manipulator_x_arm.urdf.xacro"
    )
    set(VH_EXPANDED_URDF "${CMAKE_CURRENT_BINARY_DIR}/open_manipulator_dual_cam.urdf")

    # xacro to URDF, again whenever a xacro file changes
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

# --- Export ---
ament_export_include_directories(include)
ament_export_libraries(vh_control_core)
ament_export_libraries(vh_control_core)
ament_export_dependencies(eigen3_cmake_module Eigen3)
ament_package()
