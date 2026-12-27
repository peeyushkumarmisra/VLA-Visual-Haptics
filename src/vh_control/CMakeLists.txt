# CMakeLists.txt: builds vh_control_core, 1 kHz gripper plugin, 50 Hz executor node and GTests.

# --- Project ---
cmake_minimum_required(VERSION 3.16)
project(vh_control)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# --- Dependencies ---
find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(controller_interface REQUIRED)
find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(urdfdom_headers REQUIRED)
find_package(urdfdom REQUIRED)
find_package(vh_interfaces REQUIRED)

# --- Core library (no ROS runtime dependency) ---
add_library(vh_control_core SHARED
    src/core/system_config.cpp
    src/core/urdf_kinematics.cpp
    src/core/haptic_tracker.cpp
    src/core/simplex_shield.cpp
    src/core/expert_fsm.cpp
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

# --- 1 kHz ros2_control gripper centering plugin ---
add_library(vh_gripper_centering_controller SHARED
    src/controllers/gripper_centering_controller.cpp
)
target_compile_features(vh_gripper_centering_controller PUBLIC cxx_std_17)
target_include_directories(vh_gripper_centering_controller PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(vh_gripper_centering_controller vh_control_core)
ament_target_dependencies(vh_gripper_centering_controller
    controller_interface
    hardware_interface
    pluginlib
    rclcpp
    rclcpp_lifecycle
    std_msgs
)
pluginlib_export_plugin_description_file(
    controller_interface
    gripper_centering_controller.xml
)

# --- 50 Hz unified Simplex executor node ---
add_executable(simplex_executor_node
    src/nodes/simplex_executor_node.cpp
)
target_compile_features(simplex_executor_node PUBLIC cxx_std_17)
target_link_libraries(simplex_executor_node vh_control_core)
ament_target_dependencies(simplex_executor_node
    builtin_interfaces
    rclcpp
    sensor_msgs
    std_msgs
    trajectory_msgs
    vh_interfaces
)

# --- Install ---
install(
    DIRECTORY include/
    DESTINATION include
)
install(
    TARGETS vh_control_core vh_gripper_centering_controller
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(
    TARGETS simplex_executor_node
    DESTINATION lib/${PROJECT_NAME}
)

# --- Tests ---
if(BUILD_TESTING)
    # --- Test: enums and config loader ---
    find_package(ament_cmake_gtest REQUIRED)
    set(VH_PARAMS_YAML "${CMAKE_CURRENT_SOURCE_DIR}/../../params.yaml")

    ament_add_gtest(test_contracts_config
        test/test_contracts_config.cpp
    )
    target_link_libraries(test_contracts_config vh_control_core)
    ament_target_dependencies(test_contracts_config vh_interfaces)
    target_compile_definitions(test_contracts_config PRIVATE
        VH_PARAMS_YAML_PATH="${VH_PARAMS_YAML}"
    )

    # --- Test: URDF expansion for kinematics, shield and fuzz suites ---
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
        COMMENT "Expanding real vh_description Xacro into URDF for C++17 control tests"
        VERBATIM
    )
    add_custom_target(vh_expanded_test_urdf DEPENDS "${VH_EXPANDED_URDF}")

    foreach(TEST_NAME test_urdf_kinematics test_haptics_and_shield test_expert_and_fuzz
            test_shadow_expert)
        ament_add_gtest(${TEST_NAME} test/${TEST_NAME}.cpp)
        add_dependencies(${TEST_NAME} vh_expanded_test_urdf)
        target_link_libraries(${TEST_NAME} vh_control_core)
        target_compile_definitions(${TEST_NAME} PRIVATE
            VH_TEST_URDF_PATH="${VH_EXPANDED_URDF}"
            VH_PARAMS_YAML_PATH="${VH_PARAMS_YAML}"
        )
    endforeach()
endif()

# --- Export ---
ament_export_include_directories(include)
ament_export_libraries(vh_control_core vh_gripper_centering_controller)
ament_export_dependencies(
    controller_interface
    eigen3_cmake_module
    Eigen3
    hardware_interface
    pluginlib
    rclcpp
    rclcpp_lifecycle
    std_msgs
)
ament_package()
