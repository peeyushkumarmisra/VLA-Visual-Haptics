# CMakeLists.txt: builds vh_hsv_probe_geometry, dual_cam_perception_node and OpenCV GTests.

# --- Project ---
cmake_minimum_required(VERSION 3.16)
project(vh_perception)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# --- Dependencies ---
find_package(ament_cmake REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(message_filters REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(vh_control REQUIRED)
find_package(vh_interfaces REQUIRED)

# --- Pure OpenCV geometry library (no ROS runtime dependency) ---
add_library(vh_hsv_probe_geometry SHARED
    src/hsv_probe_geometry.cpp
)
target_compile_features(vh_hsv_probe_geometry PUBLIC cxx_std_17)
target_include_directories(vh_hsv_probe_geometry PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(vh_hsv_probe_geometry PUBLIC
    ${OpenCV_LIBRARIES}
)
ament_target_dependencies(vh_hsv_probe_geometry PUBLIC
    vh_control
)

# --- Single-process zero-copy stitcher and probe ROS 2 node ---
add_executable(dual_cam_perception_node
    src/dual_cam_perception_node.cpp
)
target_compile_features(dual_cam_perception_node PUBLIC cxx_std_17)
target_link_libraries(dual_cam_perception_node vh_hsv_probe_geometry)
ament_target_dependencies(dual_cam_perception_node
    cv_bridge
    message_filters
    rclcpp
    sensor_msgs
    std_msgs
    vh_control
    vh_interfaces
)

# --- Install ---
install(
    DIRECTORY include/
    DESTINATION include
)
install(
    TARGETS vh_hsv_probe_geometry
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(
    TARGETS dual_cam_perception_node
    DESTINATION lib/${PROJECT_NAME}
)

# --- Tests ---
if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    set(VH_PARAMS_YAML "${CMAKE_CURRENT_SOURCE_DIR}/../../params.yaml")

    ament_add_gtest(test_hsv_probe_geometry
        test/test_hsv_probe_geometry.cpp
    )
    target_link_libraries(test_hsv_probe_geometry vh_hsv_probe_geometry)
    target_compile_definitions(test_hsv_probe_geometry PRIVATE
        VH_PARAMS_YAML_PATH="${VH_PARAMS_YAML}"
    )
endif()

# --- Export ---
ament_export_include_directories(include)
ament_export_libraries(vh_hsv_probe_geometry)
ament_package()
