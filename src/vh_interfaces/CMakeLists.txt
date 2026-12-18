# CMakeLists.txt: generates the C++ and Python code for our messages and service.

# --- Project ---
cmake_minimum_required(VERSION 3.16)
project(vh_interfaces)

# --- Dependencies ---
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

# --- Messages and service ---
rosidl_generate_interfaces(${PROJECT_NAME}
    "msg/ProbeObservation.msg"
    "msg/DesiredAction.msg"
    "msg/ExecutorStatus.msg"
    "srv/StartEpisode.srv"
    DEPENDENCIES std_msgs
)

# --- Tests ---
if(BUILD_TESTING)
    find_package(ament_cmake_pytest REQUIRED)
    # the ENV line turns on array size checks in Python messages
    ament_add_pytest_test(test_interfaces test/test_interfaces.py
        APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/../vh_vla
        TIMEOUT 30
        ENV ROS_PYTHON_CHECK_FIELDS=1
    )
endif()

# --- Export ---
ament_export_dependencies(rosidl_default_runtime std_msgs)
ament_package()
