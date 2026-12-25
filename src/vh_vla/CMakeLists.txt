# CMakeLists.txt: installs vh_vla Python package, params.yaml, sim assets, CLI nodes and tests.

# --- Project ---
cmake_minimum_required(VERSION 3.22)
project(vh_vla)

# --- Dependencies ---
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# --- Python package ---
ament_python_install_package(${PROJECT_NAME})

# --- Scripts ---
# file(CHMOD) resolves relative paths against the build folder, so they must be absolute
file(
    CHMOD
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/arena_supervisor.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/audit_dataset.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/onnx_policy_client.py"
    PERMISSIONS
        OWNER_READ OWNER_WRITE OWNER_EXECUTE
        GROUP_READ GROUP_EXECUTE
        WORLD_READ WORLD_EXECUTE
)

# --- Install ---
install(
    DIRECTORY config launch worlds
    DESTINATION share/${PROJECT_NAME}
)
# install repository-root params.yaml so installed launch and ROS nodes find one source of truth
install(
    FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../params.yaml"
    DESTINATION share/${PROJECT_NAME}/config
)
install(
    PROGRAMS
        scripts/arena_supervisor.py
        scripts/audit_dataset.py
        scripts/onnx_policy_client.py
    DESTINATION lib/${PROJECT_NAME}
)

# --- Tests ---
if(BUILD_TESTING)
    find_package(ament_cmake_pytest REQUIRED)
    ament_add_pytest_test(test_contracts test/test_contracts.py
        APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
        ENV ROS_PYTHON_CHECK_FIELDS=1
        TIMEOUT 30
    )
    ament_add_pytest_test(test_ml_pipeline test/test_ml_pipeline.py
        APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
        ENV ROS_PYTHON_CHECK_FIELDS=1
        TIMEOUT 60
    )
    ament_add_pytest_test(test_arena_supervisor test/test_arena_supervisor.py
        APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}:${CMAKE_CURRENT_SOURCE_DIR}/scripts
        TIMEOUT 30
    )
endif()

# --- Export ---
ament_package()
