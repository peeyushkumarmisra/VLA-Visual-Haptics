# CMakeLists.txt: installs the robot and block models and runs their checks.

# --- Project ---
cmake_minimum_required(VERSION 3.16)
project(vh_description)

# --- Dependencies ---
find_package(ament_cmake REQUIRED)

# --- Install ---
install(
    DIRECTORY urdf
    DESTINATION share/${PROJECT_NAME}
)

# --- Tests ---
if(BUILD_TESTING)
    find_package(ament_cmake_pytest REQUIRED)
    ament_add_pytest_test(test_description test/test_description.py
        TIMEOUT 30
    )
endif()

# --- Export ---
ament_package()
