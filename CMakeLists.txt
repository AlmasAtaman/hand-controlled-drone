cmake_minimum_required(VERSION 3.10)
project(GestureDroneControl VERSION 1.0.0 LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler flags
if(MSVC)
    add_compile_options(/W4 /WX-)
else()
    add_compile_options(-Wall -Wextra -pedantic)
endif()

# Include directories
include_directories(${PROJECT_SOURCE_DIR}/src/cpp/include)

# Source files
set(CORE_SOURCES
    src/cpp/src/command_processor.cpp
    src/cpp/src/safety_controller.cpp
)

set(EXPORT_SOURCES
    src/cpp/src/c_exports.cpp
)

# Create shared library for Python ctypes
add_library(drone_control SHARED ${CORE_SOURCES} ${EXPORT_SOURCES})

# Define BUILDING_DRONE_CONTROL for DLL exports on Windows
target_compile_definitions(drone_control PRIVATE BUILDING_DRONE_CONTROL)

# Create static library for testing (links directly with C++ classes)
add_library(drone_control_static STATIC ${CORE_SOURCES})
target_compile_definitions(drone_control_static PRIVATE BUILDING_DRONE_CONTROL)

# Set library output properties
set_target_properties(drone_control PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 1
    PUBLIC_HEADER "src/cpp/include/command_processor.h;src/cpp/include/safety_controller.h"
)

# Install targets
install(TARGETS drone_control
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
    PUBLIC_HEADER DESTINATION include
)

# Enable testing
enable_testing()

# Find Google Test
find_package(GTest QUIET)

if(GTest_FOUND)
    message(STATUS "Google Test found - building tests")

    # Test executable
    add_executable(drone_tests
        tests/cpp/test_command_processor.cpp
        tests/cpp/test_safety_controller.cpp
    )

    # Link test executable with static library and GTest
    # Use static library to avoid DLL import/export issues in tests
    target_link_libraries(drone_tests
        drone_control_static
        GTest::GTest
        GTest::Main
    )

    # Add test
    add_test(NAME DroneControlTests COMMAND drone_tests)

    # Enable verbose test output
    set_tests_properties(DroneControlTests PROPERTIES
        ENVIRONMENT "GTEST_COLOR=1"
    )
else()
    message(WARNING "Google Test not found - tests will not be built")
    message(STATUS "To install Google Test on Windows:")
    message(STATUS "  vcpkg install gtest")
    message(STATUS "  cmake -DCMAKE_TOOLCHAIN_FILE=[vcpkg root]/scripts/buildsystems/vcpkg.cmake ..")
    message(STATUS "")
    message(STATUS "Or download from: https://github.com/google/googletest")
endif()

# Print build information
message(STATUS "")
message(STATUS "=== Gesture Drone Control C++ Build Configuration ===")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ Standard: C++${CMAKE_CXX_STANDARD}")
message(STATUS "Compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "Library output: ${CMAKE_BINARY_DIR}")
message(STATUS "Tests enabled: ${GTest_FOUND}")
message(STATUS "====================================================")
message(STATUS "")
