cmake_minimum_required(VERSION 3.20 FATAL_ERROR)
project(vectis_jolt_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/lib")

# Configure JoltPhysics v5.7.0 deterministically for Vectis V0.3.
# Options passed from build.rs via -D override these defaults.
option(DOUBLE_PRECISION "Use double precision world coordinates in Jolt" ON)
option(CROSS_PLATFORM_DETERMINISTIC "Enable cross-platform deterministic simulation" ON)
option(USE_STATIC_MSVC_RUNTIME_LIBRARY "Use static MSVC CRT (/MT)" OFF)

set(INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
set(FLOATING_POINT_EXCEPTIONS_ENABLED OFF CACHE BOOL "" FORCE)
set(GENERATE_DEBUG_SYMBOLS OFF CACHE BOOL "" FORCE)
set(ENABLE_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
set(ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(ENABLE_OBJECT_STREAM OFF CACHE BOOL "" FORCE)
set(DEBUG_RENDERER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(DEBUG_RENDERER_IN_DISTRIBUTION OFF CACHE BOOL "" FORCE)
set(PROFILER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(PROFILER_IN_DISTRIBUTION OFF CACHE BOOL "" FORCE)
set(USE_ASSERTS OFF CACHE BOOL "" FORCE)
set(CPP_EXCEPTIONS_ENABLED OFF CACHE BOOL "" FORCE)
set(CPP_RTTI_ENABLED OFF CACHE BOOL "" FORCE)
set(JPH_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(JPH_USE_DX12 OFF CACHE BOOL "" FORCE)
set(JPH_USE_VK OFF CACHE BOOL "" FORCE)
set(JPH_USE_MTL OFF CACHE BOOL "" FORCE)
set(JPH_USE_CPU_COMPUTE OFF CACHE BOOL "" FORCE)

add_subdirectory(
    "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/JoltPhysics/Build"
    "${CMAKE_CURRENT_BINARY_DIR}/jolt-build"
)

add_library(vectis_jolt_bridge STATIC
    vectis_jolt_bridge.h
    vectis_jolt_bridge.cpp
)

target_link_libraries(vectis_jolt_bridge PRIVATE Jolt::Jolt)

if (MSVC)
    target_compile_options(vectis_jolt_bridge PRIVATE
        /W4
        /WX
        /GR-
        /Zc:__cplusplus
        /fp:precise
        /wd4530
        /wd4577
    )
    # Match Jolt's no-exceptions compile setting cleanly on MSVC.
    string(REPLACE "/EHsc" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
else()
    target_compile_options(vectis_jolt_bridge PRIVATE
        -Wall
        -Wextra
        -Werror
        -fno-rtti
        -fno-exceptions
        -ffp-contract=off
    )
endif()
