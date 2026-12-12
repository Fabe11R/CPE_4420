cmake_minimum_required(VERSION 3.10)
project(OpenCV_Project LANGUAGES CXX)


set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")


# Find OpenCV package
find_package(OpenCV REQUIRED)

# benchmark version (threaded)
add_executable(benchmark benchmark.cpp)
target_include_directories(benchmark PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(benchmark PRIVATE ${OpenCV_LIBS} m)

# CPU version (threaded)
add_executable(cpu cpu.cpp)
target_include_directories(cpu PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(cpu PRIVATE ${OpenCV_LIBS} m)


# GPU version (OpenGL ES 3.1 compute shaders)
add_executable(gpu gpu.cpp)
target_include_directories(gpu PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(gpu PRIVATE ${OpenCV_LIBS} EGL GLESv2 m)