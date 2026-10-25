cmake_minimum_required(VERSION 4.1)
project(l0l2 CXX)

message(STATUS "Using openMP")
find_package(OpenMP REQUIRED) 
if(OpenMP_CXX_FOUND)
	link_libraries(OpenMP::OpenMP_CXX)
endif()

add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
add_compile_definitions(_SILENCE_ALL_CXX23_DEPRECATION_WARNINGS)

message(STATUS "Using Eigen3")
message(STATUS "Using thread-pool")
include_directories(${PROJECT_SOURCE_DIR} "$ENV{EIGEN3_INCLUDE_DIR}" "$ENV{THREAD_POOL_INCLUDE_DIR}")

# Add the subdirectories
add_subdirectory(examples)
add_subdirectory(python)

include(CTest)
if(BUILD_TESTING)
    add_executable(weightedbcr_tests tests/weightedbcr.cpp)
    target_compile_features(weightedbcr_tests PRIVATE cxx_std_23)
    add_test(NAME weightedbcr COMMAND weightedbcr_tests)
endif()
