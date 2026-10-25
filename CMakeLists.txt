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
    add_executable(errorhandling_tests tests/errorhandling.cpp)
    target_compile_features(errorhandling_tests PRIVATE cxx_std_23)
    add_test(NAME errorhandling COMMAND errorhandling_tests)
    add_executable(solverefficiency_tests tests/solverefficiency.cpp)
    target_compile_features(solverefficiency_tests PRIVATE cxx_std_23)
    add_test(NAME solverefficiency COMMAND solverefficiency_tests)
    add_executable(weightedbcr_tests tests/weightedbcr.cpp)
    target_compile_features(weightedbcr_tests PRIVATE cxx_std_23)
    add_test(NAME weightedbcr COMMAND weightedbcr_tests)
endif()

find_package(Doxygen QUIET)
if(DOXYGEN_FOUND)
    set(DOXYGEN_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/docs")
    set(DOXYGEN_GENERATE_LATEX NO)
    set(DOXYGEN_HAVE_DOT NO)
    set(DOXYGEN_EXTRACT_ALL YES)
    doxygen_add_docs(l0l2_docs
        l0l2/leastsquares/cycliccoordinatedescent
        l0l2/leastsquares/l2regressor
        l0l2/leastsquares/utils.hpp
        l0l2/version.hpp
        technicalreports/solver-performance.md
        COMMENT "Generate coordinate descent, ridge, and utility API documentation")
endif()
