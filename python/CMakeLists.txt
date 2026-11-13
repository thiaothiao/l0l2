find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
set(Python3_EXECUTABLE "${Python3_EXECUTABLE}" PARENT_SCOPE)
set(PYBIND11_FINDPYTHON ON)

execute_process(
    COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE PYBIND11_CMAKE_RESULT
    ERROR_QUIET
)
if(PYBIND11_CMAKE_RESULT EQUAL 0)
    list(PREPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
endif()

find_package(pybind11 CONFIG REQUIRED)
message(STATUS "Using pybind11 found at: ${pybind11_DIR}")

# Create Python module
pybind11_add_module(l0l2 MODULE pybindwrapper.cpp spca_common.cpp spca_float.cpp spca_double.cpp)
target_sources(l0l2 PRIVATE solver_enums.cpp)
foreach(solver_group diagnostics ccd point partition path otr bb)
    target_sources(l0l2 PRIVATE solver_${solver_group}_float.cpp solver_${solver_group}_double.cpp)
endforeach()
target_link_libraries(l0l2 PRIVATE l0l2::headers)
if(L0L2_BUILD_CARDINALITY)
    target_sources(l0l2 PRIVATE cardinality_common.cpp cardinality_float.cpp cardinality_double.cpp)
    target_link_libraries(l0l2 PRIVATE l0l2_cardinality_headers)
    target_compile_definitions(l0l2 PRIVATE L0L2_HAS_CARDINALITY=1)
endif()
if(MSVC)
    target_compile_options(l0l2 PRIVATE /bigobj)
endif()

# Needed for importing the "l0l2" module from the build directory
set(INIT_PY "${CMAKE_CURRENT_BINARY_DIR}/__init__.py")
if(NOT EXISTS ${INIT_PY})
    file(WRITE ${INIT_PY} "")
endif()

add_custom_command(TARGET l0l2 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE_DIR:l0l2>/$<TARGET_FILE_NAME:l0l2>
            ${CMAKE_CURRENT_BINARY_DIR}/$<TARGET_FILE_NAME:l0l2>
)

set_target_properties(l0l2 PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON)
