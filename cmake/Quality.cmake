# Optional project quality tooling. Normal builds remain uninstrumented.
option(L0L2_ENABLE_CPPCHECK "Add a compilation-database Cppcheck target" OFF)
option(L0L2_ENABLE_COVERAGE "Instrument native code with GCC/gcov coverage" OFF)
option(L0L2_ENABLE_FORMAT "Add clang-format 18 check targets" OFF)
set(L0L2_FORMAT_BASE "HEAD" CACHE STRING "Revision used by format-check for changed lines")
set(L0L2_CPPCHECK_JOBS "2" CACHE STRING "Maximum Cppcheck workers")
set(L0L2_CPPCHECK_FAIL_ON "error" CACHE STRING "Comma-separated Cppcheck severities that fail analysis")
set(L0L2_CPPCHECK_STD "c++20" CACHE STRING "Cppcheck parser standard (independent of the C++23 compiler standard)")
set(L0L2_CPPCHECK_LIBRARY "" CACHE FILEPATH "Optional additional Cppcheck library model")
set(L0L2_COVERAGE_MIN_LINE "0" CACHE STRING "Minimum native line coverage percentage")
set(L0L2_COVERAGE_MIN_BRANCH "0" CACHE STRING "Minimum native branch coverage percentage")

if(L0L2_ENABLE_CPPCHECK)
    if(NOT CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
        message(FATAL_ERROR "Cppcheck needs compile_commands.json. Use a separate Ninja or Makefiles build (see tools/quality.md).")
    endif()
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

function(l0l2_instrument_coverage target)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        message(FATAL_ERROR "L0L2_ENABLE_COVERAGE currently requires GCC/gcov. Use the Linux coverage CI job, WSL, or a separate GCC build; MSVC/Clang reports are not silently substituted.")
    endif()
    if(NOT BUILD_TESTING)
        message(FATAL_ERROR "Native coverage requires BUILD_TESTING=ON")
    endif()
    target_compile_options(${target} INTERFACE --coverage -O0 -g1 -fprofile-abs-path -fprofile-update=atomic)
    target_link_options(${target} INTERFACE --coverage)
    if(MINGW)
        target_compile_options(${target} INTERFACE -Wa,-mbig-obj)
    endif()
endfunction()

function(l0l2_add_quality_targets)
    if(NOT L0L2_ENABLE_CPPCHECK AND NOT L0L2_ENABLE_COVERAGE AND NOT L0L2_ENABLE_FORMAT)
        return()
    endif()
    if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
        message(FATAL_ERROR "Quality tooling requires a dedicated out-of-source build directory")
    endif()
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    if(L0L2_ENABLE_FORMAT)
        find_program(L0L2_CLANG_FORMAT_EXECUTABLE NAMES clang-format-18 clang-format REQUIRED)
        if(BUILD_TESTING)
            add_test(NAME format_tools
                COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/test_format.py"
                    --tool "${L0L2_CLANG_FORMAT_EXECUTABLE}")
        endif()
        add_custom_target(format-check
            COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/check_format.py"
                --tool "${L0L2_CLANG_FORMAT_EXECUTABLE}" --base "${L0L2_FORMAT_BASE}"
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" USES_TERMINAL VERBATIM)
        add_custom_target(format-check-all
            COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/check_format.py"
                --tool "${L0L2_CLANG_FORMAT_EXECUTABLE}" --all
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" USES_TERMINAL VERBATIM)
    endif()
    if(BUILD_TESTING)
        add_test(NAME quality_tools COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/test_quality_tools.py")
    endif()
    if(L0L2_ENABLE_CPPCHECK)
        find_program(L0L2_CPPCHECK_EXECUTABLE NAMES cppcheck REQUIRED)
        set(cppcheck_library_args)
        if(L0L2_CPPCHECK_LIBRARY)
            list(APPEND cppcheck_library_args --library "${L0L2_CPPCHECK_LIBRARY}")
        endif()
        add_custom_target(cppcheck
            COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/quality.py" cppcheck
                --root "${PROJECT_SOURCE_DIR}" --build "${PROJECT_BINARY_DIR}"
                --tool "${L0L2_CPPCHECK_EXECUTABLE}" --jobs "${L0L2_CPPCHECK_JOBS}"
                --fail-on "${L0L2_CPPCHECK_FAIL_ON}" --standard "${L0L2_CPPCHECK_STD}" ${cppcheck_library_args}
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" USES_TERMINAL VERBATIM
            COMMENT "Analyze compilation commands with Cppcheck and retain XML/text diagnostics")
    endif()
    if(L0L2_ENABLE_COVERAGE)
        find_program(L0L2_GCOV_EXECUTABLE NAMES gcov REQUIRED)
        set(coverage_dependencies ${L0L2_TEST_TARGETS})
        if(L0L2_BUILD_PYTHON)
            list(APPEND coverage_dependencies l0l2)
        endif()
        add_custom_target(coverage
            COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/quality.py" coverage
                --root "${PROJECT_SOURCE_DIR}" --build "${PROJECT_BINARY_DIR}"
                --ctest "${CMAKE_CTEST_COMMAND}" --config "$<CONFIG>"
                --gcov "${L0L2_GCOV_EXECUTABLE}"
                --minimum-line "${L0L2_COVERAGE_MIN_LINE}" --minimum-branch "${L0L2_COVERAGE_MIN_BRANCH}"
            DEPENDS ${coverage_dependencies}
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" USES_TERMINAL VERBATIM
            COMMENT "Reset native counters, run all configured tests, and generate gcovr reports")
    endif()
endfunction()
