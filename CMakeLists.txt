cmake_minimum_required(VERSION 3.20)
project(l0l2 CXX)
set(CMAKE_CXX_EXTENSIONS OFF)

option(L0L2_BUILD_EXAMPLES "Build C++ examples" ON)
option(L0L2_BUILD_PYTHON "Build the Python extension" ON)
option(L0L2_USE_OPENMP "Enable OpenMP when supported by the compiler" ON)
option(L0L2_BUILD_DOCS "Generate and validate Doxygen documentation during the default build" OFF)
option(L0L2_BUILD_CARDINALITY "Build the exact cardinality full-path solver and bindings (Boost headers required)" ON)
include(cmake/Quality.cmake)
include(CTest)

find_package(Threads REQUIRED)
set(EIGEN3_INCLUDE_DIR "$ENV{EIGEN3_INCLUDE_DIR}" CACHE PATH "Optional Eigen include directory")
if(NOT EIGEN3_INCLUDE_DIR)
    find_package(Eigen3 3.4 CONFIG QUIET)
endif()
if(NOT TARGET Eigen3::Eigen)
    find_path(L0L2_EIGEN_INCLUDE_DIR Eigen/Core
        HINTS "${EIGEN3_INCLUDE_DIR}" PATH_SUFFIXES eigen3 REQUIRED)
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(Eigen3::Eigen PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${L0L2_EIGEN_INCLUDE_DIR}")
endif()

add_library(l0l2_headers INTERFACE)
add_library(l0l2::headers ALIAS l0l2_headers)
target_compile_features(l0l2_headers INTERFACE cxx_std_23)
target_include_directories(l0l2_headers INTERFACE "${PROJECT_SOURCE_DIR}")
target_link_libraries(l0l2_headers INTERFACE Eigen3::Eigen Threads::Threads)
if(L0L2_BUILD_CARDINALITY)
    find_path(L0L2_BOOST_INCLUDE_DIR boost/multiprecision/cpp_int.hpp
        HINTS "$ENV{BOOST_INCLUDE_DIR}" "$ENV{BOOST_ROOT}"
            "${PROJECT_SOURCE_DIR}/build/cardinality-deps/boost_1_85_0"
            "${PROJECT_BINARY_DIR}/cardinality-deps/boost_1_85_0"
        PATH_SUFFIXES include)
    if(NOT L0L2_BOOST_INCLUDE_DIR)
        message(FATAL_ERROR "Cardinality certificates need Boost headers. Run python tools/fetch_cardinality_boost.py, set BOOST_INCLUDE_DIR, or use -DL0L2_BUILD_CARDINALITY=OFF for legacy solvers only.")
    endif()
    add_library(l0l2_cardinality_headers INTERFACE)
    add_library(l0l2::cardinality ALIAS l0l2_cardinality_headers)
    target_link_libraries(l0l2_cardinality_headers INTERFACE l0l2::headers)
    target_include_directories(l0l2_cardinality_headers SYSTEM INTERFACE "${L0L2_BOOST_INCLUDE_DIR}")
endif()
if(L0L2_ENABLE_COVERAGE)
    l0l2_instrument_coverage(l0l2_headers)
endif()
if(MSVC)
    target_compile_definitions(l0l2_headers INTERFACE
        _CRT_SECURE_NO_WARNINGS _SILENCE_ALL_CXX23_DEPRECATION_WARNINGS)
endif()
if(L0L2_USE_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(l0l2_headers INTERFACE OpenMP::OpenMP_CXX)
    else()
        message(STATUS "OpenMP unavailable; using serial path loops (std::async remains available)")
    endif()
endif()

if(L0L2_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
if(L0L2_BUILD_PYTHON)
    add_subdirectory(python)
endif()

if(BUILD_TESTING)
    add_executable(errorhandling_tests tests/errorhandling.cpp)
    target_compile_features(errorhandling_tests PRIVATE cxx_std_23)
    add_test(NAME errorhandling COMMAND errorhandling_tests)
    add_executable(solverefficiency_tests tests/solverefficiency.cpp)
    target_compile_features(solverefficiency_tests PRIVATE cxx_std_23)
    add_test(NAME solverefficiency COMMAND solverefficiency_tests)
    add_executable(l2regressor_tests tests/l2regressor.cpp)
    add_test(NAME l2regressor COMMAND l2regressor_tests)
    add_executable(coordinatedescent_tests tests/coordinatedescent.cpp)
    add_test(NAME coordinatedescent COMMAND coordinatedescent_tests)
    add_executable(coordinatedescent_detailed_tests tests/coordinatedescent_detailed.cpp)
    add_test(NAME coordinatedescent_detailed COMMAND coordinatedescent_detailed_tests)
    add_executable(ccd_partitions_tests tests/ccd_partitions.cpp)
    add_test(NAME ccd_partitions COMMAND ccd_partitions_tests)
    add_executable(ccd_partition_reduction_tests tests/ccd_partition_reduction.cpp)
    add_test(NAME ccd_partition_reduction COMMAND ccd_partition_reduction_tests)
    add_executable(weightedbcr_tests tests/weightedbcr.cpp)
    target_compile_features(weightedbcr_tests PRIVATE cxx_std_23)
    add_test(NAME weightedbcr COMMAND weightedbcr_tests)
    add_executable(bcrnew_tests tests/bcrnew.cpp)
    add_test(NAME bcrnew COMMAND bcrnew_tests)
    add_executable(bcrnew_snapshot_tests tests/bcrnew_snapshots.cpp)
    target_compile_definitions(bcrnew_snapshot_tests PRIVATE
        L0L2_SNAPSHOT_FILE="${PROJECT_SOURCE_DIR}/tests/snapshots/bcrnew.txt")
    add_test(NAME bcrnew_snapshots COMMAND bcrnew_snapshot_tests)
    add_executable(bcrnew_partition_snapshot_tests tests/bcrnew_partition_snapshots.cpp)
    target_compile_definitions(bcrnew_partition_snapshot_tests PRIVATE
        L0L2_PARTITION_SNAPSHOT_FILE="${PROJECT_SOURCE_DIR}/tests/snapshots/bcrnew_partitions.txt")
    add_test(NAME bcrnew_partition_snapshots COMMAND bcrnew_partition_snapshot_tests)
    add_executable(ksi_tests tests/ksi.cpp)
    add_test(NAME ksi COMMAND ksi_tests)
    add_executable(curvature_tests tests/curvature.cpp)
    add_test(NAME curvature COMMAND curvature_tests)
    add_executable(curvaturegeometry_tests tests/curvaturegeometry.cpp)
    add_test(NAME curvaturegeometry COMMAND curvaturegeometry_tests)
    add_executable(otr_tests tests/otr.cpp)
    add_test(NAME otr COMMAND otr_tests)
    add_executable(otrcontinuation_tests tests/otrcontinuation.cpp)
    add_test(NAME otrcontinuation COMMAND otrcontinuation_tests)
    add_executable(branchandbound_tests tests/branchandbound.cpp)
    add_test(NAME branchandbound COMMAND branchandbound_tests)
    add_executable(bb_candidate_heuristic_tests tests/bb_candidate_heuristic.cpp)
    add_test(NAME bb_candidate_heuristic COMMAND bb_candidate_heuristic_tests)
    add_executable(radial_q_tests tests/radial_q.cpp)
    add_test(NAME radial_q COMMAND radial_q_tests)
    add_executable(spectral_tests tests/spectral.cpp)
    add_test(NAME spectral COMMAND spectral_tests)
    add_executable(radial_q_solvers_tests tests/radial_q_solvers.cpp)
    add_test(NAME radial_q_solvers COMMAND radial_q_solvers_tests)
    add_executable(ccd_node_curvature_tests tests/ccd_node_curvature.cpp)
    add_test(NAME ccd_node_curvature COMMAND ccd_node_curvature_tests)
    add_executable(gramfree_tests tests/gramfree.cpp)
    add_test(NAME gramfree COMMAND gramfree_tests)
    add_executable(gramproducts_tests tests/gramproducts.cpp)
    add_test(NAME gramproducts COMMAND gramproducts_tests)
    add_executable(virtual_alternatives_tests tests/virtual_alternatives.cpp)
    add_test(NAME virtual_alternatives COMMAND virtual_alternatives_tests)
    add_executable(path_ray_tests tests/path_ray.cpp)
    add_test(NAME path_ray COMMAND path_ray_tests)
    add_executable(partition_continuation_tests tests/partition_continuation.cpp)
    add_test(NAME partition_continuation COMMAND partition_continuation_tests)
    add_executable(partition_continuation_refinement_tests tests/partition_continuation_refinement.cpp)
    add_test(NAME partition_continuation_refinement COMMAND partition_continuation_refinement_tests)
    add_executable(path_cardinality_tests tests/path_cardinality.cpp)
    add_test(NAME path_cardinality COMMAND path_cardinality_tests)
    add_executable(path_relocation_tests tests/path_relocations.cpp)
    add_test(NAME path_relocations COMMAND path_relocation_tests)
    add_executable(elasticnet_path_tests tests/elasticnet_path.cpp)
    add_test(NAME elasticnet_path COMMAND elasticnet_path_tests)
    add_executable(partition_path_bound_tests tests/partition_path_bound.cpp)
    add_test(NAME partition_path_bound COMMAND partition_path_bound_tests)
    add_executable(spca_tests tests/spca.cpp)
    add_test(NAME spca COMMAND spca_tests)
    add_executable(headers_tests tests/headers.cpp tests/headers_other.cpp)
    add_test(NAME headers COMMAND headers_tests)
    set(L0L2_TEST_TARGETS errorhandling_tests solverefficiency_tests coordinatedescent_tests coordinatedescent_detailed_tests ccd_partitions_tests ccd_partition_reduction_tests weightedbcr_tests bcrnew_tests ksi_tests curvature_tests otr_tests branchandbound_tests spca_tests headers_tests)
    list(APPEND L0L2_TEST_TARGETS bb_candidate_heuristic_tests)
    list(APPEND L0L2_TEST_TARGETS radial_q_tests radial_q_solvers_tests)
    list(APPEND L0L2_TEST_TARGETS ccd_node_curvature_tests)
    list(APPEND L0L2_TEST_TARGETS gramfree_tests)
    list(APPEND L0L2_TEST_TARGETS gramproducts_tests)
    list(APPEND L0L2_TEST_TARGETS path_ray_tests virtual_alternatives_tests)
    list(APPEND L0L2_TEST_TARGETS partition_continuation_tests partition_path_bound_tests)
    list(APPEND L0L2_TEST_TARGETS partition_continuation_refinement_tests)
    list(APPEND L0L2_TEST_TARGETS path_cardinality_tests)
    list(APPEND L0L2_TEST_TARGETS path_relocation_tests)
    list(APPEND L0L2_TEST_TARGETS elasticnet_path_tests)
    list(APPEND L0L2_TEST_TARGETS l2regressor_tests)
    list(APPEND L0L2_TEST_TARGETS spectral_tests)
    list(APPEND L0L2_TEST_TARGETS bcrnew_snapshot_tests)
    list(APPEND L0L2_TEST_TARGETS bcrnew_partition_snapshot_tests)
    list(APPEND L0L2_TEST_TARGETS otrcontinuation_tests)
    list(APPEND L0L2_TEST_TARGETS curvaturegeometry_tests)
    if(L0L2_BUILD_CARDINALITY)
        add_executable(cardinality_tests tests/cardinality.cpp tests/cardinality_other.cpp)
        target_link_libraries(cardinality_tests PRIVATE l0l2_cardinality_headers)
        add_test(NAME cardinality COMMAND cardinality_tests)
        list(APPEND L0L2_TEST_TARGETS cardinality_tests)
        add_executable(cardinality_segments_tests tests/cardinality_segments.cpp)
        target_link_libraries(cardinality_segments_tests PRIVATE l0l2_cardinality_headers)
        add_test(NAME cardinality_segments COMMAND cardinality_segments_tests)
        list(APPEND L0L2_TEST_TARGETS cardinality_segments_tests)
    endif()
    foreach(test_target IN LISTS L0L2_TEST_TARGETS)
        target_link_libraries(${test_target} PRIVATE l0l2::headers)
        if(MSVC)
            target_compile_options(${test_target} PRIVATE /bigobj)
        endif()
    endforeach()
    if(L0L2_BUILD_PYTHON)
        add_test(NAME python_smoke COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/python_smoke.py" "$<TARGET_FILE_DIR:l0l2>")
        add_test(NAME python_spca COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/python_spca.py" "$<TARGET_FILE_DIR:l0l2>")
        add_test(NAME python_spca_import COMMAND "${Python3_EXECUTABLE}" -S
            "${PROJECT_SOURCE_DIR}/tests/python_spca_import.py" "$<TARGET_FILE_DIR:l0l2>")
        add_test(NAME python_solvers COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/python_solvers.py" "$<TARGET_FILE_DIR:l0l2>")
        add_test(NAME python_ridge COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/python_ridge.py" "$<TARGET_FILE_DIR:l0l2>")
        add_test(NAME python_partitions COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/python_partitions.py" "$<TARGET_FILE_DIR:l0l2>")
        add_test(NAME python_partition_continuation COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/python_partition_continuation.py" "$<TARGET_FILE_DIR:l0l2>")
        add_test(NAME python_path_cardinality COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/python_path_cardinality.py" "$<TARGET_FILE_DIR:l0l2>")
        add_test(NAME python_path_relocations COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/python_path_relocations.py" "$<TARGET_FILE_DIR:l0l2>")
        add_test(NAME python_elasticnet_path COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/python_elasticnet_path.py" "$<TARGET_FILE_DIR:l0l2>")
        execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy; import matplotlib"
            RESULT_VARIABLE L0L2_PLOT_IMPORT_RESULT OUTPUT_QUIET ERROR_QUIET)
        if(L0L2_PLOT_IMPORT_RESULT EQUAL 0)
            add_test(NAME python_production_example COMMAND "${Python3_EXECUTABLE}"
                "${PROJECT_SOURCE_DIR}/tests/python_production_example.py" "$<TARGET_FILE_DIR:l0l2>")
        else()
            message(STATUS "Production plotting test disabled: NumPy/Matplotlib not importable")
        endif()
        add_test(NAME python_radial_q COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/python_radial_q.py" "$<TARGET_FILE_DIR:l0l2>")
        add_test(NAME python_spectral COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/python_spectral.py" "$<TARGET_FILE_DIR:l0l2>")
        add_test(NAME python_otrcontinuation COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/tests/python_otrcontinuation.py" "$<TARGET_FILE_DIR:l0l2>")
        if(L0L2_BUILD_CARDINALITY)
            add_test(NAME python_cardinality COMMAND "${Python3_EXECUTABLE}"
                "${PROJECT_SOURCE_DIR}/tests/python_cardinality.py" "$<TARGET_FILE_DIR:l0l2>")
        endif()
    endif()
endif()

l0l2_add_quality_targets()

if(L0L2_BUILD_DOCS)
    find_package(Doxygen REQUIRED)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
else()
    find_package(Doxygen QUIET)
endif()
if(DOXYGEN_FOUND)
    set(DOXYGEN_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/docs")
    set(DOXYGEN_GENERATE_LATEX NO)
    set(DOXYGEN_HAVE_DOT NO)
    set(DOXYGEN_EXTRACT_ALL NO)
    set(DOXYGEN_EXTRACT_PRIVATE YES)
    set(DOXYGEN_EXTRACT_STATIC YES)
    set(DOXYGEN_EXTRACT_ANON_NSPACES YES)
    set(DOXYGEN_WARN_IF_UNDOCUMENTED YES)
    # Doxygen 1.10 can emit false parameter/return warnings even when those
    # contracts are present in XML. Validate the rendered contracts below.
    set(DOXYGEN_WARN_NO_PARAMDOC NO)
    set(DOXYGEN_WARN_AS_ERROR YES)
    set(DOXYGEN_WARN_LOGFILE "${CMAKE_CURRENT_BINARY_DIR}/doxygen-warnings.log")
    set(DOXYGEN_GENERATE_XML YES)
    set(DOXYGEN_USE_MDFILE_AS_MAINPAGE "${PROJECT_SOURCE_DIR}/docs/solvers.md")
    # Supplied archival L0L2 PCA adapter references an absent legacy solver and is outside the relaxation API.
    set(DOXYGEN_EXCLUDE "${PROJECT_SOURCE_DIR}/l0l2/pca/solver.hpp")
    if(NOT Python3_Interpreter_FOUND)
        find_package(Python3 QUIET COMPONENTS Interpreter)
    endif()
    doxygen_add_docs(l0l2_docs
        l0l2
        python
        examples/simu.hpp
        examples/cardinality/README.md
        examples/production/python.md
        technicalreports/solver-performance.md
        tools/spca_benchmark.md
        tools/regression_benchmark.md
        tools/bcrnew_benchmark.md
        tests/radial_q.md
        tests/snapshots/README.md
        docs/solvers.md
        CHANGELOG.md
        COMMENT "Generate library and binding API documentation with strict coverage checks")
    if(Python3_Interpreter_FOUND)
        add_custom_command(TARGET l0l2_docs POST_BUILD
            COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/test_doxygen_coverage.py"
            COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/check_doxygen.py"
                "${CMAKE_CURRENT_BINARY_DIR}/docs/xml"
                "${PROJECT_SOURCE_DIR}"
            COMMENT "Check emitted method, parameter, and return documentation")
    else()
        add_custom_command(TARGET l0l2_docs POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E echo "Python 3 is required to validate the generated documentation; reconfigure with Python3_EXECUTABLE."
            COMMAND "${CMAKE_COMMAND}" -E false
            COMMENT "Reject documentation generation without its coverage validator")
        message(STATUS "Python interpreter unavailable; l0l2_docs requires Python3_EXECUTABLE before it can pass validation")
    endif()
    if(L0L2_BUILD_DOCS)
        add_custom_target(l0l2_docs_all ALL DEPENDS l0l2_docs)
    endif()
endif()
