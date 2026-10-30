# Formatting, static analysis and native test coverage

## Formatting enforcement

Install `clang-format==18.1.8` with pip, then run:

```sh
python tools/check_format.py
python tools/check_format.py --base origin/main
python tools/check_format.py --all
```

The first command checks staged/unstaged changes against HEAD and new untracked
C++ sources. A base revision checks branch changes; use your actual base branch
name. `--all` audits every project C++ source, including existing formatting
debt. Checks use `.clang-format`, print suggested diffs, and never write source
files. The formatter can adjust surrounding syntax when formatting a changed
line. Deleted lines alone are not checked. Tool failures fail the check.

CI pins 18.1.8 and checks changed lines on pushes and pull requests. A
changed-line check alone does not establish full-repository conformance;
use `--all` to audit the complete formatting baseline.
To prevent merging failing changes, make the `formatting` job a required status
check in the repository's branch protection/ruleset; the workflow alone does
not configure repository hosting permissions.

For CMake, enable `-DL0L2_ENABLE_FORMAT=ON` and run the `format-check` or
`format-check-all` target. `L0L2_FORMAT_BASE` selects the comparison revision;
`L0L2_CLANG_FORMAT_EXECUTABLE` selects the executable. Both targets are optional
and leave normal builds unchanged.

Apply formatting to selected files with `clang-format -i path/to/file.hpp` and
review the diff. To format only edited lines, use the matching LLVM
`git-clang-format` tool or an editor's modified-lines formatting action.
In VS Code with the Microsoft C/C++ extension, select its formatter, set
`C_Cpp.clang_format_style` to `file`, point `C_Cpp.clang_format_path` to version
18, and enable `editor.formatOnSave` (optionally with
`editor.formatOnSaveMode: modificationsIfAvailable`). Keep personal editor
paths out of tracked settings.

Normal Release builds are unchanged. Both checks use optional, separate CMake
builds and are also configured in `.github/workflows/quality.yml`.

## Cppcheck

Install Cppcheck and Ninja, then generate a real compilation database:

```sh
cmake -S . -B build-analysis -G Ninja \
  -DL0L2_ENABLE_CPPCHECK=ON -DL0L2_USE_OPENMP=OFF \
  -DL0L2_BUILD_PYTHON=OFF -DL0L2_BUILD_EXAMPLES=OFF
cmake --build build-analysis --target cppcheck
```

Tests exercise the header-only implementation, so analyzing their actual
translation units also checks included library headers. Enable Python/examples
to include those translation units; the CI job enables both. This target does
not need to compile the programs first. Visual Studio generators do not export
compile_commands.json; use a separate Ninja/Makefiles build. On Windows, use a
compiler available in that shell, for example `-DCMAKE_CXX_COMPILER=g++`, and
pass `-DEIGEN3_INCLUDE_DIR=...` if Eigen is not discoverable.

Reports are in `build-analysis/cppcheck/`: XML, readable diagnostics, progress
and the analyzer version. Eigen/pybind11 implementation diagnostics and missing
system-header messages are suppressed; project diagnostics are retained.
Warnings, performance and portability checks are enabled. The initial gate
fails on **error** severity, including parser errors, while preserving warnings
for review. Tighten it after triage with
`-DL0L2_CPPCHECK_FAIL_ON=error,warning,performance,portability`. This is not a
claim that all warnings are clean or that analysis proves correctness.

The parser model defaults to C++20 for compatibility with Cppcheck 2.13/2.14,
even though the compiler builds C++23. A newer analyzer can select
`-DL0L2_CPPCHECK_STD=c++23`. Inspect parser limitations and the reported normal
branch-analysis limits; compiler tests remain authoritative for language
support. `L0L2_CPPCHECK_JOBS` controls analyzer concurrency.

Some repackaged Windows binaries have a broken hard-coded data-directory path.
Use a correctly installed Cppcheck, or a private copy of its executable with its
matching `cfg` directory beside it, selected by
`-DL0L2_CPPCHECK_EXECUTABLE=...`. The check fails explicitly when standard-library
configuration is unavailable; it never turns a tool failure into a clean scan.
`L0L2_CPPCHECK_LIBRARY` can load an additional library model on a working install.

## GCC/gcovr coverage

Use a GCC Debug build and install `gcovr>=8.3,<9` into the Python environment
selected by CMake:

```sh
python -m pip install 'gcovr>=8.3,<9'
cmake -S . -B build-coverage -G Ninja \
  -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Debug \
  -DL0L2_ENABLE_COVERAGE=ON -DL0L2_USE_OPENMP=OFF \
  -DL0L2_BUILD_EXAMPLES=OFF -DL0L2_BUILD_PYTHON=OFF
cmake --build build-coverage --target coverage --parallel 2
```

The coverage target builds every configured test, removes only old `.gcda`
execution counters in that dedicated build, runs CTest, then writes:

- `coverage/index.html`: line-by-line source report;
- `coverage/coverage.xml`: Cobertura XML for compatible viewers/services;
- `coverage/summary.json` and `summary.txt`: line, branch and function summaries;
- `coverage/ctest.log` and `gcovr.log`: retained test and reporting output.

Coverage is collected for `l0l2/` and `python/`, not tests or third-party
libraries. Unreachable/compiler-generated throw branches are excluded; this
branch convention is explicit and should stay stable when comparing reports.
Counters use GCC's atomic profile updates because tests and solvers use threads.
The normal build has no coverage overhead. `gcov` must match the GCC version;
override `L0L2_GCOV_EXECUTABLE` if multiple versions are installed.

On Linux, enable `L0L2_BUILD_PYTHON=ON` with pybind11 and NumPy installed to also
instrument the extension. Running the existing Python tests then contributes
to **native C++** coverage, including binding entry points. Coverage.py measures
Python code and cannot replace this for the solver kernels. The CI job uses the
combined C++/extension configuration and uploads the report artifact plus a job
summary. No external Codecov account, token or report upload service is required.

The local Windows MSVC build is not GCC-instrumented; use the Linux CI job, WSL
or a separate MinGW C++-only coverage build. A MinGW build should not be treated
as a drop-in instrumented MSVC CPython extension. MSVC/Clang coverage backends
are not implemented by this option and fail configuration explicitly.

Initially reports have no arbitrary coverage floor. After the first full CI
baseline, enable a gate such as `-DL0L2_COVERAGE_MIN_LINE=80` and optionally
`-DL0L2_COVERAGE_MIN_BRANCH=60`, choosing targets from actual measurements.
These are examples, not current coverage claims. Failed tests still fail the
coverage target even if reporting succeeds, and reporting/tool failures or
empty native data also fail. Old successful summaries are removed before a new
report so failures cannot display a stale success.

The first local baseline (2026-10-30, MinGW GCC/gcov 13.2, gcovr 8.8,
Eigen 5.0.1, Debug, Python/OpenMP/examples disabled) passed all 11 configured
CTest tests: **81.3% lines** (8905/10958), **68.4% branches** (12685/18535),
and **95.3% functions** (449/471). This is a native-test baseline; the Linux
CI configuration also instruments the Python extension and will have its own
denominators. The baseline is not a claim that remote CI has executed.

This project is template-heavy: coverage describes compiled/instantiated code
and aggregates executions, not every possible scalar/policy instantiation.
Uninstantiated templates and inactive archival headers may not appear at all.
Line coverage alone does not establish mathematical correctness; retain the
coordinate-descent, exhaustive-support and residual/gap comparisons.

`python tests/test_quality_tools.py` validates gate semantics, failed-test/report
handling, stale-report rejection and bounded counter cleanup. CI installs tools
and runs the actual analysis and instrumented test targets; local report
success does not assert that a future remote workflow has run.
