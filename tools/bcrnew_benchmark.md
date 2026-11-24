# BCRNEW continuation profiling

This isolated project compares a frozen pre-change header against the current
header without adding timers, counters or profiling controls to the public
solver. It uses deterministic integer/dyadic full-rank data, double precision,
beta=0.5, tolerance=1e-10, exhaustive relocation and one assignment worker.
Cases are 192-by-48, 384-by-96, and a tall 3072-by-48 design.

```sh
cmake -S tools/bcrnew_benchmark -B build-bcrnew-profile -DEIGEN3_INCLUDE_DIR=/path/to/eigen
cmake --build build-bcrnew-profile --config Release --parallel 2
```

At first configuration, the project freezes `bcrnew.hpp` under the ignored
build directory's `baseline/`. Later configurations refresh only `optimized/`.
To compare a change, configure once **before editing the numerical header**.
A new build directory starts a new baseline. The comparison also freezes
`partitioncontinuation.hpp` and `partitionregime.hpp` for partition-specific
experiments. Other library headers are shared.

Profiling hooks time the full inverse-residual product, raw-operator gradient
products used in validation, and regime LU factorization. Initial ridge solves,
inverse construction, orchestration and other work remain in total time. Hooks
fail configuration if a source marker changes, rather than silently producing
an empty or mislabeled measurement. Instrumentation is confined to generated
header copies. Raw targets compile out the timers; use them for overall speed
comparisons, and profile targets to explain where time is spent.

For Visual Studio:

```sh
python tools/benchmark_bcrnew.py --compare build-bcrnew-profile/Release/bcrnew_baseline_raw.exe build-bcrnew-profile/Release/bcrnew_optimized_raw.exe --repeats 5 --output build-bcrnew-profile/raw.json
python tools/benchmark_bcrnew.py --compare build-bcrnew-profile/Release/bcrnew_baseline_profile.exe build-bcrnew-profile/Release/bcrnew_optimized_profile.exe --repeats 5 --output build-bcrnew-profile/profile.json
```

The report retains every observation and per-case medians, counts and speedup.
Both executables must complete the full finite path and answer the same fixed
queries. The comparison checks query checksums but does not replace snapshot
or independent numerical tests. No timing assertions are used. Run benchmarks
after builds finish, on an otherwise quiet machine; results depend on input,
precision, compiler, Eigen and hardware and are not general speed guarantees.

## Recorded comparison

On 2026-11-24, Windows x64, MSVC 19.51.36260 Release, Eigen 5.0.1 and an
Intel Core i5-8400H, five repetitions with no concurrent builds gave the
following raw-target medians. Both targets used the same benchmark source;
the baseline header was frozen before the numerical edits.

| Design | Baseline (ms) | Optimized (ms) | Speedup |
| --- | ---: | ---: | ---: |
| 192 by 48 | 23.78 | 14.26 | 1.67x |
| 384 by 96 | 184.95 | 91.31 | 2.03x |
| 3072 by 48 | 102.39 | 56.26 | 1.82x |

Separate profiling runs counted full inverse audits dropping from 218/463/225
to 27/57/28, and raw validation gradients from 776/1682/824 to 260/562/276.
Segment, assignment, factorization, update and cell counts and query checksums
were unchanged. These full-rank fixtures did not exercise singular relocation
cells, and the timing results do not establish gains for degenerate searches.

Local observations and medians are retained in the ignored build directory as
`raw.json` and `profile.json`; rerun the commands above to collect a new report.

## Coordinate-partition benchmark

The separate partition targets solve 864 full node paths per repetition:
all 27 assignments on a five-by-three design, both intercept conventions,
both execution modes and directions, with kappa=beta and three node-refined
radial families. They require complete paths and compare query checksums.
This measures the partition kernel rather than extrapolating unpartitioned
BCRNEW timings. Five repetitions are selected explicitly below.

```sh
cmake --build build-bcrnew-profile --config Release --target bcrnew_partition_baseline_raw bcrnew_partition_optimized_raw --parallel 2
python tools/benchmark_bcrnew.py --compare build-bcrnew-profile/Release/bcrnew_partition_baseline_raw.exe build-bcrnew-profile/Release/bcrnew_partition_optimized_raw.exe --cases 1 --repeats 5 --output build-bcrnew-profile/partition-raw.json
```

The `bcrnew_partition_baseline` executable runs the partition snapshot fixture
against the frozen headers. Its explicit `--write FILE` option can capture a
baseline before editing those headers. Ordinary snapshot tests never rewrite
the reference file.

On the Windows/MSVC/Eigen host recorded above, five repetitions of the
864-path workload gave medians of 101.26 ms before and 60.49 ms after the
partition evidence optimization (1.67x). Both produced 2,055 stored segments
and the same query checksum. The pre-change partition header was recovered
from Git blob `446b30f8e9aec953a3e6b0734e4ad415e676bd38` after the earlier
build directory was removed. Raw observations are in the ignored
`build/partition-acceleration-profile/partition-raw.json` report.
These measurements cover small full node paths; support-tree runtime was not
benchmarked. Separate snapshots validate node bounds and support-tree results.
