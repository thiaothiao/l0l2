# Cardinality-indexed original sparse paths

`CardinalityPath` solves the original model
`||A*x-b||² + beta*||x||² + rho*||x||₀`, with fixed positive `beta`
and `rho >= 0`. This differs from a BCR relaxation continuation. Its affine
geometry uses **rho**, with `rho = beta*delta²`.

The engine certifies the exact binary inputs using Boost.Multiprecision rational
arithmetic, including exact centering when fitting an intercept. Returned rational
coefficients, costs and breakpoints are exact; `approximation()` is a convenience
conversion and does not make the rounded coefficients an exact certificate.
Rational arithmetic can become expensive on large dense inputs. Budget exits
return partial coverage rather than a numerical approximation labelled exact.

Install Boost headers, set `BOOST_INCLUDE_DIR`, or run
`python tools/fetch_cardinality_boost.py` to fetch checksum-pinned headers into
the ignored build directory. CMake consumers link `l0l2::cardinality`.
Legacy-only builds can use `-DL0L2_BUILD_CARDINALITY=OFF`; setuptools accepts
the corresponding environment variable. No compiled Boost library is needed.

```cpp
#include <l0l2/leastsquares/cardinality/solver.hpp>
using namespace l0l2::linearmodel::leastsquares;
CardinalityPathOptions<double> options;
options.beta = 1;
CardinalityPath<double> engine(A, b, options);
auto path = engine.advance(10000);
auto witness = path.solutionAt(CardinalityRational("3/2"));
// If !path.pathComplete, advance again; required gaps are in path.pending.
```

The primary vector contains `n+1` actual-cardinality records:

| Status | Meaning |
| --- | --- |
| `Initial` | No query or actual witness yet. |
| `InProgress` | Candidate/query information exists; classification remains open. |
| `Solved` | An actual witness and its complete global activity are certified. |
| `SolvedEmpty` | The cardinality is globally excluded from the optimal path. This does not determine its restricted intercept. |
| `Unknown` | Value coverage is complete, but a singleton tie may remain undiscovered. |

`pathComplete` checks coverage from zero through an analytic infinite zero tail.
It does not wait for `Unknown` entries. `cardinalityClassificationComplete` checks
all records separately. The default `NoCardinalityCompletion` compiles out
completion contexts, queues and searches. To investigate singleton ties, compose
`CompleteUnknownCardinalities` and supply a separate completion node budget.
This finds witnesses by actual nonzero count; paid selected zeros are canonicalized
and never prove existence of another cardinality. Full enumeration of all tied
supports is not promised.

The point oracle reuses the existing `BBWorker` reduction and numerical BCR
policies for proposals. Compose `CardinalityNumericalProposal<Scalar, Bound>`
with existing WBCR/OTR bounds when needed, or use `CardinalityNoProposal` as an
exact-only reference. Numerical failure in this optional acceleration falls back
to exact search. Pruning uses independently evaluated original BCR duals, exact
ridge bounds and exact affine geometry; numerical primal values never become
lower certificates. Exact support prefix factorizations and numerical worker
caches survive resumptions at an unchanged query.
Child breakpoint queries inherit immutable exact factors and refits from their
quiescent parent; each child owns its mutable cache indexes and numerical state.

`engine.seedContinuation(existingBCRNEW)` streams accepted BCR/WBCR/OTR traversal
segments through `fitObserved`, refitting endpoint and midpoint supports in the
original target immediately. It returns the continuation's own status, including
partial paths and relocations. These are candidate-generation diagnostics, not
original-path affine certificates; no lower value from a perturbed target is
imported. `addCandidate(x)` provides the same exact refit for other heuristics.
Use one continuation worker when combining this phase with the interval budget;
seeding and interval `advance` are separate, nonconcurrent phases.

`CardinalitySequentialExecution` and `CardinalityThreadPoolExecution(workers)`
share the coordinator/worker protocol. A pool runs disjoint interval tasks, with
private queues, factors and numerical workspaces. The coordinator commits all
proofs and merges shared boundaries and discoveries. OpenMP inside each worker
is limited to one thread. Independent parallel schedules may discover different
alternatives; completed paths must agree on the exact value envelope.
Cancellation is cooperative between point nodes; all in-flight quanta are joined
before returning. `Partial`, `Cancelled`, `Failure`, and `RecordingFailure` remain
distinct from successful value completion.

## Full global path example

The [full global path example](../../../examples/cardinality/README.md) compares
16 CCD/continuation proposal configurations: baseline beta, maximal projected,
maximal ridge and uniform-active projected curvature, each with fixed root or
node-refined geometry. All runs are checked against an exact-only value path.

## Merged coverage view

`result.mergedSegments()` returns an owned postprocessed view of consecutive
certified intervals with the same exact representative support ID. It merges
overlaps and touching intervals when their shared endpoint is included by at
least one interval. It preserves unresolved gaps, excluded shared endpoints,
different representatives and explicit empty domains. Equal cardinality or
equal objective values alone do not imply the same solution.

```cpp
const auto result = engine.advance(10000);
for (const auto &piece : result.mergedSegments()) {
    // piece.domain: merged exact rho interval, with symbolic infinity.
    // piece.support: index into result.supports.
    // piece.proofs: original scoped proof IDs in result.proofs.
}
```

For `A=I`, `b=(2,2,2)` and `beta=0.5`, the four certificate intervals
`[0,8/9]`, `[8/9,8/3]`, `[8/3,8]`, `[8,+Inf)` become two solution intervals:
`[0,8/3]` and `[8/3,+Inf)`. The endpoint at `8/3` retains both representatives;
singleton ties and cardinality classifications are unchanged.

Each merged piece retains all source proof IDs; their domains jointly certify
its coverage. An individual proof is not extended to the union. Raw `segments`,
the proof graph, handshakes, recordings, checkpoints and engine state are
unchanged. The same operation is available on partial snapshots and replay
results, and in Python for both scalar precisions.

## Recording, replay and restart

Include `recording.hpp` and select `CardinalityRecordingSink<Scalar>` to record.
`CFE1` is a versioned, standard-library-only exact-text line format: strings and
rational numerator/denominator values are quoted, containers are length-prefixed,
and missing upper endpoints explicitly denote infinity. The header retains the
complete binary target definition, dtype, centering and beta. Definitions precede
proof references; a reducer checks target, sequence, record versions and dependencies.
`CardinalityReplay<Scalar>` reconstructs each recorded prefix without solving or
preloading future candidates. Missing final markers and truncated last lines
remain visibly incomplete. Recordings are trusted accepted-state histories, not
independently checked mathematical proof files.

The default null sink is empty and all observation-only payload factories, calls,
serialization, sequence counters and flushes are discarded with `if constexpr`.
Core discovery mailboxes and proof records remain necessary solver work.
Recording is synchronous and optional; failures mark `traceComplete=false`.
`strictRecording` suspends at a checkpoint instead of continuing without a trace.
The recorder rejects events exceeding its configurable per-record limit (at most
16 MiB), using the same explicit trace-failure path.
No viewer or graphics/transport dependency is part of this engine.

Include `checkpoint.hpp` for `CardinalityCheckpoint::save(engine, filename)` and
`restore(engine, filename)`. Save between `advance` calls. Restore into an engine
with identical inputs/beta/centering and completion capability; worker count may
change. Checkpoints retain all exact queues, interrupted nodes, supports, proof
dependencies and ownership IDs. They verify a checksum and target signature and
rebuild nonportable numerical/refit caches. Checkpoint/restart currently requires
the observation-free specialization; event replay is a separate facility.

The native regression includes independent exhaustive Gauss-Jordan support
enumeration, multiway ties, paid zeros, singular data, serial/pool agreement,
budgets/cancellation, checkpoints, recording failures and every recorded prefix.

## Observation benchmark

The isolated project under `tools/cardinality_benchmark` generates a reference
header with observation calls removed. It builds disabled, reference and recording
executables with identical numerical strategies and compiler flags. Set the Eigen
and Boost include hints as for the main project, then run:

```sh
cmake -S tools/cardinality_benchmark -B build-cardinality-bench
cmake --build build-cardinality-bench --config Release --parallel 1
python tools/benchmark_cardinality.py --compare build-cardinality-bench/Release/cardinality_disabled.exe build-cardinality-bench/Release/cardinality_baseline.exe --iterations 30 --repeats 15 --output build-cardinality-bench/comparison.json
```

Use the executable paths for your generator/platform. `--workers 2` selects the
pool. Run `cardinality_recording` separately from the build directory to keep its
trace there. Reports include repeated timings, node counts, value-probe digests
and global C++ allocation counts; direct malloc/aligned allocations are outside
this measurement. Timing equality is never a test assertion.

Local validation on Windows x64, MSVC 19.51 Release without LTO, Eigen 5.0.1 and
Boost 1.85.0 used double precision, the exact-only proposal policy and three
five-feature fixtures (orthogonal, correlated and duplicate-column designs).
Each iteration constructs and completes all three paths. The standalone benchmark
does not enable OpenMP. Results for the guarded implementation:

| Mode | Workers | Paths per sample | Samples | Median time |
| --- | --- | --- | --- | --- |
| Disabled recording | 1 | 90 | 15 | 680.955 ms |
| Observation calls removed | 1 | 90 | 15 | 682.071 ms |
| Disabled recording | 2 | 30 | 7 | 243.221 ms |
| Observation calls removed | 2 | 30 | 7 | 244.016 ms |

Both serial modes performed 7,350 point nodes and 428,400 measured global `new`
calls per sample, with matching value probes. Their complete optimized `.text`
sections were byte-identical (265,216 bytes), and inspected assembly contained
no event-emitter, encoder or recording-sink calls. The paired serial median time
ratio was 0.9987; a fixed-seed paired bootstrap interval was [0.9947, 1.0089].
An earlier version showed a small repeatable timing difference; this investigation
led to guarding the call sites themselves, not just the emitter body.

Recording overhead is measured separately with synchronous flushing every 64
events (387.484 ms median for 30 paths across seven samples); each measured trace was replayed successfully. Raw local reports and
assembly listings remain in `build-cardinality-bench`. These results cover the
listed fixtures and toolchain; they do not establish performance for larger
problems, other compilers, float precision or numerical continuation backends.
