# Paid-support branch and bound

`SimpleBranchAndBound` retains its constructor, `BBParam`, `fit` and
`objectiveValue` API. Its search now delegates to the composed engine.
`fitDetailed` returns incumbent and frontier bounds, termination reason,
reliability, work counters and unresolved nodes. The legacy `localEpsilon`
is retained for compatibility and does not discard unresolved nodes.
The iteration limit is an exact processed-node budget; zero initializes
and returns the frontier without node evaluations (unless the initial gap
already meets the requested tolerance).

```cpp
using namespace l0l2::linearmodel::leastsquares;
BBOptions<double> options;
options.beta = 1;
options.delta = 0.7;
options.withIntercept = true;
options.recordHistory = true;
auto result = BranchAndBound<double>{}.solve(A, b, options);
```

The target is squared loss plus `beta*x.squaredNorm()` and
`beta*delta*delta` per actual nonzero. Unknown coordinates are undecided;
selected coordinates pay their support cost even when their ridge optimum
is zero; excluded coordinates stay exactly zero. A reconstructed vector is
a global incumbent candidate even if selected coordinates become zero.
Candidate thresholding actually sets coefficients to zero, then independently
evaluates the full original objective. Intercepts are centered once and
reconstructed from the original means.

The default `BBReducedBound` eliminates selected variables and calls the
existing CCD minimization oracle. Alternatives include `BBStateBCRBound`,
`BBStateCurvatureBound` (explicit paid states with original-index q or kappa),
`BBReducedBound<double, BBFixedQCurvature<double>>`, and `BBOTRBound<double>`.
Set the fixed-q policy's `q` to a full original-coordinate vector; each node
extracts its undecided entries and revalidates them. Canonical policies may
select curvature below beta. `BBReducedBound` also accepts `OTRPathMinimizer`
as its inner strategy. `BBOTRBound` accepts a complete alternative OTR outer
algorithm; only its achieved lower evidence enters the node-bound interface.
Saddle upper bounds cannot prune nodes. Positive extra ridge is rejected.

Concepts separately constrain reduction, bounds, curvature selection,
branching, candidates, accuracy, stopping, evidence, frontier selection,
execution and observation. Certified-bound and incremental-work capability
concepts do not impose these capabilities on every backend.

Equal lower bounds are retained in a multiset. Every unresolved unknown can
be branched on, with a first-unknown fallback. Both children inherit valid
parent bounds. Mixed absolute/relative stopping avoids division by zero.
Budgets and failures retain the active frontier; failure can either suspend
the node (`stopOnFailure`) or use safe bounds and fallback branching.

`workers > 1` evaluates deterministic batches with worker-private solver and
factorization state. The main thread applies results in submission order.
Every popped node remains in the batch until all jobs finish; global stopping
and frontier snapshots occur at batch boundaries. Worker launch failures
restore the popped nodes. Serial and parallel searches may visit different
node sets as incumbent updates take effect at different batch boundaries.

Numerical mode subtracts `numericalAllowance*(1+abs(primal))` from numerical
dual estimates before using them. This is a conservative numerical policy,
not a rounded certificate. Strict mode accepts independently certified lower
evidence or structural nonnegative/paid-support bounds. Built-in leaf ridge
solves and incumbent evaluations are floating point; strict runs may return
`StrictUnresolvedLeaves` with all such nodes retained. No built-in run sets
`rigorouslyCertified`. A finite budget is never reported as global optimality.

The initial reduction backend forms a dense sample-space square root of
`R_F`; its setup costs O(m^3) time and O(m^2) storage when selected variables
are present. The quadratic Hessian/correlation/constant are also exposed for
a future direct quadratic backend. Selected ridge factorizations are cached
when the original target and selected map match, including excluded-child
updates; selected-map changes currently refactor rather than perform bordered
updates. Curvature is validated against each actual reduced model. No full
SDP backend or rigorously rounded leaf/incumbent backend is supplied.

For CCD bounds, set `options.avoidHessian=true` to omit the reduced Schur
Hessian while retaining dense selected solves. Reduced nodes still expose
`applyHessian(y)` and `quadraticForm(y)` through their transformed design.
The default retains the explicit matrix. `options.avoidGram=true` additionally
uses sample-space selected solves and validation, and already omits that
Hessian. See the [storage contracts](../partitions.md#omit-only-the-reduced-hessian)
for cache reuse and remaining allocations. These options do not apply to
outer MaxMin or continuation bounds.

Python `BranchAndBoundf/d` expose these strategies and detailed results;
`SimpleBranchAndBound` remains the compatible BCR entry point.

## Optional CCD node curvature

`BBStateCurvatureBound::refinement` and the dedicated `BBCCDRefinedBound`
support the three [radial CCD node families](../partitions.md#optional-radial-refinement-for-ccd).
For example:

```cpp
BranchAndBound<double, BBCCDRefinedBound<double>> solver;
solver.bound.curvature.refinement.family = CCDNodeCurvatureFamily::RidgeMaximum;
solver.bound.curvature.refinement.shrinkFraction = 0.01;
auto result = solver.solve(A, b, options);
```

The state adapter instead sets `solver.bound.refinement`; leave fixed q and
kappa empty. Geometry is computed on the existing selected-eliminated node,
then mapped only to undecided original indices for explicit-state CCD.
Refinement is disabled by default. It does not suppress an enabled auxiliary
BCR heuristic. Numerical lower estimates retain their existing reliability
rules and are never promoted to certificates.

Python `BranchAndBoundf/d.refinement` accepts the precision-matching
`CCDNodeCurvatureRefinementf/d` for BCR, WBCR, StateBCR and StateWBCR with
`inner=CCD`. Supplying fixed q simultaneously is rejected. An enabled option
with `bound=OTR` or a continuation inner solver raises `ValueError`; outer
MaxMin and continuation behavior remains unchanged.

## Optional BCR candidates

Weighted and OTR primaries can run a separate, partition-aware BCR CCD solve
after primary candidate publication. The default `NoAuxiliaryCandidateHeuristic`
is selected at compile time. Baseline BCR primaries suppress duplicate work,
including fixed-q zero and explicit canonical beta curvature.

```cpp
BranchAndBound<double, BBOTRBound<double>> primary;
BCRCandidateHeuristic<double> heuristic;
heuristic.maximumSweeps = 20;
heuristic.maximumRefits = 2;
heuristic.recordStatistics = true;
auto result = primary.withAuxiliary(heuristic).solve(A, b, options);
```

Selecting the policy enables the feature; its default sweep budget is zero,
so callers must set a positive budget. Activation is root-only by default;
`nodePeriod > 0` activates node IDs divisible by that period. Pruned nodes and
leaves are skipped before workspace allocation. `checkpointSweeps = 0` evaluates
the initial and final points; positive values also evaluate chunk endpoints.
The best independently evaluated original candidate is retained, since convex
BCR descent need not decrease the original sparse objective.

`start` chooses the reconstructed primary point, previous worker-local BCR
point, projected incumbent or zero. Inherited seeds require identical original
target identity. Excluded entries are projected to exact zero and residuals
are rebuilt. Selected entries use paid-support ridge updates; a selected zero
can still supply a global incumbent. All evaluations use the original beta,
rho and centered intercept convention, with every exact nonzero counted.

`maximumRefits` bounds restricted-ridge trials across the entire call. Raw and
actually thresholded candidates are evaluated before optional refits through
the existing support utility. A refit on a changed support is compared against
the raw candidate. `maximumSeconds > 0` enables a cooperative wall limit,
including seed copying, preparation, candidate evaluation and refits. These
operations cannot be interrupted midway. C++ also accepts a `cancelled`
callable; cancellation is checked before work and between safe operations.

Auxiliary state is lazy and private to each worker slot; it is never stored in
branch nodes or shared with the primary solver. Column norms are reused across
compatible nodes. The current implementation runs auxiliary work synchronously
on the coordinator after each primary batch, so all incumbent commits use the
latest value and retain its matching witness. It introduces no additional
threads or asynchronous tasks. Primary node solves retain their existing
parallel execution. No cancellation callback is exposed to Python.

`auxiliaryHistory` is populated only when `recordStatistics` is true. Each
entry records node identity, status, sweeps, refits, evaluated candidates,
incumbent improvements and elapsed total auxiliary work. `Completed` means the
auxiliary run stopped normally, including stagnation; it does not certify a
node. Budget, cancellation and failure preserve previously accepted candidates
and ordinary frontier processing. Auxiliary outcomes never enter the typed
lower-bound evidence channel. No new rigorous certificate is claimed.

Disabled and statically baseline instantiations require no auxiliary workspace
type or run contract; their work is guarded by `if constexpr`. Runtime Python
selection dispatches to concrete enabled/disabled template instantiations.
There is no auxiliary flag in coordinate loops. Performance benefits depend on
the instance and budget; improved candidates can still increase total runtime.
