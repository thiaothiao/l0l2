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

The C++ detailed APIs are not yet exposed as new Python classes; existing
Python `SimpleBranchAndBound` entry points continue to use the corrected engine.
