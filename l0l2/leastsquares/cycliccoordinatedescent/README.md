# Detailed cyclic coordinate descent

All supported CCD families use the same prepared-worker contract and
`CyclicCoordinateDescentDetails` orchestration. BCR, Lasso and Elastic Net use
`GenericCyclicCoordinateDescent` with their model implementations. Direct-q uses
that wrapper with its static scalar/tie/cache/validation policies. Weighted BCR
keeps its `fromCurvature` factory and delegates its detailed worker to direct-q
after computing fixed projected coefficients.

There is one engine contract; the earlier scalar-only engine and shared atomic
early-exit flag have been removed. Geometry is prepared once per solve, and each
initialization owns its coefficients and residual cache. BCR/Lasso/Elastic Net
reuse raw-design column norms and the existing PCG ridge initializer, without
constructing a Gram matrix. Direct-q/weighted initialization and zero-curvature
dual solves also use PCG. General curvature PSD validation and the opt-in dense
selected reduction retain their matrix requirements.

## Point queries and stopping

```cpp
using namespace l0l2::linearmodel::leastsquares;
const BCRRegressor<double> solver({0.6, 0.7, false, Strategy::Parallel, 1e-9});
auto result = solver.solve(A, b);
auto repeated = solver.solve(A, b, &result);
auto solution = solver.fit(A, b);
```

Every family exposes const `solve(data, targets, warm, initial, states)` and
const `fit(data, targets)`. Defaults are null seeds and empty restrictions.
`fit` returns the existing `Solution`; `solve` returns model-specific detailed
diagnostics. A nonfinite initial point or invalid public input throws.

For BCR/Lasso/Elastic Net, `Result` is `CoordinateDescentResult<Scalar>` and
`Status` is `CoordinateDescentStatus`. Its evaluation contains `primal`,
`absoluteGap`, `numericalDualEstimate`, `kktInfinity`, and `normalizedKkt`.
Weighted and direct-q results retain their curvature evaluation, fixed
coefficients, scalar safeguards and tie diagnostics.

| Status | Meaning |
| --- | --- |
| `Converged` | Global first-order residual passed the configured tolerance. |
| `SweepLimit` | The exact per-worker sweep budget was used without convergence. |
| `Stagnated` | Repeated negligible coordinate movement without global optimality. |
| `NumericalFailure` | An update or its numerical evidence could not be evaluated finitely. |

`Converged` is numerical first-order evidence, not an exact or rigorously rounded
lower certificate. At a numerical failure, the solution is the last fully
evaluated iterate; it can be empty if even the initial evaluation failed.
`fit` throws on `NumericalFailure` and returns finite approximations for the
other work-limited statuses.

The original parameter constructors/defaults remain available. BCR/Lasso/Elastic
Net `tolerance` now controls the normalized global optimality residual rather
than coordinate movement. `maximumNumberOfIterations` is an exact sweep cap,
without the old extra sweep. Both parallel initializations finish independently;
selection prefers a usable result, then convergence, then a smaller normalized
residual. Exact ties retain the ridge result. A failed worker cannot displace
a usable worker.

## Warm starts and histories

The immutable parameter constructors append `recordHistoryInput=false` and
`allowChangedModelWarmStartInput=false`, also available under their field names
as Python constructor keywords. Histories contain the initial evaluation and
every completed-sweep evaluation. Enabling changed-model warm starts reuses
only a primal vector, rebuilding all numerical state.

An explicit initial vector takes precedence over a warm result. Warm starts
require matching data identities, finite compatible coefficients and the
model's fingerprint rules; BCR additionally checks restriction identities.
Original-model identities include penalties/intercept for BCR/Lasso/Elastic
Net. Direct-q/weighted models retain their q/beta/extra-ridge fingerprint rules,
which allow changing the query threshold. These fingerprints are conservative
cache checks, not adversarial integrity guarantees.

C++ data are borrowed until all workers return. Do not change input arrays
concurrently. Standard model state is immutable during a solve; custom const
policies must support concurrent invocation for parallel starts. Python copies
call inputs and warm data before releasing the GIL. Result solution arrays are
returned as independent copies.

## Coordinate restrictions and geometry

BCR accepts `Unknown`, `Zero` and paid `Nonzero` branches. `Nonzero` means the
quadratic paid-support relaxation and may itself attain zero. The paid constant
remains in its primal objective and absolute gap. Use the fifth `solve` argument
for restrictions, or the existing static `fitStates(param, A, b, states)` entry
point. Weighted/direct-q/canonical CCD now share these paid-support semantics.
Lasso and Elastic Net explicitly report unsupported paid-support partitions.
See [partitions and selected reduction](../partitions.md) for node-domain
validation, objective distinctions, maps and the optional child OTR backend.

Implementation `prepare` is now const and returns a prepared object; callers
should retain its result instead of expecting mutation of solver geometry.
`WeightedBCRGeometry` is the explicit mutable projection workspace for callers
that need q, kappa, thresholds, scalar geometry checks or path coefficients.
`WeightedBCRImplementation` is the immutable detailed worker adapter.

## Regression coverage

`coordinatedescent` checks float/double results against independent exhaustive
orthant/penalty-region solves, including singular/zero-column inputs, intercepts,
all start strategies, endpoint formulas, weighted coefficients and all 27
three-coordinate BCR restriction assignments. This baseline passed on the
previous engine before migration.

`coordinatedescent_detailed` checks statuses, exact budgets, warm-start identities,
history, explicit-seed precedence, numerical failures and scaled problems whose
small coordinate changes do not imply optimality. Existing solver, curvature,
branch-and-bound and Python integration tests exercise downstream contracts.
