# BCRKSI and WBCRKSI

Include `<l0l2/leastsquares/linear/ksi.hpp>` or `<l0l2/core.hpp>`.
Both names select the **same coefficient-driven continuation engine** as
`BCRNEW`; its original one-argument constructor remains available.

```cpp
using namespace l0l2::linearmodel::leastsquares;
using Solver = WBCRKSI<double>;
Solver::Param options;
options.relocation = PathRelocation::Exhaustive; // default: Disabled
options.extraRidge = 0.0;                       // fixed for the whole run
options.workers = 4;                            // default: 1
options.delta = -1;                             // full path
Solver solver(options, WBCRKSIModel<double>{omega});
auto path = solver.fit(A, b);

auto point = path.evaluateXi(0.5); // optional Solution: x, delta, intercept, grad
auto inverse = path.evaluateDelta(
    0.5, Solver::Result::Representative::Interval);
// inverse->ambiguous, inverse->xiBegin, inverse->xiEnd, inverse->value
```

For BCRKSI use `BCRKSI<double> solver(options)` with the corresponding
`BCRKSI<double>::Param` type. A nonnegative `options.delta` stops computation
at that target; negative requests the whole finite parameter interval.
Weights are fixed, finite, nonnegative and sum to one; they are validated
using the existing weighted CCD implementation, with no silent normalization.
That implementation also supplies rank-aware residual-projection curvatures.
With an intercept, projection geometry uses the centered design.

The construction coefficients are `q, kappa, a, h` in `path.coefficients`.
Extra ridge adds `extraRidge * ||x||^2` to the objective and stationarity;
it does not change those coefficients. The initial ridge solve uses
`Q + (beta + extraRidge) I`. Both analytic endpoint plateaus remain cached.

## Computation and relocation

`FirstPositive` returns the first positive feasible endpoint of a singular
regime solve. `RegimeOptimal` maximizes progress within the chosen assignment.
They coincide for nonsingular prescribed dictionaries. Local searches fix
the anchor and signs, retain pre-pivot blocker identities, try simultaneous
switches, backtrack through individual blocker alternatives, then enumerate
all unvisited assignments. Singular systems use a rank-revealing Eigen
factorization and an exact-anchor nullspace parameterization; an internal
two-phase LP backend handles general feasibility without moving the accepted
anchor. Column updates are guarded and periodically refreshed.

`PathProgress::Hybrid` first uses local continuation, then the configured
relocation fallback. `Fast` uses the local search only.
`CertifiedFullCell` requires enabled relocation and directly optimizes
canonical cells to their directional parameter extremes. Its successful-cell
ledger survives anchor changes. It optimizes complete cells with symmetric
zero-correlation bounds, rather than treating a local assignment as a global
cell. Under exact complete LP solves its finite-cell counting argument is
the one in the reports; floating-point runs retain numerical/work statuses.

Exhaustive relocation enumerates five states per coordinate (zero, small
positive/negative, large positive/negative). Two independent LPs certify a
point in the current parameter section and an outgoing endpoint in that same
cell. The accepted path explicitly connects the original anchor to the new
representative at fixed delta before continuing. Global signs may change.
The search is exponential; `maximumCells`, `maximumAssignments`,
`maximumPivots`, and `maximumSegments` bound distinct kinds of work.
No finite-escape guarantee is assumed for a fixed anchor.

Even when the endpoint parameters coincide, full-path completion requires
connecting the ridge and zero representatives. Disabled relocation returns
`RelocationRequired` for the weighted scalar jump, including this terminal
case. Budget, cancellation, failed validation, and unresolved auxiliary solves
are never reported as exhaustive mathematical infeasibility.

## Curves and queries

`segments` retains computational traversal order for compatibility.
`curve` is oriented from ridge toward zero; each segment has `xiBegin`,
`xiEnd`, `begin`, `end`, and `relocation`. Parameter duration equals the delta
change; each nontrivial relocation uses `relocationDuration` (default one).
The ridge plateau has `delta = xi`; the zero tail begins at `xiZero` and has
`delta = deltaZero + xi - xiZero`. No infinite endpoint is stored.

`evaluateXi` returns the unique curve point or `nullopt` in a coverage gap.
`evaluateDelta` requires `Left`, `Right`, `Midpoint`, or `Interval` at a
relocation. Interval queries return the inverse xi interval without choosing
a point; other choices return an explicit representative. Queries use ordered
segment indices for logarithmic lookup, apart from scanning a relocation chain.
`solutionAt`
continues to support ordinary delta interpolation and endpoint plateaus,
but returns `nullopt` at an explicitly stored relocation to avoid choosing
a representative implicitly. Threshold and curve coordinates must be finite
and nonnegative.

`fullPath` means the entire finite interval and both endpoint representatives
are connected; `status == Complete` alone can mean just a target fit.
Partial zero-start curves cannot know the durations of missing lower-parameter
relocations: `xiOriginKnown` is false and `evaluateXi` rejects that unfinished
curve outside the known ridge plateau. Delta queries can still use accepted
segments; their xi intervals are relative to the stored component in that
case. Inspect `xiOriginKnown` and the query's `xiKnown` before treating them
as global coordinates.

## Backends, validation and limits

`PathModel`, `PathFactorization`, `PathLPBackend`, and `PathExecutor` constrain
the actual static signatures. `PathStrategies<Scalar, LA, LP, Executor>` owns
backend objects; `SerialPathExecutor` and `AsyncPathExecutor` are supplied.
Independent candidate tasks own solver copies and numerical caches. Ordered
selection waits for earlier candidates; fast selection chooses the first
positive completed candidate and requests cooperative cancellation of the
remaining batch. Tasks are joined before committing a segment.
The engine does not alter process-wide Eigen threading settings.

```cpp
using Backends = PathStrategies<double, EigenPathFactorization<double>,
    DensePathSimplex<double>, SerialPathExecutor>;
using SerialSolver = WBCRKSI<double, Backends>;
```

`tolerance` supplies defaults; nonzero `rankTolerance`,
`feasibilityTolerance`, `stationarityTolerance`, `eventTolerance`, and
`progressTolerance` separate numerical roles. Stationarity is checked using
the original design and targets, with endpoints and interior samples on
accepted parameter/relocation segments. LP primal constraints are checked
before returning a feasible candidate. `Solution::dualityGap` is not filled
by continuation; tests recompute independent CCD Fenchel certificates.
Counters report assignments, singular assignments, canonical cells, LP pivots,
factorizations, column updates, and accepted relocations. `reuseDictionary=false`
forces cold dictionary solves for comparison with the updated path.

The current relocation backend is exhaustive canonical-cell search. The
optional local-face heuristics and experimental LARS-like constrained-QP
backend are not shipped. Dense Gram matrices and dense simplex tableaux target
small to medium problems, especially for degenerate canonical-cell search.
The fixed coefficients and supplied backends have no virtual hierarchy or CRTP.
