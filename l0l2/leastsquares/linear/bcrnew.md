# BCRNEW continuation

The optional `directionFirst` path control defaults to `false`. Under
`FirstPositive`, it solves the normalized outgoing direction at a frozen anchor,
then computes the maximal step within the chosen closed regime. Set
`param.directionFirst = true` for BCRNEW, or
`options.path.directionFirst = true` for partition continuation (the same field
is exposed in both Python precisions). `RegimeOptimal` and `CertifiedFullCell`
retain their existing strategy. The legacy strategy remains selectable by
leaving the control false.

The reduced solve reuses worker-local active products and guarded factors;
singular assignments use a direction-feasibility LP, including nullspace
freedom. Both zero-correlation inequalities govern zero coordinates. Existing
global blocker switching, bounded exhaustive assignment search, cancellation,
relocation and numerical validation remain in force. Direction feasibility
is numerical evidence, not a rigorous sparse optimality certificate; budgets
and uncertain solves retain partial-search semantics. No speedup is promised.
`extendFirstPositive` is independent and can additionally extend the accepted
ray beyond its initial regime using general optimality. Active dense systems
remain necessary. Native direction-first traversal uses raw design products
without constructing the legacy full or signed Gram. Model preparation and
canonical relocation can still require dense matrices.

Boundary activity uses `eventTolerance` scaled by the original inequality
terms. A strictly positive outward derivative larger than
`10 * feasibilityTolerance * (1 + abs(parameterCoefficient) + rowNorm * slopeNorm)`
is a blocker; a positive derivative inside that ambiguity band returns numerical
uncertainty. The maximal-step ratio test retains every positive outward rate,
including small ones. No derivative is clipped to manufacture progress.

Direction-first also supports exact zero curvature: those coordinates obey
unrestricted ridge stationarity. Its high-parameter plateau can therefore be
nonzero; the existing `zeroPlateau` result field stores that high plateau.
No division by a zero threshold coefficient is used. The default legacy
strategy retains its `UnsupportedBoundaryPath` behavior for zero curvature.

`Param::extendFirstPositive` defaults to `false`. With `FirstPositive`, set it
to `true` to extend each validated physical witness along its fixed direction
using the full model optimality conditions. The scalar search resolves
zero/small/large cases along the ray and retains only its connected feasible
prefix, rather than retaining the originating regime LP's bounds. It uses raw
design products without a new Gram matrix. Endpoint and midpoint validation
remain enabled; a failed extension retains the validated original witness.
`RegimeOptimal` is unchanged. Ray extension does not promote a `Positive` LP
status to `Optimal` or provide a global sparse optimality certificate. A longer
step is not guaranteed, especially for transverse threshold events.

Stored inner results expose [`relocationDeltas()`, `relocationsByDelta()` and
`relocationsAt(delta)`](pathrelocations.md) for accepted fixed-delta segments,
including owned endpoints, xi provenance and numerical diagnostics.

Stored inner results also provide
[`solutionsByCardinality(A, b, zeroTolerance)`](pathcardinality.md), returning
per-cardinality affine slices and raw least-squares loss extrema with explicit
attainment flags. It includes analytic plateaus and splits internal zero crossings.

`#include <l0l2/leastsquares/linear/bcrnew.hpp>` (also included by `core.hpp`).

```cpp
using namespace l0l2::linearmodel::leastsquares;
BCRNEW<double>::Param param;
param.beta = 1.0;
param.delta = -1; // full finite path; nonnegative values request a target
param.strategy = Strategy::SequentialFromZeroSolution;
param.stopping = BCRNEW<double>::StoppingMode::RegimeOptimal;
param.workers = 4; // default 1: serial exhaustive search
param.selection = BCRNEW<double>::Selection::Deterministic;
auto result = BCRNEW<double>(param).fit(A, b);
if (auto solution = result.solutionAt(0.5)) {
    // solution->x, solution->intercept, solution->grad
}
```

The objective is `||Ax-b||² + sum r_delta(x_i)`, where the inner penalty
is `2 beta delta |x_i|` and the outer penalty is
`beta x_i² + beta delta²`. `delta` is the coefficient threshold, not
an L0 penalty weight. The alternative strategy is
`SequentialFromL2Solution`. `Strategy::Parallel` is rejected: parallelism
here applies to boundary assignments, configured with `workers`.

`Result::segments` contains owned affine endpoints in traversal order.
Interpolate both coefficients and intercepts linearly. Full paths cover
`[0, ||Aᵀb||∞/beta]`, including the ridge plateau. Above that interval the
solution is zero (the centered intercept is the target mean). When `Aᵀb=0`,
an empty segment list represents the constant zero path. For target fits,
`Result::solution` is the requested solution on success, including targets
on either endpoint plateau. Input validation throws; continuation failures
return the last accepted solution and an explicit status.

`result.solutionAt(delta)` returns `std::optional<Solution<Scalar>>` by value.
It returns exact stored endpoints or interpolates coefficients, intercept,
and loss gradient inside a stored segment, in either traversal direction.
For all nonnegative thresholds, it also returns the cached ridge solution
when `delta <= ridgePlateau->delta` and the cached zero solution when
`delta >= zeroPlateau->delta`. Coefficients, intercept and gradient remain
constant on each plateau; returned threshold metadata matches the request.
Both endpoint solutions are cached during fitting, including target-only and
partial paths; zero-start fits therefore also perform one ridge factorization.
Lookup performs no new solve and does not compute a duality gap.
An unfinished interior interval returns `std::nullopt`.
A result containing just one solution can also answer its exact threshold.
Negative or nonfinite thresholds throw `std::invalid_argument`. An empty,
default-constructed result returns `std::nullopt` for valid thresholds.

The anchor and signs remain fixed throughout each regime search. In the
nonsingular case the LP is an exact dictionary ratio test; blockers are
recorded by coordinate/basic-variable identity before the pivot. Their
assignments switch simultaneously. Every new batch is rank checked; no
claim of batch nonsingularity or guaranteed escape is made. Revisits,
singularity, absent blockers, or disabled acceleration trigger exhaustive
enumeration of all unvisited boundary assignments.

Rank preprocessing uses Eigen full-pivot LU. A consistent prescribed
system is parameterized relative to the original anchor using a particular
direction and a kernel basis. Nonnegativity becomes a slack-basis LP with
split free variables and Bland pivot rules. Every returned segment starts
at the original anchor, even if the endpoint LP has multiple solutions.
`FirstPositive` stops this LP at its first positive feasible objective;
`RegimeOptimal` optimizes it to completion. In a nonsingular assignment the
single ratio-test pivot satisfies both stopping policies.

Nonsingular dictionaries reuse an inverse through guarded column updates,
with a full inverse residual audit every eight cached assignment evaluations
and refactorization after at most 32 assignment evaluations. Every computed
direction is checked against the current dictionary after residual correction.
A failed cached direction is retried with a fresh factorization; failure of
the fresh direction is reported as a numerical failure.
The zero endpoint uses local diagonal solves; full-support
ridge initialization reuses its LDLT factorization for the signed dictionary.
Matrices are compared when signs, representations, or anchors
change, so stale signed dictionaries are never reused unchanged. Exhaustive
workers own separate caches, and share only read-only problem/anchor data.
Nonsingular directions receive one residual correction against the current
dictionary before continuation, limiting accumulated error from inverse column updates
over long threshold intervals. Upper-slack feasibility uses the scale of
the threshold and basic variable being subtracted; small ridge/model
coefficients can put these quantities far above coefficient magnitudes.
These checks preserve the fixed anchor and the segment stationarity checks.
At most `workers` assignments are in flight. Deterministic selection uses
enumeration order; fast selection uses the first positive completed result
in the current batch. All workers are joined before accepting a segment.

Accepted segments are checked against normalized BCR stationarity residuals
at their start, midpoint, and end. The regime equations and inequalities
describe the entire affine segment; these checks also detect numerical
drift. `optimalityResidual` reports the maximum of these checks. This is a
stationarity residual, not a Fenchel duality gap; the inherited
`Solution::dualityGap` field is not computed by this solver.
Raw-operator gradients at the start, midpoint and end are computed independently
and reused when validating the accepted candidate. Each worker owns its
candidate gradients; the accepted endpoint gradient becomes the next anchor's
gradient. Constant Gram and correlation norms are computed once per fit.
With `Param::avoidGram=true`, the Gram Frobenius norm is accumulated in blocks
on the smaller of feature and sample space, using `||A^T A||_F = ||A A^T||_F`; this preserves the
normalization without retaining a complete Gram. With `r=min(m,n)`, work is
`O(m*n*r)`. Each explicit product block uses at most `32*r` scalars,
in addition to Eigen's multiplication buffers. It is not a stochastic norm
estimate; avoiding storage does not remove the cost of all
pairwise inner products on the smaller side.
In this mode, normal traversal computes gradients through the raw design and
caches only the Gram columns needed by the current regime. Coordinate signs are applied
while assembling the dictionary, without a complete signed Gram copy.
Ridge endpoints factor the smaller feature- or sample-space system.
Model-specific curvature preparation can still form a dense Gram, and
exhaustive relocation materializes one for the existing canonical-cell backend.
The option defaults to false to preserve legacy boundary arithmetic and its
strict regression snapshots. The legacy backend reuses its existing Gram for
the norm. Product arithmetic can subdivide an equivalent path differently;
both backends are compared against the frozen curves at endpoints and midpoints.
The [frozen regression snapshots](../../../tests/snapshots/README.md) cover
path geometry, queries and stopping statuses in both precisions. The
[profiling protocol](../../../tools/bcrnew_benchmark.md) compares a frozen
pre-change header against the current implementation without production timers.

`ExhaustedSearch` means all assignments were tested without a positive
step under the configured numerical rank and feasibility tolerances.
It does not assert that every BCR anchor admits positive escape, or certify
exact-arithmetic impossibility. Detected simplex cycling/nonfinite
arithmetic or failed segment validation returns `NumericalFailure`.
`SegmentLimit` is separate from exhaustion. Exhaustive search is exponential
in boundary size. Dense dictionaries and inverse caches, LU preprocessing,
and the singular tableau target small to medium dense problems; no scalability guarantee is
claimed for large degenerate boundaries.

### Virtual boundary alternatives

Set `stopping = StoppingMode::FirstPositive`, `directionFirst = true`, and
`virtualAlternatives = true` on the path parameters (`options.path` for
partition continuation). Both controls default to false. Python exposes the
same fields for float and double. `maximumDirectionUpdates` defaults to 32;
zero forces a fresh pivoted QR instead of a row update. `reuseDictionary=false`
also forces fresh solves. `RegimeOptimal` and `CertifiedFullCell` retain their
existing strategy.

This route retains a common coordinate layout over nonzero and ambiguous zero
coordinates. An inactive zero coordinate has an explicit unit-row equality.
Only active equalities and regime inequalities govern feasibility and the
maximal step; inactive alternatives never restrict the ray. Raw design products
and cached active Gram columns supply the system without a complete feature
Gram. Dense factors on this common support remain necessary.

The inherited assignment is tested first. Zero or one ambiguous coordinate
uses a serial fast path without a registry or thread-pool submission. Larger
searches exchange the lowest original-index eligible blocker, then enumerate
untested complete assignments when blocker choices repeat or run out. The new
route is serial to preserve the current dictionary; the legacy strategy keeps
its existing optional parallel search. Assignment, pivot and cancellation
controls still apply.

Checked row replacements update an orthogonal/triangular dictionary. A failed
update triggers a fresh rank-revealing QR, and singular equalities use the
existing normalized direction-feasibility LP with nullspace freedom. The LP is
rebuilt on fallback; this implementation does not reuse a lifted simplex basis.
Virtual equations retain their raw coefficients, RHS, row identity and
inverse-action multipliers with generation tags. Lazy refresh is the default;
`VirtualDirectionQR<Scalar, true>` selects eager refresh statically. Native
BCRNEW accepts it as its fourth template argument; partition continuation can
use it through its `PartitionRegimeAdvance` policy. A constrained
`LowestIndexVirtualBlocker` policy is independently replaceable. Compatible
factors survive accepted anchors; virtual data is invalidated on anchor or
orientation changes. Model/branch workspaces retain their existing identity checks.

`factorizations`, `updates`, `directionReuses`, `virtualRefreshes` and
`directionRetries` report actual numerical work. A floating-point search that
finds no direction remains unresolved, rather than a certified local or global
exhaustion. Optional relocation continues through the existing independently
validated controller and is recorded at constant delta. Numerical ambiguity,
work limits and cancellation never imply global path completion. Partition
`resume` retains its existing path checkpoint semantics; interrupted local
assignment searches restart at the frozen anchor rather than persisting a
simplex dictionary or assignment registry.

This option is independent of `extendFirstPositive`, which may extend an
accepted physical ray through general optimality. No universal speedup or
full-path completeness certificate is implied.


Continuation row forms use `RegimeCode` (`std::uint8_t`) and `RegimeLabels`
(`std::vector<RegimeCode>`), declared in `pathmodel.hpp`. Each working label
element occupies one byte; public labels and search traversal are unchanged.
Working assignments are not bit-packed. C++ custom regime
builders, callbacks and explicit keys should use `RegimeLabels` instead of
`std::vector<int>`. Native BCRNEW codes are 0 through 8; partition labels are
0 through 5 and canonical relocation labels are 0 through 4. Python partition
`regimes` remains an owned list of lists of integers. This reduces label payload
by 75% on platforms with four-byte `int`; it does not guarantee faster scalar
comparisons or end-to-end solver speedups.

Anchor-local visited/scheduled keys and native BCRNEW pending branches now store
only ambiguous coordinates. A coordinate with `r` alternatives uses
`ceil(log2(r))` bits: native binary boundaries use one bit; partition boundaries
with three or five choices use two or three bits. The first 64 bits are inline,
with additional 64-bit words only when needed. Fixed coordinates use no key
bits. Layouts are rebuilt at each anchor; keys are never compared across
layouts. Search order, budgets and status meanings are unchanged. Numerical
workers and public results retain `RegimeLabels`; canonical relocation keys
that persist across anchors also retain their full labels. Compact keys reduce
retained assignment payload and avoid per-key heap allocations up to 64 bits;
container nodes and the per-anchor layout still have overhead. No universal
runtime speedup is implied.
