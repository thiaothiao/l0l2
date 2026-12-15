# Fixed-curvature partition continuation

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
remain necessary, but no complete feature Gram is added by direction search.

Set `options.path.extendFirstPositive = true` to enable the optional general
optimality ray extension under `FirstPositive` (default `false`). It operates
on the fixed local model, including selected coordinates with zero curvature,
and validates the lifted endpoint and midpoint against the full node model.
Both explicit states and selected elimination are supported. Stored `regimes`
describe the initial traversal assignment; an extended ray is governed by
general optimality rather than those initial labels. `CertifiedFullCell` and
`RegimeOptimal` retain their existing behavior. Extension adds no LP pivots
and does not promote LP or global certificate statuses.

The node result exposes [`relocationDeltas()`, `relocationsByDelta()` and
`relocationsAt(delta)`](pathrelocations.md), delegating to its inner fixed-model
path and retaining original-coordinate endpoints and source metadata.

`result.solutionsByCardinality(A, b, zeroTolerance=0)` extracts actual-support
slices and raw least-squares loss extrema, including selected-coordinate zero
crossings and nonzero high tails. See the
[shared inner-path analysis guide](pathcardinality.md) for open-end limits,
partial coverage and Python ownership.

Include `l0l2/leastsquares/linear/partitioncontinuation.hpp` for
`PartitionContinuation<Scalar, Model>`. Aliases `PartitionBCRKSI`,
`PartitionWBCRKSI` and `PartitionOTRKSI` select existing BCR, fixed-weight and
canonical models. The generic template also accepts `WBCRKSIQModel`.
Data, preprocessing, beta, curvature and branch states remain fixed; only
delta varies. Extra ridge and outer weight/curvature optimization are excluded.

```cpp
using namespace l0l2::linearmodel::leastsquares;
using Path = PartitionOTRKSI<double>;
Path::Options options;
options.path.beta = 0.7;
options.path.strategy = Strategy::SequentialFromL2Solution;
options.path.relocation = PathRelocation::Exhaustive;
options.execution = PartitionExecution::EliminateSelected;
Path solver(options, OTRKappaModel<double>{kappa});
Path::Workspace worker; // Private to this chain/worker.
auto curve = solver.fit(A, b, states, nullptr, &worker);
auto stored = curve.solutionAt(0.6); // No additional solve.
auto query = solver.fitAt(A, b, 0.6, states); // Stops at the target.
auto evidence = solver.evaluateAt(A, b, curve, 0.6);
```

`options.path` uses the existing model's `BCRNEW::Param`. Inputs and fixed
curvature use original coordinates. Empty states mean all undecided;
`result.localToOriginal` describes the numerical mapping. Invalid public
inputs throw; rejected node matrix curvature returns `InvalidCurvature`.

## Optional node radial refinement

Set `options.refinement.family` to the existing
`CCDNodeCurvatureFamily::ProjectedMaximum`, `ProjectedUniformActive` or
`RidgeMaximum`. The shared CCD selector computes, respectively,
`q=c_max*d`, `q=d/k` with `k` counting positive d entries, or
`kappa=c_max*eta`. Geometry uses only undecided variables after eliminating
the paid selected variables with their original ridge beta; excluded variables
do not participate. The same geometry is used in explicit and reduced execution.

```cpp
PartitionBCRKSI<double>::Options radial;
radial.path.beta = 0.7;
radial.refinement.family = CCDNodeCurvatureFamily::ProjectedMaximum;
radial.refinement.shrinkFraction = 0.01; // Optional interior radial choice.
PartitionBCRKSI<double> refined(radial);
auto nodePath = refined.fit(A, b, states);
```

The option defaults to Disabled and conflicts with supplied fixed q, kappa or
weights. Selection happens once at the node before continuation starts; the
chosen curvature remains fixed as delta varies. Selected/excluded source
curvatures are zero. `result.refinement` contains local d/eta, kappa, multiplier
and active count in original undecided order; `refinementPolicy` records its
controls, and `sourceKappa` maps the chosen model to original coordinates.
For projected families, shrinkFraction scales the excess q, preserving beta;
for the ridge family it shrinks total kappa and may give negative derived q.

`fitChild` recomputes geometry for the child partition and corrects the parent
primal seed in that new model. `resume` retains the exact stored curvature and
geometry. Queries, children and resume reject changed radial controls; a new
family or shrink requires a new path. Worker caches include these controls and
the resulting model. Even explicit execution needs selected reduction to
compute geometry, and compatible selected factors remain reusable.
`avoidGram` is passed to the shared selector; active regime matrices remain
dense. Empty undecided sets produce empty geometry. Projected d=0 entries use
q=0, without multiplying an infinite multiplier by zero.

Every selection passes node curvature validation, and accepted path segments
retain the existing optimality/gap checks. Frontiers are numerical estimates;
rank uncertainty or a failed domain check remains a failure status. This option
does not invoke outer weight/curvature optimization. The original unpartitioned
continuation APIs and outer MaxMin solvers keep their existing interfaces.

## Branch states and endpoints

Undecided positive-curvature coordinates switch between zero, small +/- and
large +/- regimes. Selected coordinates pay beta*delta^2 even when zero and
follow unrestricted ridge stationarity. Zero-curvature undecided coordinates
also follow unrestricted stationarity, with no threshold division. Excluded
coordinates remain exactly zero. A selected sign/zero crossing changes no
branch state. Stored local regime label 5 means unrestricted.

The low seed is ridge over all allowed coordinates. Its sufficient plateau
ends at the minimum of `abs(xR[i])*sqrt(kappa[i]/beta)` over positive-curvature
undecided coordinates with nonzero ridge entries. An empty minimum is infinity.
The high seed is ridge over selected and zero-curvature undecided coordinates;
all others are zero. Its sufficient tail begins at the maximum of
`abs(gInf[i])/sqrt(beta*kappa[i])` over the remaining undecided coordinates.
An empty maximum is zero. Both seeds pass full node KKT checks.

The high seed is generally nonzero. Compatibility field
`result.path.zeroPlateau` stores that high seed, not a promise of zero
coefficients. Its coefficient tail is constant, while selected paid cost
continues quadratically in delta. `ridgePlateau` stores the low seed.
All-selected, all-excluded and all-zero-curvature nodes need no switching.

## Regimes, rank and search

`PartitionRegimeBuilder` assembles active stationarity and all zero/small/large
inequalities from actual local maps. It avoids a complete feature Gram;
active regime matrices and LP tableaux are still dense.
`PartitionRegimeAdvance` reuses checked LDLT factors and attempts diagonal
updates for localized small/large changes. Rank/residual failures use the
existing rank-revealing policy. Singular systems use the existing two-phase
LP on split unrestricted displacements. The anchor stays fixed; a feasible
endpoint in the same closed regime defines an affine segment through it.
No arbitrary ridge perturbation is added.
An endpoint residual solve removes accumulated stationarity roundoff without
changing the frozen anchor. The joining segment and endpoint inequalities
still undergo the same feasibility and full-model residual checks.

Fast search freezes blockers before simultaneous switches. Cycling or missing
blockers triggers exhaustive unvisited anchor-compatible assignments. Each LP
solves the whole assignment or returns positive feasible progress. Repeating
an assignment is not treated as a proof about every degenerate basis. Fresh
LP Phase I validates feasibility; the existing simplex backend does not export
reusable LP bases. `FirstPositive` and `RegimeOptimal` remain distinct stopping
rules. Full-cell progress solves the selected cell to its directional extreme.

Optional exhaustive relocation solves independent section and outgoing LPs.
Both representatives and their fixed-delta connection must pass full-model
validation. No anchor is assumed to have positive escape. Endpoints and
midpoints of accepted segments pass the existing KKT/Fenchel-gap evaluator.
These are numerical checks, not rigorous certificates.

Construction and advancement have C++ concepts. Existing factorization, LP
and executor policies remain interchangeable, alongside correction, validation
and relocation policies. `NoPartitionPathRelocation` disables representative
changes. `fitObserved` streams const core segments synchronously; xi coordinates
are finalized in the returned result. The default observation marker compiles
out callback work and builds no clocks, viewer tasks or auxiliary snapshots.

## Coverage and reuse

`result.path` reuses existing owned segments and canonical-xi queries.
`solutionAt` never solves or interpolates across gaps, and returns empty at
ambiguous relocations. Use `path.evaluateDelta(delta, representative)` to
select Left/Right/Midpoint or obtain the inverse Interval. `evaluateXi` follows
fixed-delta connections without dividing by a zero delta increment.

`Complete` means the requested target was attained. `path.fullPath` additionally
requires connected endpoint coverage and validated joins. Arbitrary interior
starts may leave `PartialCoverage` and explicit `unresolved` intervals. Other
statuses distinguish budgets, cancellation, exhausted local assignments,
degenerate stalls, invalid curvature, failed correction and numerical failure.
A regime failure never implies an infeasible node.
Numerical exceptions retain their diagnostic in `message` and preserve any
accepted prefix. Observer exceptions propagate to the caller.

Supply `initial=` for correction at an arbitrary starting delta. `resume`
checks the data, fixed adapter, traversal and target domain before joining
accepted coverage. It does not silently splice a changed corrected
representative into a published component. Resume also rejects changed
execution maps and rechecks stored segments under
the current numerical acceptance controls. `fitChild` validates ancestry,
inherits feasible fixed curvature or selects the child's radial model,
projects exclusions and corrects at a covered
parent parameter, choosing the ridge-side representative at a relocation.
Neither operation trusts an inherited basis.

An optional worker-owned `Workspace` retains selected factorizations for
compatible excluded children. Regime caches include transformed data,
curvature, maps and partition; changed geometry invalidates them.
`avoidGram` defaults to true and uses sample-space endpoint solves, domain
checks and selected reduction.
Within each fit, every search worker also caches `A^T A_J` for its latest
active set. Retained columns survive active-set changes; changing only regime
labels reuses both active and zero-coordinate constraint products. These
caches are scoped to the fixed transformed design of that fit, so selected
elimination, refinement and subsequent node fits cannot reuse stale products.
Storage is proportional to local coordinates times active coordinates per
worker; it can still be quadratic when all coordinates are active.
Ridge seeds with excessive stationarity residuals are refined through the
existing CCD correction policy before anchors are fixed, including at small
beta in float precision.
Fixed-weight normalization reuses the shared projection/snap routine and
validates on the actual node, avoiding the legacy adapter's dense root check.
Active regime factors and LP tableaux remain dense. Explicit execution avoids selected elimination; reduced
execution uses the existing reducer and affine selected recovery. Paid costs
are evaluated in the full model exactly once.

Exhaustive workers have private factors and LP state. Fast selection chooses
the first positive completed worker; Deterministic uses assignment order in
each batch. A continuation chain stays sequential. Assignment/cell budgets
apply per anchor, pivot budgets per LP and segment budgets per invocation.

`result.values` stores numerical quadratics about each traversal segment's
starting delta, including paid costs. Relocations have no delta polynomial.
These are relaxation values, not original-support lines in rho and not pruning
certificates. `evaluateAt` recomputes full-model evidence at a covered delta
and rejects changed target/model provenance.

## Branch and bound and Python

Include `branchandbound/partitionpathbound.hpp` for `BBPartitionPathBound`.
Compose it with the existing `BranchAndBound` engine. It queries or corrects
at the exact node delta. Only the numerical dual enters its numerical lower
slot; a primal alone, another-delta bound or a polynomial value never prunes.
Strict reliability still requires independent rigorous evidence. The existing
original-support candidate channel stays separate. Tree workers force inner
path workers to one, maintaining one concurrency budget.
For wide designs, enable the BB options `avoidGram` and `avoidHessian` as well
as path product preprocessing to omit the outer reducer's unused feature
Hessian. This does not remove the path's active regime matrices.

Python exposes `PartitionContinuationf/d`, `PartitionPathOptionsf/d`,
`PartitionPathResultf/d` and `PartitionPathStatus`. Configure `.path` controls
and at most one of `weights=`, `q=` or `kappa=`; omitting all selects BCR.
Methods are `fit`, `fitAt`, `fitChild`, `resume`, `evaluateAt`. Results expose
`solutionAt`, `evaluateDelta`, `evaluateXi` and the existing `.path` result.
`partitionPathBranchAndBoundf/d` accepts existing BB options, `pathOptions`
and the same fixed-model inputs. Calls own inputs before releasing the GIL;
result arrays are independent copies. Existing split scalar translation units
are reused, and the source-distribution manifest already includes these headers.
Set `PartitionPathOptionsf/d.refinement.family` and `.shrinkFraction` using the
shared `CCDNodeCurvatureRefinementf/d` controls. Supply no fixed `weights`, `q`
or `kappa`. Both `PartitionContinuationf/d` and
`partitionPathBranchAndBoundf/d(pathOptions=...)` support this optional selection.
Result `refinement` and `refinementPolicy` are owned copies.

Tests compare partitions, both directions/backends, zero curvature, selected
sign changes, analytic/flat endpoints, CCD gaps, relocation, worker selection,
resume/child identities and exhaustive support bounds. Supported arithmetic
is float/double; rigorous certificates and sparse/matrix-free regime solvers
are not supplied.

Partition continuation shares BCRNEW curve types and controls, but uses its own
partition-regime advance kernel. Its factorization and diagonal-update guards
are separate from unpartitioned BCRNEW's inverse cache.

Each fit keeps at most eight recently computed curvature evaluations, keyed by
exact local coefficients and delta. Validation and segment storage can reuse
the same endpoint or midpoint evidence. The model, partition, centering and
target remain fixed during this fit; the evidence cache is discarded before
another fit, child correction or resume. It is never retained in a node
workspace or shared by search workers. All existing KKT and gap checks remain
in place, and numerical dual estimates remain uncertified.
Evidence evaluation computes its own raw gradient, so the temporary lifted
point omits that unused gradient; stored/public points retain their gradients.
See the [partition snapshots](../../../tests/snapshots/README.md) and
[partition benchmark](../../../tools/bcrnew_benchmark.md) for regression
coverage and measurements.

When a direction-first partition segment fails independent full-model
validation, the controller retries that same frozen-anchor assignment with
the legacy endpoint-refined regime solve. It accounts for the remaining pivot
budget and accepts the reference segment only if the original KKT and Fenchel
checks pass. No tolerance is relaxed and no relocation is inferred. This
fallback can matter for long float rays with small ridge coefficients.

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
