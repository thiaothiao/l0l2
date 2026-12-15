# Python solver API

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

`PathOptionsf/d.extendFirstPositive` defaults to `False`. Enable it with
`PathStoppingMode.FirstPositive` to extend the physical ray using full model
optimality conditions. Partition paths use the same control through
`PartitionPathOptionsf/d.path.extendFirstPositive`. This uses raw design
products, preserves fixed anchors, and leaves `RegimeOptimal` unchanged.

`ElasticNetPathf/d` computes the fixed-positive-`betaPrime` Elastic Net path
in `gamma`. Configure `ElasticNetPathOptionsf/d`; `fitAt(data, targets, gamma)`
computes a target, whereas `result.solutionAtGamma(gamma)` queries stored
coverage and returns `None` in a gap. Results include explicit gamma points,
raw loss, numerical dual gaps and KKT diagnostics. See the
[Elastic Net path guide](../l0l2/leastsquares/linear/elasticnetpath.md).

The [production example](../examples/production/python.md) runs four inner full
paths plus Elastic Net with `betaPrime=beta` and plots loss versus cardinality
using minimum/maximum error segments in two panels: raw least-squares loss
and loss plus `beta*||x||^2`. Both use unconnected scatter markers and support
interactive viewing and headless figure export.

`PathResultf/d` and `PartitionPathResultf/d` expose `relocationDeltas()`
(sorted unique thresholds), `relocationsByDelta()` (dictionary of record lists),
and `relocationsAt(delta)` (exact stored threshold query). Each owned
`PathRelocationInfof/d` contains `.segment`, `.sourceSegment`, `.sourceInCurve`
and `.xiKnown`. The segment retains both solutions, xi bounds, residual and
optional endpoint evaluations. Repeated thresholds retain separate segments;
partial coverage is not extended. See the [relocation query guide](../l0l2/leastsquares/linear/pathrelocations.md).
These methods do not apply to outer solvers.

`PathResultf/d.solutionsByCardinality(data, targets, zeroTolerance=0)` and the
same method on `PartitionPathResultf/d` and `ElasticNetPathResultf/d` return a dictionary of owned
`PathCardinalityGroupf/d` values. Inspect `.segments`, `.minimum` and `.maximum`;
extrema expose `.loss`, `.attained`, optional `.solution` and `.limit`.
Groups also expose `.minimumRegularized` and `.maximumRegularized` with
those same records for loss plus `.beta*||x||^2`. The weight comes from
the path's beta (betaPrime for Elastic Net), without any separate extraRidge.
The intercept is unpenalized and the two objectives have independent extrema.
Loss is the unregularized sum of squared residuals, including the stored
intercept. Zero crossings and relocations are split, open-end bounds are
distinguished from actual solutions, and partial-path gaps are not bridged.
For Elastic Net, the shared delta fields contain gamma, ridge is an isolated
point at zero, and the analytic zero tail starts at `gammaZero`.
See the [inner-path cardinality guide](../l0l2/leastsquares/linear/pathcardinality.md).
Outer solver results do not receive this API.

`PartitionContinuationf/d` adds fixed BCR, weights, direct q or canonical kappa
paths on paid coordinate partitions. `PartitionPathOptionsf/d.path` reuses
the existing path controls. Select `execution` for explicit states or selected
elimination. Methods include `fit`, stop-at-target `fitAt`, corrected
`fitChild`, provenance-checked `resume`, and node-scoped `evaluateAt`.
`partitionPathBranchAndBoundf/d` composes these paths with the existing search
engine and numerical dual bounds. See the [partition continuation guide](../l0l2/leastsquares/linear/partitioncontinuation.md)
for nonzero high tails, zero curvature, relocation lookup and partial statuses.

Direct ridge constructors `LDLTL2Regressorf/d` and `QRL2Regressorf/d` accept
`avoidGram=False`. Set it to `True` to factor `A*A.T+beta*I` and recover
`x=A.T@y`, with the same intercept and objective scaling. This option is
intended for wide designs and still uses sample-sized dense workspace.
`PCGL2Regressorf/d` already avoids both Gram matrices. See the
[ridge guide](../l0l2/leastsquares/l2regressor/README.md) for ownership and
numerical limitations.

Set `DirectQWeightedBCRParamf/d.avoidGram=True` or
`BBOptionsf/d.avoidGram=True` to opt into CCD execution without a feature Gram.
The partitioned CCD functions use the same parameter flag. Shared
`computeRidgeCurvaturef/d` and `computeRidgeCMaxf/d` accept `avoidGram=True`;
`largestGramEigenvaluef/d(data, avoidGram=True)` uses singular values.
`ProductCurvatureValidatorf/d` and `ProductKappaValidatorf/d` expose the
sample-space feasibility test. Its evidence has `usesSampleInertia=True`
and no feature minimum-eigenvalue estimate. See the
[storage and numerical contracts](../l0l2/leastsquares/partitions.md#optional-execution-without-a-feature-gram).
The option defaults to false and is rejected by the existing outer MaxMin and
legacy continuation BB interfaces. The separate partition-path adapter supports
product preprocessing while retaining dense active regime systems.

`BBOptionsf/d.avoidHessian=True` independently skips the reduced Schur Hessian
for CCD bounds, retaining dense selected-variable solves and validation.
It defaults to false; `avoidGram=True` already implies that omission. This
option also rejects existing outer MaxMin/legacy continuation BB configurations.

CCD node relaxations optionally accept `CCDNodeCurvatureRefinementf/d` with
`family=CCDNodeCurvatureFamily.ProjectedMaximum`, `ProjectedUniformActive`
or `RidgeMaximum`, and `shrinkFraction` (default zero). Pass `refinement=` to
`solvePartitionedCurvaturef/d` with empty fixed q/kappa, or set
`BranchAndBoundf/d.refinement` on a CCD BCR/WBCR or state bound. Node-local
d/eta, radial multiplier, active count and applied kappa are available from
partition results' `refinement`. The [partition guide](../l0l2/leastsquares/partitions.md#optional-radial-refinement-for-ccd)
specifies geometry, cost, numerical limitations and original-index mapping.
`PartitionPathOptionsf/d.refinement` reuses these controls for
`PartitionContinuationf/d` and `partitionPathBranchAndBoundf/d(pathOptions=...)`,
without fixed q/kappa/weights. Curvature is selected once per node and held
fixed along delta; a child selects its own geometry, while resume retains the
stored model. Results expose owned `refinement` and `refinementPolicy`.
Outer MaxMin and the legacy unpartitioned continuation APIs do not support it.

All supported solver families are available in `l0l2.linearmodel`. Names ending
in `f` use float32 and names ending in `d` use float64. Existing constructors
and names remain available.

| Family | Python interface, followed by f/d |
| --- | --- |
| BCR CCD | `BCRRegressor`, `BCRRegressorParam` |
| Legacy simplex-weight WBCR CCD | `WeightedBCRRegressor`, `WeightedBCRRegressorParam` |
| Direct q / canonical kappa CCD | `DirectQWeightedBCRRegressor`, `DirectQWeightedBCRParam` |
| Lasso / Elastic Net | `LASSORegressor`, `ELASTICNETRegressor`, their existing parameter types |
| Ridge | `LDLTL2Regressor`, `QRL2Regressor`, `PCGL2Regressor` |
| Legacy experimental path | `LinearSolver`, `LinearSolverParam` |
| BCR continuation | `BCRNEW`, alias `BCRKSI`, with `PathOptions` |
| Legacy weighted continuation | `WBCRKSI(weights, param)` |
| Direct-q continuation | `WBCRKSIQ(q, param)` |
| Canonical OTR continuation | `OTRKSI(kappa, param)` |
| Optimized OTR saddle continuation | `OTRContinuation(param)`, `OTRContinuationOptions` |
| OTR vertex-hull optimization | `OTROptimizer`, alias `OTRVertexSolver`, with `OTROptions` |
| Composed BCR/WBCR/OTR branch and bound | `BranchAndBound`, `BBOptions` |
| Exact original cardinality full path | `CardinalityPath`, `CardinalityPathOptions` |
| Legacy branch-and-bound adapter | `SimpleBranchAndBound`, now also `fitDetailed` |
| Fixed / optimized SPCA | `SPCA`, `SPCAOptions`, as described in the SPCA guide |

The optional [SPCA benchmark](../tools/spca_benchmark.md) compares the BCR/WBCR CCD
Python interface with scikit-learn SparsePCA, with explicit reconstruction,
sparsity, timing and stopping-status conventions.
The separate [regression benchmarks](../tools/regression_benchmark.md) compare
BCR/WBCR/OTR against scikit-learn Lasso/Elastic Net with optional sample-count
parameter links. They do not construct Lasso/Elastic Net SPCA algorithms.

The new wrappers own configuration. Native calls snapshot data, targets and
configuration before releasing the GIL. Modifying the original options object
after construction does not reconfigure an existing solver; set its `param` or
`options` explicitly between calls. Result arrays and nested solution vectors
are returned as independent copies, so editing them cannot invalidate stored
diagnostics. Optional values map to `None`. Legacy method behavior is preserved.

## Optimized OTR continuation

```python
options = lm.OTRContinuationOptionsd()
options.beta = 0.7
options.epsilon = 0.01
solver = lm.OTRContinuationd(options)
path = solver.fit(A, b, delta=0.6)
if path.status == lm.OTRContinuationStatus.Converged:
    point = path.points[-1]
    x = point.inner.point.x
    q = point.inner.coefficients.q  # negative values are permitted
    next_path = solver.fit(A, b, delta=0.7, start=point)
```

The same API is available with `f` suffixes. Set
`options.strategy = lm.Strategy.SequentialFromZeroSolution` to decrease delta
from a safe zero endpoint; the default increases from ridge. A saved start is
revalidated and corrected against the current problem. Options are copied at
construction. Calls own input snapshots and release the GIL; returned arrays
are independent copies. The domain is the full shrunken spectrahedron, not
the older vertex hull. Samples are numerical saddle approximations with gap
diagnostics; they do not imply exact interpolation. See the
[OTR guide](../l0l2/leastsquares/otr.md#optimized-saddle-continuation) for
work/failure statuses, barrier approximation and dense-memory limitations.

## Exact original cardinality paths

```python
options = l0l2.linearmodel.CardinalityPathOptionsd()
options.beta = 1.0
engine = l0l2.linearmodel.CardinalityPathd(A, b, options, workers=2)
path = engine.advance(valueBudget=10000)
solution = path.solutionAt("3/2")  # exact rho; None across unresolved gaps
```

These bindings require Boost headers at build time. Exact costs, coefficients,
and breakpoints use `CardinalityRational`; `str(value)` preserves the rational,
and `float(value)` explicitly rounds. Queries accept rational strings, integers,
`fractions.Fraction`, or finite binary floats. `solution.x` is an approximate
NumPy vector (or `None` if nonzero coefficients cannot be represented).
Use `rho = beta*delta**2` to translate a threshold query.

`path.mergedSegments()` returns owned `CardinalityMergedSegment` objects with
`domain`, `support` and `proofs`. Consecutive connected intervals sharing the
same exact support are merged, preserving open endpoints and unresolved gaps.
`support` indexes `path.supports`; `proofs` retains every source ID in
`path.proofs` with its original scope. Raw `path.segments`, proof records and
cardinality classifications are unchanged. This also works on replay results.

The primary `cardinalities` vector has n+1 actual-size records. `pathComplete`
can be true while `cardinalityClassificationComplete` is false: undiscovered
singleton ties remain `Unknown`. The default does no extra tie searches.
Construct with `completeUnknown=True` and pass a separate `completionBudget`
to investigate them. `pending` exposes uncovered original intervals and valid
fixed-query bounds. Repeated `advance` calls resume the same work. `cancel()`
can be called from another thread; call `resume()` before advancing again.
State mutation is rejected while an advance call is active.

`addCandidate(x)` refits a proposed support in the unchanged original model.
`seedContinuation(existing_solver)` streams accepted segments from an existing
`BCRNEW`, `WBCRKSI`, `WBCRKSIQ` or `OTRKSI` configuration and returns its own
continuation result, including partial status. Its worker count must fit the
engine's global budget. Only exact original-target refits enter the candidate
registry; numerical relaxation values never become original lower certificates.
The Python point-search facade uses BCR node proposals; native C++ also composes
WBCR/OTR node policies. All four continuation families can seed the Python path.

`logPath="events.txt"` enables synchronous exact-text recording, selected once
at construction. `replayCardinalityf/d(filename)` reconstructs the recorded
prefix and exposes `traceComplete`. `strictRecording` suspends on a sink failure;
otherwise solving continues with an incomplete trace. With recording disabled,
`saveCheckpoint(filename)` / `restoreCheckpoint(filename)` preserve exact pending
frontiers; restore verifies the full target and completion capability, while
allowing a different worker count. See the [native guide](../l0l2/leastsquares/cardinality/README.md)
for certificate scope, dependency setup and scaling limitations.

## Point solves and curvature

All CCD families now support `solve(A, b, warm=None, initial=None, states=None)`
alongside their existing `fit`. BCR/Lasso/Elastic Net return
`CoordinateDescentResultf/d`; weighted BCR returns `WeightedBCRSolveResultf/d`.
Their Python status is `CoordinateDescentStatus` (`Converged`, `SweepLimit`,
`Stagnated`, `NumericalFailure`). Weighted results retain curvature evaluations;
the other three supply primal/absolute-gap/first-order evaluation fields.
Direct-q retains its existing result type and `CurvatureSolveStatus`.

Existing parameter constructors append the optional `recordHistory=False` and
`allowChangedModelWarmStart=False` keywords. Parameters remain immutable.
BCR/Lasso/Elastic Net `tolerance` now checks normalized global first-order
optimality, and their sweep limit is exact. `fit` throws on numerical failure;
`solve` returns its explicit status. Work exhaustion never implies convergence.
BCR, weighted and direct-q/canonical CCD accept a nonempty `states` sequence
of `CoordinateState` values. Lasso/Elastic Net report unsupported paid-support
partitions. `CoordinatePartition` exposes original-index maps; optional
`solvePartitionedCurvaturef/d` and `solvePartitionedOTRf/d` compose selected
reduction and child-model OTR. See the [partition guide](../l0l2/leastsquares/partitions.md)
for numerical versus certified bounds and backend capability limits.
See the [detailed CCD guide](../l0l2/leastsquares/cycliccoordinatedescent/README.md)
for normalization, initialization, cache identities and numerical limitations.

```python
import numpy as np
from l0l2 import linearmodel as lm

param = lm.DirectQWeightedBCRParamd(beta=0.7, delta=0.6,
                                    q=np.zeros(A.shape[1]))
param.recordHistory = True
solver = lm.DirectQWeightedBCRRegressord(param)
result = solver.solve(A, b)
x = result.solution.x
print(result.status, result.evaluation.normalizedKkt,
      result.evaluation.fenchelGap)
```

`fit` returns only the existing Solution type. `solve` also returns actual
coefficients, primal/original objectives, absolute Fenchel gap, numerical dual
estimate, KKT diagnostics, work/history and warm-start metadata. `q` requires
q>=0 and `A.T@A-diag(q)` PSD. Alternatively set `kappa=` with kappa>=0 and
`A.T@A+beta*I-diag(kappa)` PSD; derived q may be negative. Do not set both.
There is no implicit normalization to legacy simplex weights. Empty q/kappa
must be configured before a point solve; BCR is q=zeros.

`warm=result` uses native model/data identity checks. Changed targets invalidate
the old cache/certificate even when changed-model primal reuse is enabled.
`initial=x` is an explicit primal-only seed with entirely fresh target-dependent
state. `CurvatureTiePolicy` selects Closest, Zero, Threshold or Midpoint for flat
scalar updates; an already optimal warm point need not be recanonicalized.
Separate `DenseCurvatureValidator` and `DenseKappaValidator` instances control
the corresponding numerical domain tolerances.

`makeCurvatureCoefficients`, `makeKappaCoefficients`, `evaluateCurvature`,
`curvatureSupergradient`, `refitCurvatureSupport`, `summarizeCurvatureBounds`
and `bcrCertificate` have precision suffixes. BCR certificates expose the actual
paid-support primal, absolute gap and numerical dual directly, avoiding
model-dependent relative-gap reconstruction. Coordinate restrictions use
`CoordinateState.Unknown`, `.Zero` and `.Nonzero`.

`FixedCurvatureSelector`, `LegacyCurvatureSelector`, `OrthogonalCurvatureSelector`
and `projectedCurvatureSelect` expose the native selection methods and their
honest statuses. They use `CurvatureSelectionOptions`. The default projected
backend is unavailable; selecting Orthogonal only enables the exact
stored-diagonal box case. No general SDP projection is implied. Lower-sample
curves accept explicitly externally certified sources supplied by the caller;
the caller is responsible for their proof and common original problem. Built-in
floating-point interpolation remains labeled numerical.

## Continuation and path queries

```python
options = lm.PathOptionsd(beta=0.7)
options.relocation = lm.PathRelocation.Exhaustive
options.workers = 2
options.selection = lm.PathSelection.Deterministic
solver = lm.BCRNEWd(options)
path = solver.fit(A, b)             # negative options.delta requests full path
cached = path.solutionAt(0.6)       # reads computed coverage only
target = solver.solveAt(A, b, 0.6)  # computes only as far as the requested delta
```

All fixed-model families use the same native continuation engine and actual
coefficient adapters. `BCRKSI` is an alias of BCRNEW. `PathOptions` aliases are
also provided as `BCRNEWParam`, `BCRKSIParam`, `WBCRKSIParam`, `WBCRKSIQParam`
and `OTRKSIParam`, with precision suffixes.

Controls include FirstPositive/RegimeOptimal stopping, fast/deterministic
parallel selection, rank/feasibility/stationarity/event tolerances, local versus
canonical progress, relocation, work caps, blocker acceleration and guarded
dictionary reuse. Cooperative cancellation uses `CancellationSource.token()`
assigned to `options.cancellation`; `requestStop()` can be called while the
native solve runs without the GIL.

`PathOptionsf/d.avoidGram = True` enables raw-design products, active Gram-column
caching and a blocked Frobenius norm, with smaller-space ridge endpoints.
It defaults to `False` to preserve legacy boundary arithmetic. Model-specific
curvature preparation, dense regime dictionaries and exhaustive relocation
retain their documented dense requirements. Equivalent paths can have different
segment subdivisions between the two arithmetic modes.

`PathResult` retains segments, the canonical xi curve, plateau endpoints,
coverage flags, actual coefficients/weights and work counters. `solutionAt`
returns `None` for an uncomputed interval or ambiguous relocation; it does not
launch a solve. `evaluateXi` and `evaluateDelta` expose the xi convention and
`PathRepresentative` choices, including an interval-only result. Ridge/zero
plateaus keep the native analytic endpoint behavior. Target status Complete
does not imply `fullPath`. ExhaustedSearch, WorkLimit, Cancelled and unsupported
zero-curvature paths retain their native explicit meanings.

## OTR optimization and scoped gaps

`OTROptions` is an alias of the existing `SPCASaddleOptions` C++ configuration
type, extended with all native standalone OTR controls. SPCA still rejects
unsupported extra ridge and target-dependent contraction changes.

```python
options = lm.OTROptionsd()
options.zeta = 0.01
options.maximumIterations = 100
result = lm.OTROptimizerd(options, inner=lm.InnerSolver.CCD).solve(
    A, b, beta=0.7, delta=0.6)
gap = lm.otrScopedGapd(result.lower, result.upperContracted)
```

CCD and continuation are available through `InnerSolver`. Standalone OTR input
is not implicitly centered; center A/b explicitly if eliminating an intercept.
Point/path/branch solvers have their native intercept controls. The optimizer
uses the existing contracted H-based vertex hull; importing WBCR q vertices
does not change it into a WBCR-only full-domain optimizer.

`DenseOTRPolytopeBuilder` exposes actual vertices, implicit maps/adjoints,
conditioning, spectral diagnostics and numerical feasibility evidence.

`d = lm.computeProjectedCurvatured(A, withIntercept=False)` computes the
leave-one-column-out squared residual norms without assembling a Gram matrix.
`eta = lm.computeRidgeCurvatured(A, beta, withIntercept=False)` computes
`1/diag((A.T @ A + beta*I)^-1)` using a single LDLT and vector solves. Both also
have `f` variants, return owned arrays, validate finite nonempty inputs, and
optionally center features. Beta must be finite and positive. These numerical
coordinate intercepts generally require admissible weights or radial scaling
before they define a simultaneously feasible curvature. The native C++ eta
helper additionally accepts a precomputed LDLT to reuse an existing factor.

`lm.computeProjectedCMaxd(A, d, withIntercept=False)` estimates the largest
multiplier with `A.T@A-c*diag(d)` positive semidefinite. It supports singular
designs using the SVD range without forming a Gram matrix; incompatible
directions return zero, while uncertain rank decisions raise `RuntimeError`.
`lm.computeRidgeCMaxd(A, eta, beta, withIntercept=False)` estimates the largest
multiplier with `A.T@A+beta*I-c*diag(eta)` positive semidefinite. Both also have
`f` variants. Use the same centering flag as for d/eta. Zero directions return
positive infinity and have zero endpoints: avoid multiplying infinity by zero.
These numerical frontier estimates do not apply shrink or certify feasibility.
The native ridge helper additionally accepts an existing LDLT factorization.

For an explicit interior fixed-curvature model, use
`interior = lm.shrinkTotalCurvatured(kappa, fraction=0.01)` (or the `f` variant)
and pass `kappa=interior` to canonical CCD/OTR path parameters. This scales the
entire total curvature, including any beta offset; beta, delta and rho stay
fixed. Derived q may be negative. The helper accepts fractions in [0,1], with
zero preserving the input and one returning the ridge relaxation's zero
curvature. It validates scalar inputs, while solvers revalidate matrix
admissibility. See the [OTR guide](../l0l2/leastsquares/otr.md) for the spectral
margin and the distinction from outer `zeta` contraction.
For Algorithm 2's rescaled Gram alternative, set
`options.spectralMethod = lm.OTRSpectralMethod.GramIteration` and
`options.gramIterations = 8` before constructing the optimizer. These options
also apply to SPCA and branch-and-bound OTR envelopes. Standalone builders
accept the same `spectralMethod` and `gramIterations` keyword arguments.
`lm.gramSpectralNormUpperBoundf(data, iterations=8)` and its `d` counterpart
return a numerical spectral-norm upper estimate; for PSD input this bounds
the maximum eigenvalue. The exact-arithmetic upper-bound property does not
make ordinary floating-point products a rigorous certificate. See the
[OTR spectral guide](../l0l2/leastsquares/otr.md) for scaling and failure rules.
`OTRResult` exposes achieved inner points, domain/target identities, all scoped
upper/lower estimates, support-refit original upper estimates, contraction loss,
status and timing/work counters. `otrScopedGap` rejects different domains,
targets or scopes. A restricted saddle upper is never an original sparse upper.
`otrTangentUpper`, `otrCurvatureFromThresholds` and
`otrThresholdsFromCurvature` expose the native helper operations. Full-domain
SDP optimization and exact-zero path regimes remain unavailable.

## Branch and bound

```python
options = lm.BBOptionsd(beta=0.7, delta=0.6, withIntercept=True)
options.recordHistory = True
options.workers = 2
result = lm.BranchAndBoundd(options, bound=lm.BBBoundFamily.BCR).solve(A, b)
print(result.status, result.lower, result.upper, len(result.frontier))
```

`BBBoundFamily` selects reduced BCR, StateBCR, fixed WBCR or optimized OTR node
bounds. WBCR takes an original-coordinate q vector; each reduced node revalidates
it. Reduced/OTR methods can use CCD or continuation. StateBCR is the compatibility
CCD bound and rejects a continuation request. `envelopeOptions` configures OTR
node searches. Positive extra ridge is rejected for uncorrected original-target
lower bounds. Native failures may use fallback branching; inspect `failures`
and the termination reason, not just the candidate upper value.

`BBResult` exposes the actual incumbent, global bounds, reliability, target,
counts/history and every unresolved node, including its paid-support states.
Zero budgets retain the initialized frontier. Strict mode uses only independent
certified lower evidence and safe structural bounds; built-in floating-point
leaf/incumbent arithmetic can leave `StrictUnresolvedLeaves`. Numerical mode
is labeled numerical. Neither a budget stop nor convex inner convergence is
promoted to a global certificate. `SimpleBranchAndBound.fitDetailed` returns the
same detailed result type while its existing fit/objective API remains intact.

Use precision-appropriate tolerances for float32: for example point absolute/
relative tolerances around 3e-5, path tolerance around 3e-5, and numerical BB
global tolerances around 5e-4. Numerical allowances are configurable and are not
rigorous rounding proofs. Selected-system reduction now scales its residual
check with scalar precision and dimension instead of rejecting valid float32
solves with a hard-coded double tolerance.

Only implemented concrete numerical strategies are exposed. Internal template
workspaces, custom C++ policy injection and external SDP/certificate backends
are not presented as Python capabilities that the library does not supply.
## Optional branch-and-bound BCR candidates

`BranchAndBoundf/d` default to `useBCRCandidates = False`. Enable the separate
candidate-only solve with an explicit positive sweep budget:

```python
solver = lm.BranchAndBoundd(options, bound=lm.BBBoundFamily.OTR)
heuristic = lm.BCRCandidateHeuristicd()
heuristic.maximumSweeps = 20
heuristic.maximumRefits = 2
heuristic.recordStatistics = True
solver.candidateHeuristic = heuristic
solver.useBCRCandidates = True
result = solver.solve(A, b)
```

`nodePeriod = 0` runs only at the root; positive values select node IDs modulo
that period. `checkpointSweeps = 0` publishes initial/final points; a positive
value publishes intermediate chunks. `maximumSeconds = 0` disables cooperative
wall limits. `start` accepts `BCRCandidateStart.Primary`, `Inherited`, `Incumbent`
or `Zero`. Workspaces are separate from primary curvature/dual state.
Pruned nodes, leaves and baseline-BCR primary configurations perform no
auxiliary solve. A zero sweep budget skips all auxiliary work.

With statistics requested, `result.auxiliaryHistory` contains node IDs,
`HeuristicStatus`, sweeps, refits, candidates, incumbent improvements and seconds.
Completed/budgeted/cancelled/failed auxiliary outcomes are not certificates.
Each accepted vector is evaluated against the original objective and updates
the incumbent witness and value together. The primary lower-bound channel is
unchanged. See the [native guide](../l0l2/leastsquares/branchandbound/branchandbound.md#optional-bcr-candidates)
for paid-state semantics, numerical limitations and synchronous execution.

When a direction-first partition segment fails independent full-model
validation, the controller retries that same frozen-anchor assignment with
the legacy endpoint-refined regime solve. It accounts for the remaining pivot
budget and accepts the reference segment only if the original KKT and Fenchel
checks pass. No tolerance is relaxed and no relocation is inferred. This
fallback can matter for long float rays with small ridge coefficients.


For BCRNEW and partition continuation, `virtualAlternatives = True` selects
common-coordinate QR exchanges when `directionFirst = True` and `stopping` is
`FirstPositive`. Set these on the native parameter object or on `options.path`.
The flag defaults to `False` in both precisions; `maximumDirectionUpdates=32`
bounds update chains (`0` forces fresh QR). Result counters include
`directionReuses`, `virtualRefreshes`, and `directionRetries`. Inactive rows do
not constrain accepted rays. Singular cases rebuild a direction-feasibility LP;
uncertain exhaustion remains partial coverage. See the continuation guides.

Partition continuation's `result.regimes` remains an owned list of lists of
Python integers, although C++ working labels now use one-byte `RegimeCode`.
