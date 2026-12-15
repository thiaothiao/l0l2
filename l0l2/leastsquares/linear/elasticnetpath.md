# Fixed-ridge Elastic Net continuation

`ElasticNetPath<Scalar>` solves the entire piecewise-affine path for

```math
\min_x \|Ax-b\|^2 + \beta'\|x\|^2 + \gamma\|x\|_1,
\qquad \beta'>0\ \text{fixed},\quad \gamma\ge0.
```

Include `<l0l2/leastsquares/linear/elasticnetpath.hpp>` or `l0l2/core.hpp`.
There is no sample-count normalization or half factor in the loss. The KKT
box uses `gamma/2`. The positive ridge makes the primal solution unique;
there are no relocation segments. Zero ridge is rejected explicitly.

```cpp
using namespace l0l2::linearmodel::leastsquares;
ElasticNetPath<double>::Param p;
p.betaPrime = 0.7;
p.strategy = Strategy::SequentialFromZeroSolution;
p.tolerance = 1e-10;
auto solver = ElasticNetPath<double>(p);
auto path = solver.fit(A, b);                 // default gamma=-1: full path
auto stored = path.solutionAtGamma(0.5);      // no solve; optional owned point
auto target = solver.fitAt(A, b, 0.5);        // compute only to this target
auto groups = path.solutionsByCardinality(A, b); // support slices and loss bounds
```

`solutionsByCardinality(data, targets, zeroTolerance=0)` reuses the
[shared cardinality analysis](pathcardinality.md). It returns owned groups
keyed by the count of `abs(x_i)>zeroTolerance`, with `.segments`, `.minimum`
and `.maximum` raw squared-residual loss records. Original or held-out data
can be supplied. `.minimumRegularized` and `.maximumRegularized` give
separate extrema for loss plus `betaPrime*||x||^2`, and `.beta` retains
`betaPrime`. The intercept is unpenalized. Crossings are split analytically, including tolerance
boundaries; unattained endpoint limits remain distinct from solutions.
The shared `Solution::delta`, `deltaLower` and `deltaUpper` fields store
**gamma** for this solver. These analysis points carry coefficients, intercept
and threshold metadata; use `solutionAtGamma` for Elastic Net diagnostics.
The known ridge is an isolated point at gamma zero and the zero tail extends
from `gammaZero` to infinity. Partial-path gaps remain uncomputed. Python
`ElasticNetPathResultf/d` exposes the same method and shared owned group types.

`SequentialFromL2Solution` traverses from ridge at gamma zero. Zero traversal
starts at `gammaZero = 2*||A.T*b||_infinity` (using centered data for an
intercept fit). A cached zero solution covers every larger gamma. Ridge is
cached only at gamma zero; there is no positive ridge plateau. A zero centered
correlation gives a constant zero-coefficient path. Both traversal directions
produce `curve` in increasing gamma order and `segments` in traversal order.
An analytic high-tail target needs no ridge solve or finite path segments.
A gamma-zero target computes the ridge point directly, without traversing
the finite path. In either shortcut `fullPath` remains false unless the
whole path is constant. `Segment::blockersAtBegin` locates traversal blockers
after a segment has been reversed into canonical order.

`Result::solution`, `ridge` and `zero` are optional owned `Point` values.
Points carry `gamma`, `x`, `intercept`, `gradient` and `evaluation`.
The gradient is the regularized smooth **half-gradient**
`A.T*(A*x+intercept-b)+betaPrime*x`. Evaluation includes raw squared loss,
original objective, numerical Fenchel dual, signed gap, absolute half-gradient
KKT residual and a scale-normalized KKT residual. These floating-point
diagnostics are not rigorous certificates. Stored queries interpolate
coefficients, intercept and gradient and evaluate the segment's quadratic
loss; they return no value in an uncomputed interior gap. Negative/nonfinite
query targets throw, and public data/controls are validated at runtime.

Each fixed-anchor signed regime LP is solved by an active SPD solve and a
maximal feasible ratio test. `FirstPositive` and `RegimeOptimal` share this
maximal analytical solve; neither changes the fixed anchor. Blockers are
saved before simultaneous switching. Repeated/unsuccessful proposals or
disabled `blockingAcceleration` trigger enumeration of unvisited compatible
boundary assignments. The enumeration is exponential in the boundary size
and is subject to `maximumAssignments`, `maximumSegments` and cancellation.

`avoidGram=true` is the default: no full feature Gram is formed. Active
blocks are dense, ridge initialization uses the existing sample-space ridge
backend, and gradients/residuals use original-design products. A Gram cache
is an optional execution alternative. Enabling `withIntercept` centers through
products and recovers the unpenalized intercept; the existing ridge endpoint
backend may allocate its own centered preparation. Input matrices are borrowed
only for the native call, while all returned points own their arrays.

`reuseFactors=true` reuses active Cholesky factors for unchanged supports and
uses guarded bordering/deletion updates for local changes. Direction residuals
are checked against the original block; cold Cholesky and augmented pivoted QR
provide fallback. `maximumFactorUpdates` bounds the update chain. A
simultaneous batch that would exceed the remaining update allowance is factored
cold before applying any of its updates. A numerically
unresolved rank is an inconclusive solve rather than a silently changed ridge
coefficient. `factorizations`, `updates`, `factorReuses` and `rankFallbacks`
report numerical work; no timing assertion is used to establish correctness.

With `workers>1`, exhaustive candidates run in bounded batches through the
existing static executor. Each candidate has a distinct mutable factor
workspace. `Deterministic` chooses the earliest qualifying unvisited rank
and does not skip an earlier unresolved candidate. `Fast` chooses the first
validated completion in the batch. Both join the batch before returning and
can choose different regime representations of the same unique primal path.
An explicit serial executor policy is also supported by the C++ template.

`Complete` means the requested point or full finite path was reached;
`fullPath` separately records complete ridge-to-zero coverage. Other statuses
are `SegmentLimit`, `WorkLimit`, `Cancelled`, `NumericalFailure`,
`SearchInconclusive` and `ExhaustedSearch`. Exhaustion is reserved for a fully
tested, conclusive compatible assignment set. A theoretical positive-escape
property is not used as a numerical assertion. On failure the last accepted
point and all accepted coverage remain available, along with `message` where
an exception supplied numerical context. No gaps are filled by point solves.

Python uses the same defaults and statuses, with float32/float64 suffixes:

```python
from l0l2 import linearmodel as lm
p = lm.ElasticNetPathOptionsd(betaPrime=0.7)
p.strategy = lm.Strategy.SequentialFromL2Solution
p.workers = 3
p.selection = lm.PathSelection.Deterministic
solver = lm.ElasticNetPathd(p)
path = solver.fit(A, b)
point = path.solutionAtGamma(0.5)
partial = solver.fitAt(A, b, 0.5)
```

Both `f` and `d` variants expose `ElasticNetPathOptions`, `ElasticNetPathPoint`,
`ElasticNetPathEvaluation`, `ElasticNetPathSegment`, `ElasticNetPathResult` and
`ElasticNetPath`. `ElasticNetPathStatus` is shared; stopping/selection reuse
`PathStoppingMode` and `PathSelection`. Configuration is copied at construction,
and returned nested arrays are copies. No outer solver is changed by this API.
