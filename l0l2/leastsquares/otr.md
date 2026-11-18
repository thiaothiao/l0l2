# OTR curvature optimization

## Optimized saddle continuation

Include `l0l2/leastsquares/otrcontinuation.hpp` or `l0l2/core.hpp`.
`OTRContinuation<Scalar>` continues both x and total curvature across delta over
the full shrunken domain `kappa >= 0`,
`(1-epsilon)*H-diag(kappa) >= 0`, with `H=A.transpose()*A+beta*I`.
Its default shrink is `epsilon=0.01`; beta and rho=beta*delta^2 retain their
original meaning. Negative components of q=kappa-beta are allowed and never
clamped. This differs from `OTRKSI`, which continues a fixed curvature, and from
the existing vertex-hull optimizer below.

```cpp
OTRContinuationOptions<double> options;
options.beta = 0.7;
options.epsilon = 0.01;
options.strategy = Strategy::SequentialFromL2Solution;
OTRContinuation<double> solver(options);
auto path = solver.fit(A, b, 0.6);
if (path.status == OTRContinuationStatus::Converged) {
    const auto& point = path.points.back(); // delta is exactly 0.6
    const auto& x = point.inner.point.x;
    const auto& q = point.inner.coefficients.q; // may be negative
    auto next = solver.fit(A, b, 0.7, &point);
}
```

Use `SequentialFromZeroSolution` to start at a safe zero threshold and decrease
delta. A supplied sample overrides the starting strategy: its delta and kappa
are checked against the current data and domain, and the starting saddle is
recomputed. Boundary starts are explicitly moved into the barrier interior for
correction. Inputs are already centered if an intercept is desired.

This serial implementation uses adaptive delta steps and a decreasing log-barrier
Newton corrector. It reuses the outer Gram matrix and the canonical inner
oracle's workspace/primal warm starts. The default inner solver is CCD; it
rebuilds curvature-dependent numerical caches. The algorithm is dense and is
not a matrix-free solution to the wide-design Gram-matrix TODO.

Accepted samples meet an absolute-plus-relative numerical saddle gap. The gap
includes the inner Fenchel gap, barrier complementarity and a box-weighted
stationarity residual over the entire shrunken domain. All estimates are
floating-point evidence: `mathematicallyCertified` is false. The barrier
approximates zero-curvature and PSD boundary optima from the interior.

`WorkLimit`, `InnerWorkLimit`, `LineSearchFailed`, `StepLimit` and
`NumericalFailure` distinguish unsuccessful computations. A failed correction
is retained as `lastAttempt`; it never replaces an accepted sample. The path
contains numerical samples, not exact affine segments, and implies no exact
interpolation between them. Computation stops at the requested delta.

## Vertex-hull point optimization

Include `l0l2/leastsquares/otrsaddle.hpp` (also exposed by `l0l2/core.hpp`).
Canonical curvature is `kappa >= 0`, with `H - diag(kappa)` positive semidefinite
and `H = A.transpose()*A + beta*I`. The derived `q = kappa - beta` can be negative;
the existing direct-q and legacy WBCR adapters retain their nonnegative-q rules.

```cpp
using namespace l0l2::linearmodel::leastsquares;
OTROptions<double> options;
options.zeta = 0.01;
auto result = OTROptimizer<double>{}.solve(A, b, beta, delta, options);
```

The default outer algorithm optimizes a contracted H-based vertex polytope.
Its implicit atoms include zero, coordinate intercepts, a safe radial point,
BCR and optional shifted WBCR vertices. Contraction moves each vertex toward
`beta*ones`; it does not add ridge regularization. The reported contraction
loss bound is `zeta*b.squaredNorm()` for this polytope.

CCD is the default inner solver. To use positive-curvature continuation:

```cpp
OTRVertexSolver<double, OTRPathMinimizer<double>> solver;
auto result = solver.solve(A, b, beta, delta, options);
```

### Shared coordinate geometry

Include `l0l2/leastsquares/curvaturegeometry.hpp` (also available from
`curvature.hpp` and `core.hpp`) to compute the two coordinate-intercept vectors:

```cpp
auto d = computeProjectedCurvature(A, withIntercept);
auto eta = computeRidgeCurvature(A, beta, withIntercept);
// If H has already been assembled, reuse its factorization:
Eigen::LDLT<l0l2::Matrix<double>> factor(H);
auto sameEta = computeRidgeCurvature(factor);
```

Here `d_i = ||(I-P_{A_{-i}})a_i||^2` and
`eta_i = 1/((A.transpose()*A+beta*I)^{-1})_ii`.
Both return owned vectors and leave inputs unchanged. `withIntercept` defaults
to false and centers features before either calculation. The ridge overload
requires finite beta > 0; the factorization overload requires an already
computed finite positive-definite LDLT.

The d helper uses rank-revealing QR without a Gram matrix, reusing storage
across columns. It shares WBCR's rank threshold and residual snapping policy,
including dependent, zero and wide designs. Weighted preparation also retains
its zero-weight projection skips. The eta helper assembles a dense Gram matrix
once and uses one LDLT with vector solves, without constructing a dense inverse.
The examples reuse the same LDLT for their subsequent radial spectral solve.

These are numerical coordinate intercepts, not certified rank decisions or
simultaneously feasible curvature vectors. In general neither `d` nor `eta`
can be supplied directly as a full diagonal curvature: select an admissible
weight or radial multiplier and validate the resulting model. The OTR polytope
builder retains its separate conservative intercept/error-bound construction.
Invalid inputs throw; nonfinite intermediate results and failed numerical
solves are reported instead of returning plausible curvatures.

The corresponding radial maxima are in `curvatureradial.hpp` (also included
by `core.hpp`):

```cpp
auto cdMax = computeProjectedCMax(A, d, withIntercept);
auto cetaMax = computeRidgeCMax(A, eta, beta, withIntercept);
auto sameMax = computeRidgeCMax(factor, eta); // Reuse the LDLT of H.
```

`computeProjectedCMax` estimates the largest c with `A^T*A-c*diag(d) >= 0`.
It works in the SVD range of A without forming a Gram matrix, and computes
the reciprocal squared spectral norm of `Sigma_r^-1*V_r^T*diag(sqrt(d))`.
It checks that every active coordinate lies in that range: a pseudoinverse
formula alone is insufficient for a singular design. Incompatible directions
return zero. Near-cutoff singular values or an ill-conditioned retained range
raise `runtime_error` rather than supplying a positive bound.

`computeRidgeCMax` estimates the largest c with `H-c*diag(eta) >= 0`, using
the scaled-inverse symmetric eigenvalue formula and factorization solves.
The raw-data overload assembles one dense Gram matrix; the factor overload
reuses H's existing LDLT for both eta and the radial solve. In either helper,
the direction can be any finite nonnegative vector of the correct dimension.
`withIntercept` defaults to false and must match the geometry calculation.

Both helpers return positive infinity for an all-zero direction: its endpoint
is zero, so callers must avoid `infinity*zero`. Invalid inputs throw, and
nonrepresentable finite maxima or unresolved numerical solves are explicit
errors. These are numerical frontier estimates; they do not apply shrink or
provide rigorous certificates. Revalidate/shrink a chosen endpoint as needed.
The OTR builder retains its separate conservative radial construction.
Both examples now use these helpers without importing test-oracle code.

For a fixed radial or other feasible endpoint, total-curvature shrink is an
explicit alternative for CCD conditioning:

```cpp
const auto interior = shrinkTotalCurvature(kappaEndpoint, 0.01);
DirectQWeightedBCRRegressor<double>::Param pointOptions;
pointOptions.kappa = interior;
pointOptions.beta = beta;
pointOptions.delta = delta;
auto point = DirectQWeightedBCRRegressor<double>(pointOptions).solve(A, b);
auto model = OTRKappaModel<double>{interior}; // Same model for OTRKSI.
```

`shrinkTotalCurvature(kappa, fraction=0.01)` returns `(1-fraction)*kappa`.
For a feasible endpoint and `H=A.transpose()*A+beta*I`, exact arithmetic gives
`H-diag(result) >= fraction*H`. A positive fraction therefore provides a
positive-definite residual even when Q is singular. This scales the entire
WBCR endpoint `beta*ones+cMax*d`, including its beta offset, or the entire OTR
endpoint `cMax*eta`. Construction beta, delta and rho=beta*delta^2 stay fixed.
The derived q can be negative; pass the result as canonical `kappa`, rather
than through a nonnegative-q adapter. Total shrink can weaken the relaxation.

Fractions in [0,1] are accepted: zero preserves the endpoint and one returns
zero total curvature (the ridge relaxation). Positive fractions too small to
change `1-fraction` in the selected precision are rejected, as are nonfinite,
negative or empty curvature inputs. Matrix admissibility remains the caller's
responsibility and is revalidated by the solver. These checks do not turn
ordinary floating-point arithmetic into a rigorous spectral certificate.
Exact-zero curvature remains unsupported by positive-delta continuation.

Total shrink is separate from `options.zeta`, which contracts toward
`beta*ones` within the outer optimization model. Solvers apply total shrink
only when the caller supplies the resulting fixed curvature.

Typed policies provide the builder, projected update, accuracy schedule and
tangent bounds. `OTROptimizer` also accepts a complete alternative outer
algorithm. Each inner adapter owns its workspace. CCD refreshes caches when
curvature changes; continuation does not reuse bases across different models.
Results separate wall times for H setup, vertices, inner solves, outer updates
and certificates, alongside solve/work counters and conditioning diagnostics.

For an alternative radial spectral calculation, set
`options.spectralMethod = OTRSpectralMethod::GramIteration` and optionally
`options.gramIterations = 8`. The same controls are appended to `OTRBuildContext`
for standalone `DenseOTRPolytopeBuilder::build`. The default remains `Eigen`.
The diagonal shortcut still returns lambda=1 exactly. In Gram mode,
`lambdaEstimate` reports the Gram upper estimate rather than an eigensolver
estimate, and `lambdaUpper` additionally includes the existing solve-error
allowance. Actual radial vertices retain the existing PSD validation.

The reusable `gramSpectralNormUpperBound(matrix, iterations=8)` is available in
`l0l2/leastsquares/spectral.hpp`. It implements Algorithm 2, page 5, of
[Delattre et al., ICML 2023](https://proceedings.mlr.press/v202/delattre23a.html).
After N Gram products, the exact-arithmetic value is the Schatten
2^(N+1)-norm. It decreases to the spectral norm from above, including for
singular matrices. For PSD matrices this bounds the largest eigenvalue;
for a design A its square bounds lambda_max(A^T A). Zero iterations give the
Frobenius norm, and the supported budget is 0 through 64 products.

Each product is normalized, with the **pre-product** norm accumulated in
logarithms. Wide inputs are transposed so the dense Gram matrix uses the
smaller dimension. Zero matrices return zero; invalid inputs throw, and an
unrepresentable finite upper estimate raises `std::overflow_error` (OTR reports
`NumericalFailure`). The numerical margin and upward final step do not enclose
all Eigen/libm rounding errors: this remains numerical evidence, with
`mathematicallyCertified == false`. No strict excess is promised for zero or
rank-one inputs in exact arithmetic. This alternative avoids the scaled-inverse
eigendecomposition, but OTR still assembles H and computes its conditioning
spectrum; Gram iteration is a dense algorithm, not a matrix-free replacement.

`tests/spectral.cpp` and `tests/python_spectral.py` compare both precisions
against independent SVD/eigensolver results, analytic repeated eigenvalues,
rank-deficient rectangular inputs, scale extremes and radial feasibility.

Bounds carry domain, target, curvature and point provenance. Contracted,
uncontracted and full-OTR upper bounds are distinct; `otrScopedGap` rejects
mismatched scopes. Numerical gap stopping is labeled numerical, not certified.
The full-OTR box bound does not mean that the full domain was optimized.
Support-refit upper bounds for the original sparse objective are separate.
Set `retainWBCandidates` to evaluate the original BCR and imported WBCR points
outside the contraction.

CCD handles exact zero curvature explicitly. At `delta == 0` both inner
adapters use ridge. Continuation with zero curvature at positive delta returns
`UnsupportedBoundaryPath`; exact-zero fixed-curvature continuation regimes
remain unimplemented. Optimized saddle continuation instead approaches these
curvature boundaries from the barrier interior. Ill-conditioned domain
construction can return `NumericalFailure` rather than claim feasibility.

`tests/otr.cpp` checks canonical boundary kernels, H-based vertices, implicit
maps, bound scopes, contraction loss, independent scalar optima and CCD/path
substitution. Existing WBCR and curvature bridge tests remain applicable.
