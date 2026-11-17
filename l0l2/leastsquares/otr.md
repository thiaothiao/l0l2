# OTR curvature optimization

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
`UnsupportedBoundaryPath`; exact-zero continuation regimes and a full-domain
SDP optimizer are not implemented. Ill-conditioned domain construction can
return `NumericalFailure` rather than claim feasibility.

`tests/otr.cpp` checks canonical boundary kernels, H-based vertices, implicit
maps, bound scopes, contraction loss, independent scalar optima and CCD/path
substitution. Existing WBCR and curvature bridge tests remain applicable.
