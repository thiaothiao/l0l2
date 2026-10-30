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

Typed policies provide the builder, projected update, accuracy schedule and
tangent bounds. `OTROptimizer` also accepts a complete alternative outer
algorithm. Each inner adapter owns its workspace. CCD refreshes caches when
curvature changes; continuation does not reuse bases across different models.
Results separate wall times for H setup, vertices, inner solves, outer updates
and certificates, alongside solve/work counters and conditioning diagnostics.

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
