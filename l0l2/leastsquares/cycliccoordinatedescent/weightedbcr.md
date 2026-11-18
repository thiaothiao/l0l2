# Fixed-weight joint BCR coordinate descent

`weightedbcr.hpp` implements the objective in Section 3 of
`technicalreports/weighted_biconjugate_relaxation_results.pdf`.
It follows the existing implementation/parameter/regressor pattern and
uses the shared cyclic coordinate descent loop.

```cpp
#include <l0l2/leastsquares/cycliccoordinatedescent/weightedbcr.hpp>

using namespace l0l2::linearmodel::leastsquares;
l0l2::Vector<double> w = l0l2::Vector<double>::Constant(A.cols(), 1.0 / A.cols());
WeightedBCRRegressor<double>::Param parameters(w, delta, beta);
WeightedBCRRegressor<double> solver(parameters);
auto solution = solver.fit(A, b);
```

Weights are fixed, finite, nonnegative, sum to one to floating-point
tolerance, and have one entry per feature. Require `beta > 0`, `delta >= 0`,
and nonempty finite data. Remaining constructor arguments follow `bcr.hpp`:
`hasIntercept`, `strategy`, `tolerance`, `maximumNumberOfIterations`,
`innerEpsilon`, `innerMaximumNumberOfIterations`. Zero, ridge and parallel
initialization strategies are supported. Weights are not optimized.

For each feature, a rank-revealing QR projection computes
`d_j = ||(I - projection_onto_range(A_without_j)) A_j||²`.
This works for tall, wide, dependent and zero columns without inverting
the Gram matrix. Residuals below a dimension-scaled rank tolerance are
treated as zero. With an intercept, the projection uses centered features,
equivalently including the unpenalized constant column among the other
directions. The intercept is updated without a penalty.

Set `q_j = w_j d_j`, `kappa_j = beta + q_j`,
`lambda_j = delta sqrt(beta kappa_j)`,
`tau_j = delta sqrt(beta/kappa_j)`. A coordinate update minimizes

```text
z_j t² - 2 u_j t + p_j(t),
z_j = ||A_j||²,
u_j = A_jᵀ (b - A x - intercept) + z_j x_j,
p_j(t) = 2 lambda_j |t| - q_j t²      if |t| <= tau_j,
         beta (t² + delta²)           otherwise.
```

The update returns zero when `|u_j| <= lambda_j`, ridge
`u_j/(z_j+beta)` when `|u_j| >= (z_j+beta) tau_j`, and
`(u_j-sign(u_j)lambda_j)/(z_j-q_j)` between these thresholds.
Since `q_j <= d_j <= z_j`, the coordinate objective is convex. When
`z_j=q_j`, the middle interval collapses and the equality case selects
zero from a flat minimizer interval. Zero columns stay at zero. At delta
zero the problem is ridge; when every `d_j=0`, it reduces to baseline BCR.

The returned `Solution` contains coefficients, intercept, delta,
`grad = Aᵀ(Ax + intercept - b)`, and an optimality certificate in
`dualityGap`. To derive the certificate, write

```text
C = A_cᵀ A_c - diag(q),
c = A_cᵀ b_c,
h_j(t) = p_j(t) + q_j t²,
v = c - C x,
h_j*(2 v_j) = max(v_j²/kappa_j - beta delta², 0).
```

Here centering is used only when fitting an intercept. `C` is positive
semidefinite because each `A_cᵀ A_c - d_j e_j e_jᵀ` is positive
semidefinite and their weighted sum equals `C` for simplex weights.
The function `h_j` is convex, although `p_j` can have a negative quadratic
term. A feasible Fenchel dual point is obtained from the quadratic
gradient at `x`; the resulting primal-dual gap is

```text
sum_j [h_j(x_j) + h_j*(2v_j) - 2 v_j x_j].
```

For an intercept, add the squared residual mean times the sample count,
which accounts for a not-yet-optimal intercept. The implementation clips
roundoff below zero in individual Fenchel gaps and reports the gap divided
by `max(1, abs(primalObjective))`, avoiding division by zero at an exact
zero objective. No matrix inversion is required for the certificate.

As with the other coordinate descent regressors, stopping uses maximum
coordinate change or the iteration limit. Inspect `dualityGap` if an
optimality certificate is required; reaching the iteration limit does not
by itself establish convergence. Dependent designs can have nonunique
solutions, so initialization strategies may return different coefficients
with the same objective. The projection preprocessing is done once per
worker, with one QR factorization per feature. Each sweep uses residual
updates and costs O(samples * features).

CTest target `weightedbcr_tests` checks scalar minimization, KKT
conditions, the certificate, all initialization strategies, intercepts,
flat curvature, dependent/zero columns, ridge and zero plateaus, random
tall/wide designs, invalid inputs, float instantiation, and existing
two-argument coordinate implementations.

## Radial regression coverage

`computeProjectedCurvature(A, withIntercept=false)` exposes the same unweighted
d geometry as a standalone helper. Weighted preparation shares its QR kernel
and skips projection for zero weights. See the [OTR geometry guide](../otr.md)
for the related ridge-intercept eta helper and factorization reuse.

The [radial fixture suite](../../../tests/radial_q.md) compares the QR residual
geometry against independent SVD projections and analytic values. An all-zero
other-column span has rank zero: its projection is zero, so the current
nonzero column retains its full squared norm. This also covers zero columns
in either coordinate position. The test reference reports spectral uncertainty
near rank transitions; numerical rank decisions do not certify algebraic
positivity.
