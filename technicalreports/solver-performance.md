# Solver performance and ownership

This review covers coordinate descent, ridge initialization, shared result and
parameter utilities, and their call boundaries. Branch-and-bound and the linear
path solver are excluded.

## Changes

- Async coordinate descent borrows immutable inputs with `std::cref`; its future
  finishes before the enclosing call returns, including during exception unwinding.
- Constrained coordinates evaluate only the selected update. The BCR certificate
  counts forced-nonzero coordinates during the existing constraint scan.
- Weighted BCR borrows uncentered designs, reuses projection and QR workspaces,
  skips zero-weight projections, and reuses norms and common square roots.
  Rank-revealing QR is retained for wide and rank-deficient matrices.
- Ridge fits cache feature/target means and recover the intercept using a dot
  product instead of another multiplication by the complete design matrix.
- Result constructors move owned temporary vectors and copy lvalue vectors.
  Scalar parameter constructors and conversions support compile-time evaluation.

## Parallel execution

`Strategy::Parallel` runs two initializations with independent residuals and
prepared workspaces. A coordinate sweep is sequential: every coordinate updates
the residual used by the next coordinate. Parallelizing that loop would change
the algorithm and introduce races. The atomic early-exit flag carries no solver
data, so relaxed ordering is appropriate.

Inputs must remain unchanged until `fit` returns. Use separate solver instances
for concurrent fits. Eigen/OpenMP may also use threads; choose thread counts at
the application level to avoid oversubscription. Library code does not alter
global threading settings.

## Remaining opportunities

- TODO (necessary for wide designs; deferred behind Python SPCA benchmarking):
  avoid eager full `Q=A.transpose()*A` where the raw design is available.
  Cardinality needs an adaptive exact support/sample-space ridge refit,
  residual-based KKT checks and bounded factor caches together; lazy Gram
  entries alone leave the initial full ridge and cubic prefix-cache storage.
  Bypass dense branch-and-bound reduction for residual-based CCD proposals.
  Reuse existing matrix-free ridge products for numerical seeds. Treat
  BCRNEW's singular regime systems, OTR geometry and certified curvature
  validation separately, preserving their rank and certificate contracts.
  SPCA's raw/factor backend also stores a full Gram matrix; a design-operator
  backend must cover initialization, Procrustes products, loading validation,
  identities and span diagnostics together rather than only changing `multiply`.
  Measure tall/wide memory and accuracy before claiming the issue resolved.

- Parallel workers still compute column norms and weighted projection geometry
  independently. A shared immutable preparation object could remove that work,
  but needs a separate interface and numerical-equivalence review.
- Weighted BCR still computes one rank-revealing QR per positive weight; for
  repeated fits, a reusable design-geometry cache is the largest likely gain.
- Python bindings accept owning Eigen matrices, so NumPy conversion may copy.
  Zero-copy arguments require Eigen Ref support through the solver call chain.
  GIL release needs a policy for concurrent input mutation and solver reuse.
- Keep scalar range-loop variables by value. Floating-point values and enums
  do not benefit from reference iteration. Keep Eigen evaluations needed for
  alias safety and solver-expression lifetimes.

No runtime speedup is claimed without representative benchmarks. Regression
tests check analytic solutions across strategies, repeated use, borrowed async
buffers, constrained dispatch, centered ridge equivalence, and vector ownership.

## Build and documentation

Build `solverefficiency_tests` and `weightedbcr_tests`, then run CTest. If Doxygen
is installed when CMake configures the project, build target `l0l2_docs` to write
HTML documentation to the build directory under `docs/html/index.html`.

## Exceptions and numerical limits

Coordinate descent parameters are validated on construction while preserving
`constexpr` for valid values. Public fits reject empty, mismatched, NaN, and
infinite data with `std::invalid_argument` before entering Eigen operations.
Negative penalties, invalid strategies, zero iteration limits, and nonpositive
or nonfinite tolerances are invalid. BCR and ridge require positive beta;
Elastic Net permits beta=0, and Lasso/Elastic Net permit zero L1 penalty.

`std::overflow_error` reports unrepresentable column norms, thresholds, normal
equations, or preconditioners. `std::runtime_error` reports numerical failures,
nonfinite iterates, or nonfinite certificates. Full-data scans occur at fit
boundaries, not inside coordinate or CG iteration loops. Coordinate updates use
constant-cost scalar finite checks, and direct solvers inspect factorization
status and results. Exceptions raised by async workers propagate through the future.

Iteration exhaustion itself remains nonexceptional: coordinate descent and PCG
can return finite approximations. PCG approximations remain usable for ridge
initialization. Callers requiring certified accuracy must inspect a supported
certificate; ridge results do not currently include convergence metadata.

BCR and positive-beta Elastic Net use Fenchel certificates to handle zero targets,
ridge endpoints, and tied coordinates without zero denominators or breakpoint
indexing. Lasso guards zero residuals and zero correlation bounds. These solvers
retain their original relative-gap normalization for positive objectives and
return zero at a zero objective; weighted BCR retains its max(1, abs(primal))
normalization. `errorhandling_tests` exercises these cases and exception types
in both float and double precision.

## Common coordinate descent results

The shared CCD entry point validates data and completes result metadata once,
after choosing an initialization. Every CCD regressor returns
`grad = A.transpose() * (A*x + intercept - b)`, the gradient of half the squared
loss, without the regularization terms. The residual is recomputed from the
returned coefficients to avoid incremental-residual drift in the reported gradient.
`delta` holds the configured BCR/weighted BCR threshold; it is zero for Lasso and
Elastic Net, whose parameters have no delta field. Weighted BCR's public wrapper
only adds the check that the weight count matches the number of features.

Metadata tests cover all four CCD regressors, all three strategies, intercepts
on and off, repeated fits with changed targets, and float/double precision.
