# Changelog

Changes pending a release are recorded under Unreleased. The library's
existing version remains 0.1.0; no release date is inferred here.

## Unreleased

- Compact BCRNEW and partition-continuation anchor-local search keys by storing
  only ambiguous boundary choices. Binary boundaries use one bit; degenerate
  mixed choices use the required field width. Keys up to 64 bits need no heap
  allocation; wider boundaries use additional words. Native pending branches
  are also packed. Traversal, budgets, numerical assignments and public labels
  remain unchanged.

- Store BCRNEW, partition-continuation and canonical-relocation row forms in
  one-byte `RegimeCode` / `RegimeLabels` for working assignments. Codes,
  search order and Python integer-list results are unchanged. Custom C++ regime
  policies and explicit keys should use the new aliases instead of `vector<int>`.
  Working assignments remain byte-addressable; anchor-local search keys are
  packed separately as described above.

- Limit the Python production comparison to BCRPath and ElasticNetPath.
  Plot raw and ridge-regularized native loss bounds in separate figures with
  base-10 logarithmic vertical axes; save the latter with `_regularized` added
  to the output filename. Each figure has four scatter series: dashes/pluses for minimum/maximum,
  blue for BCR and orange for Elastic Net,
  without error bars.

- Add optional virtual boundary alternatives to BCRNEW and partition
  continuation under direction-first FirstPositive: inherited common-coordinate
  QR dictionaries, checked row exchanges, lazy/eager inactive equations,
  zero/one-boundary fast paths and tracked exhaustive fallback. Expose controls
  and work counters in both Python precisions; retain rank-aware LP fallback
  and independent segment validation. Restore missing native direction-first
  integration, including zero-curvature plateau handling.

### Added

- Native `PathCardinalityGroup` records expose `minimumRegularized`,
  `maximumRegularized` and the evaluation beta for loss plus beta*||x||^2,
  with independent extrema and open-end attainment. Available for inner
  relaxation and Elastic Net paths in C++ and both Python precisions; the
  production example now consumes these records directly.

- Default-off `directionFirst` control for BCRNEW and partition continuation,
  with float/double Python exposure. It solves normalized outgoing feasibility
  before a maximal regime ratio test, reusing active products and factors and
  retaining singular direction freedom, bounded search and legacy selection.
  Native direction-first traversal avoids full/signed Gram assembly and supports
  zero-curvature coordinates through a ridge high plateau. Partition paths retry
  a failed full-model segment check using the validated legacy regime solve,
  preserving the fixed anchor and tolerances on long float rays.

- Optional `extendFirstPositive` control for native and partition continuation,
  exposed in float/double Python path options. It extends validated physical
  rays using general model optimality, resolves scalar case intervals without
  forming a Gram matrix, and preserves the default behavior and LP statuses.

- BCRNEW's opt-in `avoidGram` backend computes its Gram Frobenius normalization
  in bounded blocks without
  retaining the Gram, uses raw-design gradients and applies signs during
  regime assembly. Ridge endpoints use the smaller sample/feature system.
  BCRNEW and partition continuation cache overlapping active Gram columns
  per worker. Dense regime solves, model-dependent curvature preparation and
  exhaustive canonical relocation retain their existing dense requirements.
  The default preserves legacy arithmetic; product curves are checked against
  the unchanged frozen snapshots despite possible different subdivisions.

- Coordinate-partition continuation snapshots cover all three-coordinate
  assignments, root-fixed and node-refined curvature, both precisions and
  traversal/execution modes, repeated node bounds and parallel support trees.
  Partition paths reuse exact point evidence within each fit and avoid an
  unused gradient computation, preserving validation and certificate scope.
  Portable curve and fresh-evidence checks supplement strict MSVC snapshots;
  the standalone benchmark normalizes source paths for Ninja generators.

- Frozen BCRNEW regression snapshots for both precisions, including path
  geometry, queries, stopping statuses, weighted models and partition paths;
  a standalone benchmark compares frozen and current numerical headers.

- BCRNEW continuation reuses independently computed validation gradients and
  constant normalization norms. Cached inverses receive periodic full audits
  and every direction is checked, with fresh-factorization recovery.

- C++ `cardinality_path` example computes and compares exact full global paths
  across 16 CCD/continuation configurations, covering four curvature families
  with fixed-root and node-refined geometry, plus an exact-only reference.

- A second Python production plot for least-squares loss plus beta*||x||^2,
  with extrema computed across affine cardinality slices, including interior
  minima, open endpoint limits and unpenalized intercepts.

- C++ and Python production full-path examples compare Elastic Net with
  betaPrime=beta against the four fixed-curvature paths, using native
  cardinality loss bounds in the output and plots.

- Elastic Net continuation results expose `solutionsByCardinality` in C++
  and both Python precisions, reusing owned support slices and raw loss
  extrema with gamma metadata, open-end attainment and partial-gap handling.

- `ElasticNetPath` for fixed-positive-betaPrime Elastic Net continuation in
  gamma: serial fixed-anchor regime solves, simultaneous events, exhaustive
  boundary fallback, optional worker-local batch search, active-factor reuse,
  product/Gram execution and validated KKT/dual diagnostics. Adds target-only
  fits, stored gamma queries, float/double Python bindings and CCD comparisons.

- Mathematics and implementation-design reports for fixed-beta-prime Elastic
  Net continuation in gamma, including signed regimes, both endpoint starts,
  fixed-anchor LP/ratio searches, degeneracy handling and validation. These
  reports accompany the implemented `ElasticNetPath` API.

- Python production example with the four fixed-curvature full paths and
  loss-versus-cardinality plots. Bands use native minimum/maximum loss bounds,
  preserve missing-cardinality gaps and label partial coverage. Includes
  headless export, point-relaxation comparisons and optional plotting tests.

- Inner convex-relaxation continuation results now expose sorted relocation
  delta values, owned records grouped by delta, and exact-threshold relocation
  lookup. Records retain endpoint solutions, xi provenance, residuals and
  evaluations without merging disconnected segments. Available on fixed-model
  and partition path results in C++ and both Python precisions; outer solvers
  are unchanged.

- Stored convex-relaxation paths now expose `solutionsByCardinality`, with
  actual-support affine slices, isolated zero crossings, analytic tails and
  raw least-squares loss extrema. Handles interior quadratic minima, relocation
  intervals, thresholded support, open-end nonattainment and partial coverage.
  Available on shared fixed-model and partition path results in C++ and both
  Python precisions; outer solvers are unchanged.

- Optional radial node refinement for partition-aware fixed-model continuation:
  q=c_max*d, q=d/k over positive d entries and kappa=c_max*eta, using the
  shared CCD geometry after paid selected-variable elimination. Curvature is
  fixed along delta and on resume, with fresh child selection/correction,
  model-aware cache invalidation, both Python precisions and CCD/spectral/
  exhaustive-support comparisons. Outer MaxMin solvers are unchanged.

- Partition-aware fixed-model BCR/WBCR/direct-q/OTR continuation with explicit
  or selected-elimination execution, zero-curvature unrestricted coordinates,
  nonzero analytic high tails, rank-aware affine/LP regimes, checked factor
  updates, parallel boundary search and optional validated relocation.
  Adds target queries, corrected child starts, resumable partial coverage,
  node-scoped numerical dual adapters, both Python precisions and independent
  CCD/analytic/exhaustive-support regressions. No outer optimization is added.

- Independent `BBOptions::avoidHessian` for CCD bounds in C++ and both Python
  precisions. Omits the reduced Schur Hessian while retaining selected LDLT
  reuse, recovery and design-based Hessian/quadratic queries. Includes
  dense/omitted comparisons, serial/parallel search comparisons and a
  100,000-column root regression. Broader `avoidGram` behavior is preserved.

- Optional `avoidGram` constructor argument for LDLT and QR ridge regressors,
  including both Python precisions. Uses sample-space regularized equations
  and borrowed uncentered inputs/responses; preserves feature-space defaults,
  intercept handling and custom direct-policy compatibility. Adds independent
  augmented-least-squares/PCG comparisons and a wide-design regression.

- Opt-in `avoidGram` execution for direct/canonical CCD and CCD node bounds:
  sample-space inertia validation, sample-space selected ridge reduction,
  product Hessian/quadratic queries, SVD eta and spectral estimates, and
  sample-space radial bisection. Dense defaults remain available. Includes
  float/double Python controls, dense/product comparisons and wide-design
  allocation-shape regressions. Evaluation also reuses gradient products and
  skips unnecessary uncentered/all-zero-curvature design copies.

- Optional CCD-only paid-node curvature refinement for q=c_max*d, q=d/k
  over positive d entries, and kappa=c_max*eta. Reuses selected ridge
  elimination, rank-aware geometry and LDLT spectral helpers; supports total
  curvature shrinking and negative derived q. Includes explicit/reduced CCD
  and CCD branch-and-bound adapters, float/double Python controls, local
  geometry diagnostics and independent convexity/support regressions.
  Fixed-curvature defaults, outer MaxMin and continuation remain unchanged.

- Public projected and ridge radial multiplier helpers, including singular
  range checks, explicit rank uncertainty and zero/unbounded-direction
  semantics. Both examples reuse them and no longer import test oracles; the
  ridge overload preserves LDLT reuse. Includes float/double Python bindings
  and analytic, spectral, centering and input-validation regressions.

- Shared projected-curvature d and ridge-coordinate eta helpers in C++ and
  float/double Python, with optional feature centering and an existing-LDLT
  overload for eta. Both examples reuse these helpers; weighted BCR shares the
  projection kernel while preserving rank snapping and zero-weight skips.
  Rank-selected orthogonal projection avoids QR coefficient solves using
  below-threshold pivots. Independent SVD/augmented-ridge regressions cover
  singular and wide designs.

- Serial optimized OTR continuation over the full shrunken PSD curvature
  domain, with ridge/zero starts, saved-sample continuation, adaptive delta
  steps, canonical negative-q support, explicit incomplete statuses and
  numerical saddle-gap checks. Includes float/double Python bindings and
  analytic, singular, mixed-sign and CCD-frontier regressions.

- Explicit total-curvature shrink helper in C++ and float/double Python,
  with spectral-margin, canonical CCD/path, ridge endpoint and input-validation
  regressions. The example accepts an optional shrink fraction (default 0.01)
  and compares matching shrunken WBCR CCD/path models and shrunken OTR CCD.

- Expanded full-OTR kappa=c*eta regressions across singular, correlated,
  orthogonal and zero designs, three ridge values and both precisions. Checks
  cover independent spectral thresholds, boundary nullity/witnesses, invalid
  multipliers, Eigen/Gram radial atoms and canonical q=kappa-beta semantics.

- Cardinality result `mergedSegments()` postprocessing in C++ and float/double
  Python bindings, combining connected coverage for the same exact support
  while retaining every original scoped proof and preserving unresolved gaps.

- Optional rescaled Gram iteration (Algorithm 2, Delattre et al., ICML 2023)
  for OTR radial maximum-eigenvalue upper estimates, with reusable rectangular
  spectral-norm helper, float/double Python controls and independent spectral
  regressions. Exact-arithmetic bounds remain explicitly numerical in floating
  point; the existing Eigen backend remains the default.

- Deterministic float/double radial q=c*d fixtures with independent SVD and
  spectral references, analytic singular/boundary cases, metamorphic checks,
  scalar CCD oracles, OTR total-curvature tests and paid-node/BB comparisons.
  Python regressions exercise existing direct-q and canonical APIs separately.

- Optional partition-aware BCR candidate heuristics for weighted/OTR
  branch-and-bound, with compile-time disabled defaults, root/periodic
  activation, explicit sweep/refit/time budgets, worker-local primal starts,
  original-objective publication, provenance and float/double Python controls.
  Auxiliary results never replace primary lower evidence or certify nodes.

- Reproducible Python BCR SPCA versus scikit-learn SparsePCA benchmark sweeps,
  with controlled threads, held-out loading-span reconstruction, sparsity
  pairing, repeated timings and JSON/CSV/Markdown reports. Optional metric and
  preprocessing regression tests do not add scikit-learn to solver dependencies.
  The benchmark defaults to beta=0.01; recorded runs retain their explicit beta.
- Optional WBCR SPCA benchmark mode constructs q=w*d with uniform simplex
  weights on nonzero residual-projection curvatures, reusing the native rank
  policy. Records q=0 BCR degeneracy, projection timing and geometry, with
  analytic/native bridge regression checks.
- Fixed radial OTR SPCA benchmarking, plus separate BCR/WBCR/OTR regression
  comparisons against scikit-learn Lasso/Elastic Net. Regression reports separate
  free grids from sample-count-linked alpha/l1_ratio experiments and explicitly
  identify native timings shared between protocols.

- Cardinality-indexed original sparse full paths with exact binary-input
  certificates, separate value/classification completion, optional singleton
  completion, bounded interval thread pools, resumable budgets/cancellation,
  recording/replay and target-checked frontier checkpoints. Includes float/double
  Python bindings and independent exhaustive-support comparisons.
- BCRNEW `fitObserved` streams accepted continuation and relocation segments
  to original-target candidate refits without promoting numerical lower estimates.
- Optional cardinality builds use Boost.Multiprecision headers; a checksum-pinned
  bootstrap helper and a legacy-only build switch are provided.

- Pinned clang-format 18 checks for changed C++ lines in CI, local read-only
  formatting checks, and optional CMake formatting targets.

- Debug assertions for simplex pivot selection, BCR regime transitions and
  coordinate-descent worker dimensions, preserving runtime error handling.

- BCRNEW fixed-anchor continuation with rank-aware regime solves, serial and
  optional parallel boundary searches, explicit exhausted-search status,
  stopping modes, computed-path interpolation and targeted delta queries.
- BCRKSI, WBCRKSI and direct-q WBCRKSIQ continuation, weighted/direct-q
  coordinate descent, curvature validation/selection and residual/gap diagnostics.
- OTR relaxation and outer optimization, branch-and-bound bounds and detailed
  search results, and SPCA relaxation/loading policies.
- Float/double Python bindings across solver families, path queries,
  diagnostics, OTR, branch-and-bound and SPCA.
- Solver comparison tests against coordinate descent and exhaustive support
  searches, including weighted/direct-q equivalences and sparse weight cases.
- Optional Cppcheck and GCC/gcovr coverage targets, configurable gates,
  HTML/XML reports, and dedicated CI jobs.
- Solver documentation index, source-inventory coverage validation, optional
  default-build Doxygen generation, and retained CI documentation artifacts.

### Changed

- Python production plots use Matplotlib error bars from each cardinality's
  minimum loss to its maximum loss with unconnected scatter markers,
  retaining gaps and partial-path labels.

- Branch-and-bound example accepts optional positional beta and delta, validates
  numeric ranges and overflow, and reports argument/solver errors with nonzero
  exit codes. Existing defaults remain 0.001 and 1900.

- Extended paid-support coordinate partitions to weighted/direct-q/canonical
  CCD and the OTR CCD inner oracle, retaining BCR objective semantics. Added
  original-index maps, child-domain validation, parent/child primal starts,
  paid-node versus actual-support candidate values, tagged gap divisors and
  node identities. Added opt-in cached selected reduction and child-model OTR
  composition, explicit unsupported capabilities, float/double Python APIs and
  independent partition/support-enumeration regression coverage.
  Added an explicit-state branch-and-bound curvature strategy (`StateWBCR` in
  Python). Direct-q ridge initialization and zero-curvature dual solves now
  reuse matrix-free PCG; Gram-construction domain cases avoid Gram assembly.

- Migrated BCR, weighted BCR, Lasso and Elastic Net CCD to the sole detailed
  prepared-worker design; removed the scalar-only engine and atomic parallel
  early-exit path. Added const `solve`, warm starts, optional histories, global
  first-order stopping and exact per-worker sweep budgets while preserving
  `fit`, parameter defaults, objective/gap scaling and BCR paid restrictions.
  Weighted projection workspaces are now explicit `WeightedBCRGeometry` objects.
  Python exposes the detailed APIs for both precisions in split binding units.
  Independent exhaustive regressions passed before migration and remain enabled.

- Direct-q CCD now uses `DirectQWeightedBCRImplementation` behind the shared
  `GenericCyclicCoordinateDescent` regressor, matching the BCR regressor pattern.
  Shared coordinate traversal and detailed start orchestration preserve static
  policies, const fitting, warm-start checks and explicit numerical statuses.

- Applied the repository's clang-format configuration to all project C++
  sources using clang-format 18.1.8.

- Doxygen validation checks rendered method, parameter and return contracts
  and verifies all supported solver/binding source files are included. The
  supplied archival PCA adapter remains explicitly excluded because its
  legacy implementation dependency is absent.

### Fixed

- BCRNEW scales upper-slack feasibility and refines dictionary directions to
  avoid spurious `SearchInconclusive` stops with small ridge coefficients and
  long threshold intervals, including the diabetes example at beta=0.001 and
  delta=20000. Fixed anchors and accepted-segment stationarity checks remain.

- Weighted residual projection handles an all-zero other-column span without
  solving a rank-zero QR system, preserving the positive curvature of an
  independent nonzero column next to zero columns.

- MSVC native test targets enable `/bigobj` for template-heavy Debug builds.

- Branch-and-bound residual verification uses precision-dependent tolerances
  for float and double solvers.
