# Solver API and documentation

BCRNEW and partition continuation add opt-in `virtualAlternatives` under
`FirstPositive` with `directionFirst`: inherited assignments, checked QR row
exchanges, lazy/eager virtual equations and small-boundary serial search.
See the solver guides for controls, numerical limits and fallback behavior.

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

BCRNEW and partition continuation offer the opt-in
`extendFirstPositive` path control: a scalar search extends the physical ray
under general model optimality, independently of its initial regime labels,
without forming a Gram matrix. The control defaults to false and applies
only to first-positive advancement.

The generated API includes the supported least-squares solvers, SPCA
relaxations, shared numerical routines, and Python registration helpers.
Use the Classes and Files indexes for individual types, parameters, and methods.
The BCRNEW path offers `Param::avoidGram` for raw-design gradients, cached
active Gram columns and a blocked exact Gram Frobenius norm; partition
continuation reuses active products within each worker. Dense regime systems and model-dependent
curvature preparation remain; see the respective solver guides for limits.
Python names use `f` and `d` suffixes for float and double precision.

| Family | C++ entry points | Header or guide |
| --- | --- | --- |
| Ridge | `LDLTL2Regressor`, `QRL2Regressor`, `PCGL2Regressor` | [Direct/sample-space and matrix-free ridge](../l0l2/leastsquares/l2regressor/README.md) |
| Coordinate descent | `BCRRegressor`, `WeightedBCRRegressor`, `DirectQWeightedBCRRegressor`, `LASSORegressor`, `ELASTICNETRegressor` | `l0l2/leastsquares/cycliccoordinatedescent/`; [weighted BCR](../l0l2/leastsquares/cycliccoordinatedescent/weightedbcr.md) |
| Original continuation | `LinearSolver`, `PathStep` | `l0l2/leastsquares/linear/solver.hpp`, `step.hpp` |
| Fixed-anchor continuation | `BCRNEW` | [Path queries, stopping modes and statuses](../l0l2/leastsquares/linear/bcrnew.md) |
| Fixed-ridge Elastic Net continuation | `ElasticNetPath`, varying gamma with fixed betaPrime | [Gamma path, cardinality/loss groups, endpoint queries and diagnostics](../l0l2/leastsquares/linear/elasticnetpath.md) |
| Partitioned fixed-curvature continuation | `PartitionContinuation`, `BBPartitionPathBound` | [Paid states, endpoint tails, relocation and node queries](../l0l2/leastsquares/linear/partitioncontinuation.md) |
| Canonical and weighted continuation | `BCRKSI`, `WBCRKSI`, `WBCRKSIQ` | [KSI](../l0l2/leastsquares/linear/ksi.md), [direct-q extension](../l0l2/leastsquares/linear/ksi_q.md) |
| OTR relaxation and outer optimization | `OTRKSI` and OTR saddle/vertex policies | [OTR guide](../l0l2/leastsquares/otr.md) |
| Optimized OTR continuation | `OTRContinuation` over the full shrunken curvature domain, including negative q | [OTR continuation](../l0l2/leastsquares/otr.md#optimized-saddle-continuation) |
| Spectral upper estimates | `gramSpectralNormUpperBound`, optional OTR Gram iteration | `l0l2/leastsquares/spectral.hpp`; [spectral semantics](../l0l2/leastsquares/otr.md) |
| Global sparse optimization | Branch-and-bound engine and compatibility solver | [Bounds, certificates and search](../l0l2/leastsquares/branchandbound/branchandbound.md) |
| Original cardinality full path | `CardinalityPath`, exact rho geometry, optional completion, sequential/pool execution, merged coverage view | [Cardinality state, certificates and restart](../l0l2/leastsquares/cardinality/README.md) |
| Sparse PCA | `SPCA` with BCR, weighted, direct-q, OTR and branch-and-bound loading policies | [SPCA input formats and policies](../l0l2/pca/spca.md) |
| Python | All registered solver families and diagnostic/result types | [Python solver guide](../python/solvers.md) |

Curvature validation and selection, contact gaps, residuals, path LPs and
boundary assignments are documented alongside the solver headers. See also
the [performance notes](../technicalreports/solver-performance.md) and
[changelog](../CHANGELOG.md).

The [cardinality example](../examples/cardinality/README.md) computes the full
global rho path with all four fixed/refined curvature families and both CCD
and continuation proposals, comparing every run with an exact-only reference.

Fixed convex-relaxation continuation results support
cardinality groups with raw and ridge-regularized loss extrema, each retaining
solutions or explicit unattained limits. The groups support
the [Python production plotting example](../examples/production/python.md),
showing raw and ridge-regularized loss error segments against cardinality, including an
Elastic Net comparison with fixed betaPrime=beta. Inner relaxation paths expose
[`relocationDeltas`, `relocationsByDelta` and `relocationsAt`](../l0l2/leastsquares/linear/pathrelocations.md)
for stored fixed-delta connections, including endpoints, xi provenance and
numerical diagnostics. Outer optimization results do not expose these methods.
They also support
[`solutionsByCardinality`](../l0l2/leastsquares/linear/pathcardinality.md):
owned solution slices and raw/regularized least-squares bounds by actual
coefficient cardinality, with explicit attainment and partial-coverage semantics.

For measured Python SPCA comparisons against scikit-learn, see the
[benchmark protocol and runner](../tools/spca_benchmark.md).
Separate [regression experiments](../tools/regression_benchmark.md) compare
BCR/WBCR/OTR against scikit-learn Lasso/Elastic Net, including sample-count links.

All CCD regressors use one [detailed prepared-worker design](../l0l2/leastsquares/cycliccoordinatedescent/README.md),
with const point solves, explicit stopping statuses and worker-local caches.
The [direct-q guide](../l0l2/leastsquares/linear/ksi_q.md) describes curvature-specific
diagnostics and static numerical policies.
BCRNEW uses scaled upper-slack feasibility and corrected dictionary directions
for continuation across large threshold ranges; see its [numerical behavior](../l0l2/leastsquares/linear/bcrnew.md).
Its [regression snapshots](../tests/snapshots/README.md) and
[profiling protocol](../tools/bcrnew_benchmark.md) cover continuation changes.
Partitioned node paths use their own regime kernel and fit-local evidence
cache; their snapshots include branch-and-bound node bounds and support trees.
The [coordinate partition guide](../l0l2/leastsquares/partitions.md) covers paid
states, explicit/reduced backends, child-domain OTR and certificate scope.
Its optional CCD node refinement recomputes projected maximum, uniform-active
or ridge-eta radial curvature after selected ridge elimination. This option
is available for partitioned CCD, partition-aware fixed-curvature continuation
and their branch-and-bound bounds. Continuation selects once per node, retains
curvature along delta and on resume, and reselects for a corrected child start.
Outer MaxMin solvers do not use this option.
The [optional no-feature-Gram mode](../l0l2/leastsquares/partitions.md#optional-execution-without-a-feature-gram)
uses sample-space validation/reduction and SVD geometry for wide designs.
CCD branch-and-bound can also [omit only the reduced Hessian](../l0l2/leastsquares/partitions.md#omit-only-the-reduced-hessian)
with `BBOptions::avoidHessian`, retaining selected dense solves and product queries.
Weighted/OTR branch-and-bound also supports an optional
[budgeted BCR candidate heuristic](../l0l2/leastsquares/branchandbound/branchandbound.md#optional-bcr-candidates)
through a separate candidate-only channel.
The [radial curvature fixture guide](../tests/radial_q.md) describes independent
q=c*d and total-kappa spectral/domain, CCD, continuation and node regressions.
The [OTR guide](../l0l2/leastsquares/otr.md) also covers shared
`computeProjectedCurvature` (d), `computeRidgeCurvature` (eta, including LDLT
reuse), `computeProjectedCMax` and `computeRidgeCMax` radial multipliers, and
explicit `shrinkTotalCurvature` for fixed-curvature CCD and
canonical continuation.

## Generate and validate

Install Doxygen, Python 3, CMake, Eigen and Boost headers, then run:

```sh
cmake -S . -B build-docs -DL0L2_BUILD_DOCS=ON \
  -DL0L2_BUILD_PYTHON=OFF -DL0L2_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
cmake --build build-docs
```

The default build generates HTML at `build-docs/docs/html/index.html` and XML
at `build-docs/docs/xml`. With Doxygen available, an ordinary configuration
also provides the explicit `l0l2_docs` target. `L0L2_BUILD_DOCS=ON` requires
Doxygen and Python at configuration time and adds generation to the default
build; it does not require compiling the solver tests or extension.

Every generation checks Doxygen warnings, rendered method briefs, named
parameter descriptions, and non-void return descriptions. A source-inventory
check additionally requires every current `.hpp`/`.cpp` under `l0l2/` and
`python/` to appear in the current XML index, including newly added solvers.
It does not accept stale XML files as coverage. Negative-control tests verify
that missing inputs and missing contracts fail validation.

GitHub CI performs this generation on pushes and pull requests and retains the
HTML/XML documentation and warnings log as the `doxygen-documentation` artifact.
No publishing to a public documentation site is configured.

## Explicit archival exclusion

`l0l2/pca/solver.hpp` is a supplied archival adapter for `L0L2SPCA`. It includes
`l0l2/leastsquares/cycliccoordinatedescent/l0l2.hpp`, which is absent, and refers
to a legacy `L0L2Regressor`. It is excluded from the supported API and Doxygen
inventory. Current SPCA relaxation policies are provided by
`l0l2/pca/relaxations.hpp`. Restoring the archival adapter would require its
missing implementation and a separate compatibility review.

The [Python production example](../examples/production/python.md) compares
BCRPath and ElasticNetPath in separate raw-loss and ridge-regularized-loss
figures, both with log10 vertical axes.

BCR continuation uses one-byte `RegimeCode` / `RegimeLabels` for working labels
and persistent relocation keys. Custom C++ regime policies should use these aliases;
Python partition labels remain integer lists. See the continuation guides.

Anchor-local BCRNEW and partition search registries pack only ambiguous
boundary choices, with one inline 64-bit word and multiword overflow. Numerical
assignments and public result labels retain `RegimeLabels`; see the continuation
guides for storage scope and limitations.
