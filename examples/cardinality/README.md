# Exact global cardinality path with numerical proposals

`cardinality_path` computes the entire globally certified value path of

```text
min_x ||A*x-b||^2 + beta*||x||^2 + rho*||x||_0,   rho >= 0.
```

It runs a fixed correlated 6-by-4 integer fixture without an intercept. The
small problem makes exact rational arithmetic practical and the output
reproducible. Replace `data()` in `main.cpp` to experiment with another target;
exact arithmetic and support search can be expensive on larger problems.

## Build and run

Use an existing configured build, or configure with examples and cardinality
enabled (Eigen and Boost headers are required):

```sh
cmake -S . -B build-cardinality-example -DL0L2_BUILD_PYTHON=OFF
cmake --build build-cardinality-example --config Debug --target cardinality_path --parallel 2
```

For a Visual Studio build:

```sh
build-cardinality-example/examples/cardinality/Debug/cardinality_path.exe
build-cardinality-example/examples/cardinality/Debug/cardinality_path.exe 0.001 0.01
ctest --test-dir build-cardinality-example -C Debug -R '^cardinality_example$' --output-on-failure
```

For a single-configuration generator, omit the `Debug` executable subdirectory
and use the configured build type. Supply Eigen through `EIGEN3_INCLUDE_DIR`
or its CMake package if necessary. See the [cardinality guide](../../l0l2/leastsquares/cardinality/README.md)
for Boost setup. `L0L2_BUILD_CARDINALITY=OFF` omits this example.

Arguments are `[beta [shrinkFraction]]`, defaulting to `0.5` and `0`.
`beta` must be positive and finite; shrink must be finite and in `[0,1)`.
`--help` prints usage. No fixed delta is requested: the global path covers
every original penalty rho, with `rho=beta*delta^2`.

## Sixteen configurations

Each of the following families runs with CCD and continuation proposals,
both unrefined and refined:

| Total curvature kappa | Shared family | Geometry |
| --- | --- | --- |
| `beta` | `Disabled` | Ordinary BCR; node refinement leaves this baseline unchanged. |
| `beta + cmax*d` | `ProjectedMaximum` | Projected residual curvatures and their maximal admissible radial multiplier. |
| `cmax*eta` | `RidgeMaximum` | Inverse-diagonal ridge curvatures and their maximal admissible radial multiplier. |
| `beta + d/k` | `ProjectedUniformActive` | Uniform projected excess curvature; k counts strictly positive d entries. |

The two appearances of `cmax` refer to their respective projected and ridge
radial problems. They are not generally the same number. Root kappa vectors
are printed. The shared `CCDNodeCurvatureRefinement::select` routine computes
them; the example does not implement another curvature calculation.

Unrefined cases compute geometry once on the root design and inherit that
fixed original-coordinate kappa throughout the support tree. Refined cases
recompute geometry at each node, after eliminating paid selected variables
with the original ridge beta and removing excluded variables. The active k
can therefore change between nodes. The two baseline-beta rows per backend
are intentionally equivalent controls.

With the default zero shrink, the four formulas above are used directly.
An optional positive shrink removes that fraction of **excess q** for the
projected families, preserving beta, and of **total kappa** for the ridge
family. Shrinking ridge kappa can produce negative derived q=kappa-beta;
the canonical model supports this. Radial endpoints and relaxations remain
numerical calculations, not exact certificates.

## Solver composition and certification

CCD proposals use `BBStateCurvatureBound<double>` and the existing paid-state
`DirectQWeightedBCRRegressor`. Continuation proposals use
`BBPartitionPathBound<double, OTRKappaModel<double>>`, which queries existing
`PartitionContinuation` paths at each node's requested delta, with its existing
CCD correction when necessary. These are node-local continuation solves;
`seedContinuation` is a separate optional root-candidate operation and is not
needed here.

Each numerical backend is composed into `CardinalityNumericalProposal` and
then `CardinalityPath`. The example's small wrapper only counts proposal
calls and finite candidates; numerical workspaces remain session-local.
Execution is sequential, and only those diagnostic counters are shared.
An unavailable numerical proposal falls back to exact search. A finite
proposal is a candidate, not a convergence or optimality certificate.

An additional `CardinalityNoProposal` run supplies an exact-only reference.
All runs enable `CompleteUnknownCardinalities`, use separate value/completion
budgets of 32 nodes per `advance` call, and resume the same engine until both
completion flags are true. An explicit 1000-call limit reports failure rather
than presenting partial coverage as a full path.

Output includes completion flags, value/completion node counts, proposal
counts, raw/merged segment counts, elapsed microseconds and exact agreement.
Each merged interval prints the exact affine value `cost + |support|*rho` and a
zero-based support. Different optimal supports may tie at a shared endpoint.
Timing covers construction and search, excluding root curvature selection
and reference comparison; it is illustrative, not a performance claim.

Every configuration compares its original exact value envelope with the
exact-only reference at the union of certificate endpoints, interval
midpoints and two points on the infinite tail. Different subdivisions or
tied representatives are allowed. Missing coverage, a failed/stopped search,
an exhausted call limit, or a value mismatch returns a nonzero exit status.
