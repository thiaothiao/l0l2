# Cardinality and loss queries on stored inner paths

`BCRNEW`, `BCRKSI`, `WBCRKSI`, `WBCRKSIQ`, fixed-curvature `OTRKSI` and
`PartitionContinuation` and `ElasticNetPath` results expose `solutionsByCardinality(A, b,
zeroTolerance=0)`. This is postprocessing of a convex-relaxation continuation
result. It performs no fit, support refit or outer optimization.

For `ElasticNetPath`, shared `delta`, `deltaLower` and `deltaUpper` fields
represent gamma. Ridge is included only at gamma zero; the known zero tail
starts at `gammaZero`. Analysis points contain coefficient/intercept and
threshold metadata, without Elastic Net diagnostic evaluations.

```cpp
auto groups = result.solutionsByCardinality(A, b);
for (const auto &[k, group] : groups) {
    // group.segments: every found interval or isolated point of cardinality k.
    const auto &best = group.minimum;
    const auto &worst = group.maximum;
    if (best.solution) {
        // best.solution->x, best.solution->delta, best.loss.
    }
    // best.attained(), worst.attained() distinguish solutions from limits.
}
```

The returned map is sorted by found cardinality; absent keys were not found in
the known path. Cardinality counts `abs(x_i)>zeroTolerance`, with exact zero
as the default. The intercept is not counted. On a paid partition, selected
coordinates count only when their actual coefficient is nonzero, even though
their objective charge is still paid. A positive tolerance affects only this
analysis and never edits the stored path.

Loss means the raw sum of squared residuals
`||A*x + intercept - b||^2`, without ridge, relaxation or cardinality penalties
and without dividing by sample count. Stored intercepts are retained; data is
not centered again. The supplied design can be the original design or a held-out
evaluation design with the same number of columns. Result objects do not retain
the original training matrix. Evaluation uses matrix-vector products, not a
feature Gram matrix.

Each group also exposes `minimumRegularized` and `maximumRegularized` for
`||A*x + intercept - b||^2 + beta*||x||^2`. They use the same
`PathLossExtremum` type as `minimum` and `maximum`, with `.loss`, optional
`.solution`, `.limit` and attainment information. `group.beta` records the
weight: the source result's `beta` for BCR/KSI/partitioned paths (excluding
the separately configured `extraRidge`), or `betaPrime` for Elastic Net.
The intercept is never penalized. Zero beta gives identical raw and
regularized extrema; negative or nonfinite beta metadata is rejected.

The regularized extrema are optimized separately across all stored slices,
including an interior quadratic minimum when present. Their witnesses can
differ from those of the raw loss. Analytic tails, open endpoint limits,
attained ties and partial-path gaps follow the same rules for both objectives.
No additional Gram matrix or support refit is needed.

Each affine source is split at every coefficient zero crossing, or at both
`-zeroTolerance` and `+zeroTolerance` crossings. This includes crossings inside
fixed-delta relocation segments and selected-coordinate sign changes. A
simultaneous crossing can skip cardinalities. An isolated lower-cardinality
point is retained. The method does not rely on monotonic cardinality or a
sampling grid.

`group.segments` owns `PathCardinalitySegment` records:

- `begin` and `end` are finite coefficient/intercept points or endpoint limits.
- `beginClosed` and `endClosed` indicate membership at each endpoint. With an
  open endpoint, its limit may have a different cardinality.
- `deltaLower` and `deltaUpper` describe the threshold range. A relocation can
  have equal threshold bounds but distinct coefficient endpoints.
- `sourceSegment`, `sourceInCurve` and `fractionBegin/End` locate a clipped
  interval in the source `curve`, or traversal `segments` when no curve exists.
- `analytic` marks cached constant plateaus, with no source segment index.
  An infinite `deltaUpper` represents an unbounded constant tail; its finite
  `begin` and `end` retain a valid representative threshold. Never interpolate
  through an infinite threshold.

Closed shared endpoints can appear in several source slices; records are not
merged across source boundaries or uncomputed gaps. Cached ridge and high
plateaus are included even for partial results, consistently with `solutionAt`.
A nonzero high tail on a paid node is retained. An isolated last accepted
anchor is included when no affine coverage exists. An empty result yields an
empty map. For a complete full-path result the groups cover that path; for a
partial result they describe only its stored coverage and known analytic tails.

Squared-residual loss is a convex quadratic on each affine slice. The analysis
checks endpoint bounds and an interior stationary point, so its minimum can
lie inside a segment. Maximum bounds occur at endpoints; a constant interval
also has finite attaining representatives. Per-cardinality `minimum` and
`maximum` are `PathLossExtremum` records:

- `loss` is the infimum or supremum over all found slices of that cardinality.
- `solution` is present only when a point of that cardinality attains the bound.
- `limit` is always a finite coefficient/intercept witness, including when
  `solution` is empty. It may have a different cardinality at an open boundary.
- `attained()` reports whether `solution` is present. Attained ties are preferred.

For example, along `x(t)=t`, `0<t<=1`, with `A=1` and `b=2`, cardinality one has
minimum loss 1 at x=1. Its supremum is 4 as x tends to zero, but no cardinality-one
solution attains 4. Returning x=0 as its maximizing solution would be incorrect.

These are numerical extrema of the stored affine curve, not certificates of
the original cardinality-constrained regression optimum. Crossing ratios and
dot products use extended working precision where available, while solutions
retain the original scalar precision. Invalid data, shapes or tolerances throw
`std::invalid_argument`; nonrepresentable residuals/losses or support witnesses
report an exception instead of fabricating an extremum.

Python exposes the same method on `PathResultf/d`, `PartitionPathResultf/d`
and `ElasticNetPathResultf/d`:

```python
groups = result.solutionsByCardinality(A, b, zeroTolerance=1e-8)
for k, group in groups.items():
    pieces = group.segments
    best = group.minimum
    best_regularized = group.minimumRegularized
    worst_regularized = group.maximumRegularized
    if best.attained:             # Property in Python; method in C++.
        x = best.solution.x
    else:
        limit_x = best.limit.x    # A limit, not an attaining solution.
```

`PathCardinalityGroupf/d`, `PathCardinalitySegmentf/d` and `PathLossExtremumf/d`
are owned value types. Returned arrays/points do not share mutable solver state.
Outer MaxMin, optimized OTR continuation and original exact-cardinality path
solvers do not receive this API.
