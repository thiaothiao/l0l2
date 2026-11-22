# Stored relocation queries

Fixed convex-relaxation continuation results (`BCRNEW`/`BCRKSI`, `WBCRKSI`,
`WBCRKSIQ`, fixed-kappa `OTRKSI`) and partitioned inner path results provide:

- `relocationDeltas()`: sorted unique delta values at accepted relocations.
- `relocationsByDelta()`: a map from each delta to its relocation records.
- `relocationsAt(delta)`: the records at an exact stored delta, or an empty list.
  Negative or nonfinite queries throw `std::invalid_argument` (`ValueError` in
  Python). Close but different delta values are not grouped by tolerance.

All three methods inspect stored coverage and perform no numerical solve.
They prefer `curve` when nonempty, otherwise use traversal `segments`; they
never count both lists. They use the accepted segment's `relocation` flag,
not the diagnostic `relocations` counter. Ordinary breakpoints, fixed-delta
plateaus and failed relocation attempts are not reported as relocations.

Each owned `RelocationInfo` contains:

| Field | Meaning |
| --- | --- |
| `segment` | The complete accepted segment: `begin`/`end` solutions (coefficients, intercepts, gradients and delta), `xiBegin`/`xiEnd`, `optimalityResidual`, optional `beginEvaluation`/`endEvaluation`. |
| `sourceSegment` | Index in the source result's `curve` or `segments`. |
| `sourceInCurve` | True when the source is `curve`. |
| `xiKnown` | Whether xi has a known ridge-origin offset (`xiOriginKnown`). False means stored xi coordinates are relative. |

Records within a delta retain source order. Canonical curve records follow
ridge-to-zero xi order; traversal fallback records retain their original
orientation. Multiple segments at one delta remain separate, even if their
endpoints or xi intervals are disconnected. No combined interval is invented.
Partial, cancelled or exhausted results report only accepted stored relocations;
an empty answer does not establish their absence on uncomputed coverage.
Optional evaluations and residuals retain their existing numerical meaning
and are not promoted to rigorous certificates.

```cpp
auto deltas = result.relocationDeltas();
for (const auto &[delta, records] : result.relocationsByDelta()) {
    for (const auto &record : records) {
        const auto &piece = record.segment;
        // Fixed delta, affine connection from piece.begin to piece.end.
        // record.sourceSegment identifies its original stored segment.
    }
}
```

Python exposes the same methods on `PathResultf/d` and
`PartitionPathResultf/d`. `relocationsByDelta()` returns a dictionary whose
values are lists of `PathRelocationInfof/d`. Nested segment and solution
accessors return copies, so edits do not alter the stored path.

```python
for delta, records in result.relocationsByDelta().items():
    for record in records:
        piece = record.segment
        print(delta, piece.xiBegin, piece.xiEnd,
              piece.begin.x, piece.end.x, piece.optimalityResidual)
```

This complements `evaluateDelta(delta, Representative::Interval)` (Python
`PathRepresentative.Interval`), which queries an inverse xi interval, and
`solutionAt(delta)`, which returns no solution at an ambiguous relocation.
Extraction does not select a representative or extend the path. Outer MaxMin
solvers and optimized `OTRContinuation` results are outside this API.
