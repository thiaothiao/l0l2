# BCRNEW continuation snapshots

`bcrnew_snapshot_tests` compares public results with `bcrnew.txt`, captured
before the inverse-audit and validation-product optimizations. The test never
updates its baseline automatically. It also verifies that a deliberately
changed coefficient fails comparison.

Fixtures cover float/double, both traversal directions, cached/cold correlated
solves, centering and intercepts, duplicate and zero columns, zero response,
fixed direct-q and canonical curvature (including negative q), partition
continuation, and the diabetes beta=0.001/delta=20000 regression. Partial
segment/work budgets, cancellation and unsupported zero curvature are recorded
with their actual statuses and lookup availability.

Each named record contains its field count and values. Metadata records store
status, full-path flag, segment count and relocation count. Point records store
delta, intercept, coefficients, then loss gradients. Every stored segment's
endpoints and relocation flag, plus fixed-delta queries and missing-query
markers, are compared. Factorization/update/search counters and timing are
deliberately not frozen.

Metadata and availability compare exactly. Finite numerical fields use
`abs(actual-expected) <= tolerance*(1+abs(expected))`, with tolerance 5e-4 for
float and 1e-8 for double. These snapshot comparison tolerances do not alter
solver tolerances or replace independent KKT, Fenchel-gap, CCD and path tests.
Nonfinite fields, missing records and extra records fail.

The default dense backend retains these strict checks. The opt-in `avoidGram`
backend is additionally compared against the same unchanged baseline with the
bidirectional curve comparator: every endpoint and midpoint, terminal point,
fixed query, status and availability must agree at the existing tolerances.
Equivalent subdivisions may differ after changing multiplication order.

```sh
cmake --build build --config Release --target bcrnew_snapshot_tests --parallel 2
ctest --test-dir build -C Release -R '^bcrnew_snapshots$' --output-on-failure
```

Only regenerate after an intentional, independently justified public behavior
change and review the complete data diff:

```sh
build/Release/bcrnew_snapshot_tests.exe --write tests/snapshots/bcrnew.txt
```

The path shown is for Visual Studio. Use the executable path appropriate to
the actual generator/configuration. A failed optimization must not be repaired
by regenerating snapshots or increasing tolerances.

## Coordinate partitions and node bounds

`bcrnew_partition_snapshot_tests` compares `bcrnew_partitions.txt`, captured
from frozen pre-optimization partition headers. The partition adapter shares
BCRNEW curve types but advances through its own partition-regime kernel;
unpartitioned BCRNEW measurements do not establish node-path performance.

The fixture covers all 27 three-coordinate branch assignments, float/double,
both traversal directions, explicit states and selected elimination, with and
without an intercept. Seven geometries cover kappa=beta, three radial families
fixed at the root, and the same three families recomputed at each node.
Stored points, queries, statuses, paid offsets, primal values, Fenchel gaps and
numerical dual evidence are frozen. Repeated node-bound requests exercise a
reused workspace, including one-segment paths that require target correction.
Full support-tree runs cover one and two workers. Hash values and performance
counters are excluded; provenance relationships and certificate flags are
checked exactly.

The portable partition check compares both curves at every stored endpoint
and midpoint, permitting equivalent affine subdivisions with the same numeric
tolerances. Fixed queries, statuses, numerical bounds and support-tree results
retain their reference comparisons. Every stored endpoint evaluation is also
checked against a fresh raw-operator evaluation, including exact-support
contact values. MSVC additionally checks every raw snapshot record.

This distinction was verified with GCC 13.2: the pre-optimization and optimized
captures contained the same 114,017 records with identical values. GCC and
MSVC nevertheless differed in raw subdivisions and exact-zero contact values
for coefficients near machine zero. The frozen reference was preserved, and
the portable gate includes a deliberately corrupted segment negative control.

```sh
ctest --test-dir build -C Release -R '^bcrnew_partition_snapshots$' --output-on-failure
```
