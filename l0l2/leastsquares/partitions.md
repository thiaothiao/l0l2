# Paid-support CCD partitions

`partitions.hpp` defines a common original-coordinate partition using the
existing `CoordinateState` values:

| State | Node semantics |
| --- | --- |
| `Unknown` | Undecided coordinate; use the selected convex relaxation penalty. |
| `Nonzero` | Selected coordinate; unrestricted ridge update with an unconditional paid rho charge. It may attain zero. |
| `Zero` | Coefficient is exactly zero, with no unconstrained gradient condition. |

An empty state array means all coordinates are undecided. `PartitionView`
validates and borrows immutable states; `CoordinatePartition` owns an explicit
array, allowed/selected/undecided/excluded lists and forward/reverse index maps.
Maps always refer to original columns. A solver never modifies its partition.

## Solver coverage

All CCD classes expose `partitionCapability`. BCR, weighted BCR, direct-q and
canonical-curvature CCD support `PaidSupport`; Lasso and Elastic Net report
`Unsupported` and reject nonempty paid-support partitions. Their unrelated
convex penalties are not advertised as sparse-node lower bounds.

```cpp
const auto parent = solver.solve(A, b);
CoordinateStates child = CoordinateStates::Constant(A.cols(), CoordinateState::Unknown);
child[0] = CoordinateState::Zero;
child[1] = CoordinateState::Nonzero;
auto node = solver.solve(A, b, &parent, nullptr, child);
```

Selected coordinates bypass the undecided scalar policy and use a ridge
update. Fixed-zero coordinates are masked before cache initialization and
skipped in sweeps. Full returned loss gradients retain original coordinates.
The canonical OTR CCD oracle accepts the same states through `OTRInnerProblem`.
The continuation oracle returns `UnsupportedPartition` for constrained nodes;
it must not silently ignore them.

The beta-positive curvature convention is kappa=beta+q for legacy direct q,
and the input kappa itself for canonical OTR. Only undecided coordinates carry
curvature subtraction. Selected/excluded input entries need not be positive;
their effective curvature is zero. Inputs remain finite and dimensionally
consistent. Node validation checks the allowed matrix and includes selected
ridge columns; excluded columns do not enter its PSD test. Invalid new node
curvature throws `invalid_argument`; uncertain validation throws `runtime_error`.
At rho=0 the relaxation is ridge independently of curvature feasibility; an
otherwise inadmissible requested curvature is represented by effective zero
curvature, with that actual model retained in the result.

Fixed-weight WBCR retains the existing original-coordinate projection and
simplex weights. Its inherited q is mapped/revalidated on each child; weights
are not renormalized and this is not optimization over a larger child domain.
The partitioned OTR adapter instead optimizes the reduced child model using
the existing outer algorithm and preserves its polytope/contraction scope.

## Values, gaps and identities

Curvature evaluations distinguish:

- `relaxationPrimal`: convex node objective, including paid selected costs;
- `paidOriginalObjective`: closed paid-node original objective;
- `originalObjective`: feasible original candidate counting actual nonzeros;
- `selectedOffset`: rho times the selected count;
- `numericalDualEstimate`, absolute `fenchelGap`, and an optional independent
  `certifiedLowerBound`.

At a constrained node, `contactGap` equals
`paidOriginalObjective + extraRidge*x.squaredNorm() - relaxationPrimal`, up to
roundoff. The actual-support candidate may save paid costs when selected
coefficients attain zero.

BCR detailed results expose corresponding `partitionObjectives`, their absolute
gap and an empty built-in `certifiedLowerBound`. Gap normalization is tagged:
BCR divides by positive primal (one at zero); curvature CCD divides by
max(1,abs(primal)). `gapDivisor` records the actual divisor, including offsets.
No node bound is reconstructed from an unspecified relative gap.

Selected zeros keep their node cost but contribute no original support count.
Curvature derivatives are zero outside undecided coordinates. Excluded entries
contribute feasibility only. Singular quadratic dual construction checks range
compatibility before exposing a finite numerical estimate. Built-in floating
point estimates and tolerance-accepted PSD checks are not rigorous certificates.
The unrestricted bound-summary helper rejects restricted node evidence.

`partitionIdentity`/`nodeIdentity` distinguish state, data, model, threshold,
centering and adapter convention. A monotone parent-to-child transition can
reuse a compatible primal vector, then masks excluded entries and rebuilds all
residuals and evidence. Primal reuse never authorizes certificate reuse. A changed
curvature still needs validation in the child domain.

## Optional selected-variable elimination

`partitioned.hpp` composes existing strategies without a second numerical
implementation:

```cpp
PartitionedCurvatureSolver<double> engine;
PartitionedCurvatureSolver<double>::Workspace workspace;
auto result = engine.solve(A, b, param, child, workspace,
                          PartitionExecution::EliminateSelected);
if (result.point) use(result.point->solution);
```

The default execution is `ExplicitStates`. The optional dense backend reuses
`BBDenseReducer`, including its selected-system cache, reduction constants and
reconstruction. It solves with the selected ridge factorization, never an
explicit inverse, and returns original/reduced maps and `reductionIdentity`.
Excluded children with unchanged selected columns reuse that factorization.
Every workspace must be local to its worker. Dense Schur storage is opt-in;
explicit-state CCD remains available for wide problems.
Direct-q ridge initialization and zero-curvature dual construction use the
existing matrix-free PCG routine. Gram-construction feasibility cases (q=0 or
0<=kappa<=beta) also avoid Gram assembly. General dense PSD validation still
forms a matrix unless an appropriate validation policy is supplied.

`PartitionedOTRSolver` uses the same reducer and existing outer algorithm on
undecided variables only. Its result separates the achieved inner numerical
lower estimate, independently certified lower evidence if available, scoped
contracted saddle upper, recovered point and original candidate. The complete
outer result retains its domain and certification tags. It does not relabel
restricted-polytope completion as full OTR optimality. All-selected/all-excluded
nodes are solved as closed ridge leaves without invoking an empty outer problem.

Current curvature partition backends require beta>0. Zero-ridge reduction
returns `UnsupportedZeroRidge` without assuming an invertible selected Gram.
Selected reduction with extra ridge reports `UnsupportedExtraRidge`; the CCD
adapter supplies an explicit-state fallback, while the OTR adapter returns no
point for this unsupported reduction. Reduction failures remain exceptions or
explicit numerical inner failures, not synthetic feasible outputs.

Existing branch-and-bound reduced and state-aware strategies continue to use
absolute node gaps. The support-tree engine constructs its existing dense
reduced models before invoking either bound strategy. `BBStateCurvatureBound`
adds an explicit-state fixed-q or
canonical node strategy; Python exposes its q variant as `BBBoundFamily.StateWBCR`.
It exports numerical dual evidence only, never a rigorous pruning certificate.
All strategies include paid offsets once. Strict reliability retains safe or
independently certified bounds; a new numerical dual does not become a strict
pruning certificate. Equal-bound queues, unresolved-node fallback branching and
per-worker numerical state remain in the existing support-tree engine.

## Python

All scalar APIs use `f`/`d`. Direct-q now accepts `states=` just like BCR and
weighted CCD. `CoordinatePartition(columns, states=None)` exposes owned maps.
`solvePartitionedCurvaturef/d` accepts existing direct-q parameters and an
execution enum; `solvePartitionedOTRf/d` accepts existing OTR options. These
functions use call-local workspaces, copy inputs before releasing the GIL and
return independent result arrays. C++ callers can retain a worker-local
workspace for cross-node factorization reuse. The Python reduction helper uses
the standard closest tie policy; custom static policies remain a C++ choice.

The tests compare all three-coordinate partitions with state-aware BCR and
small original-support enumeration, plus explicit/reduced equivalence, selected
zeros, singular domains/range conditions, child inheritance, scoped OTR evidence,
zero-ridge capability limits and Python ownership/scaling. Partition handling
adds no event recording, clocks, observer payloads or viewer synchronization.
