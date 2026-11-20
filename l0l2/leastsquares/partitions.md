# Paid-support CCD partitions

Fixed-curvature paths over these same paid states are available through the
[partition continuation adapter](linear/partitioncontinuation.md), including
zero-curvature coordinates, nonzero high tails and node-scoped path queries.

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

## Optional radial refinement for CCD

Fixed weights and fixed q/kappa remain unchanged by default. To recompute a
radial family at each node, configure the CCD adapter explicitly:

```cpp
PartitionedCurvatureSolver<double> solver;
solver.refinement.family = CCDNodeCurvatureFamily::ProjectedMaximum;
solver.refinement.shrinkFraction = 0.01; // optional total-kappa shrink
PartitionedCurvatureSolver<double>::Workspace workspace;
DirectQWeightedBCRRegressor<double>::Param param;
param.beta = 0.7;
param.delta = 0.6; // leave param.q and param.kappa empty
auto result = solver.solve(A, b, param, child, workspace);
// result.refinement contains local d/eta, multiplier, activeCount and kappa.
```

Let U be undecided and F paid/selected. With centered data when fitting an
intercept, the adapter reuses the selected ridge reducer to form
`G_F=A_F^T*A_F+beta*I`, `R_F=I-A_F*G_F^{-1}*A_F^T` and the compatibility
design `T=R_F^{1/2}*A_U`. It chooses curvature such that
`T^T*T+beta*I-diag(kappa_U)` is positive semidefinite. This is the Schur
complement of the full allowed node matrix: selected variables retain their
ridge curvature. Selecting from raw A_U alone can violate convexity.

The three families are:

| Family | Recomputed geometry | Canonical curvature on U |
| --- | --- | --- |
| `ProjectedMaximum` | d_i is the squared residual of T_i against the other T columns | beta + c_max*d, with c_max from `computeProjectedCMax(T,d)` |
| `ProjectedUniformActive` | Same d; k counts strictly positive d entries | beta + d/k; use beta when k=0 |
| `RidgeMaximum` | H=T^T*T+beta*I, eta_i=1/(H^{-1})_ii | c_max*eta, with c_max from `computeRidgeCMax(factor,eta)` |

The projected families reuse rank-aware QR and SVD routines without forming
T^T*T for d/c_max. The ridge family factors H once and reuses that LDLT for
eta and c_max. Only U receives curvature; selected/excluded effective entries
are zero. The paid offset, original beta and rho remain unchanged. Total kappa
is used for the ridge family because q=kappa-beta can be negative.

`shrinkFraction` defaults to zero and may be in [0,1]. The projected families
shrink q, giving `kappa=beta+(1-epsilon)*c*d`. The ridge family shrinks total
kappa, giving `(1-epsilon)*c*eta`; for feasible curvature this gives the
reduced quadratic a margin of at least epsilon*H in exact arithmetic. At one,
the projected families retain BCR, while the ridge family becomes ridge plus
its paid offset. The multiplier in the diagnostic selection is the
unshrunk multiplier; `kappa` records the applied shrink.
At delta=0 the CCD result's coefficients use effective kappa=0 for ridge;
the selection diagnostics retain the chosen geometric kappa.
Singular projected designs with d=0 use q=0 without multiplying an infinite multiplier by zero.
Empty U returns empty geometry and solves the paid ridge leaf.

Refinement conflicts with supplied fixed q/kappa or positive extra ridge and
rejects those combinations. It requires beta>0; the existing zero-ridge
unsupported status is retained. Both explicit-state and eliminated CCD
execution use the same geometry; even explicit execution therefore pays the
existing dense selected-reduction setup cost when refinement is enabled.
Worker-local selected factorizations remain reusable. A prior primal can be
reused after curvature changes, with residuals and evidence rebuilt.

These are numerical curvature selections, followed by the existing node PSD
validation and CCD optimality/gap checks. Rank uncertainty or infeasible
curvature is a failure, not a fallback to an invented valid bound. No new
rigorous certificate is produced. The
[partition continuation adapter](linear/partitioncontinuation.md#optional-node-radial-refinement)
reuses this selector through `options.refinement`, fixing curvature along delta
and reselecting only for a new node. Outer MaxMin and legacy unpartitioned
continuation adapters do not use this option.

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

## Optional execution without a feature Gram

Set `DirectQWeightedBCRRegressor::Param::avoidGram=true` for direct/canonical
CCD, including `PartitionedCurvatureSolver`. Set `BBOptions::avoidGram=true`
for supported CCD branch-and-bound policies. Both default to false. Existing
BCR, fixed-weight WBCR, Lasso and Elastic Net sweeps already use residuals and
design products; they do not need a new flag for their coordinate kernels.

```cpp
DirectQWeightedBCRRegressor<double>::Param param;
param.beta = 0.7;
param.delta = 0.6;
param.q = Vector<double>::Zero(A.cols());
param.avoidGram = true;
auto point = DirectQWeightedBCRRegressor<double>(param).solve(A, b);
```

This option avoids the feature matrix Q=A^T*A in CCD domain validation,
selected-node reduction, and optional ridge/eta refinement. Products remain
`Q*x=A^T*(A*x)` and quadratic forms use `||A*x||^2`. The existing
`ATAPlusBetaIMatrix` is the borrowed Eigen operator used by PCG. Reduced nodes
provide `applyHessian(y)` and `quadraticForm(y)` for their ridge Hessian.

In product mode, node reduction factors the sample system
`S=beta*I+A_F*A_F^T=L*L^T`. Its compatibility data are
`T=sqrt(beta)*L^{-1}*A_U` and `t=sqrt(beta)*L^{-1}*b`; triangular solves are
used instead of inverses. Selected coefficients are recovered as
`(L^{-1}*A_F)^T*(t-T*y)/sqrt(beta)`. The result stores this F-by-samples
recovery map. `hessian` and `selectedCross` are empty, and `usesProducts` is
true. The original paid offset is preserved. Switching storage modes
invalidates the factorization convention; caches remain worker-local.
A failed sample assembly or factorization remains a numerical failure on
subsequent cache hits; an older factor cannot be used to produce a transformed
model or a lower estimate.

`ProductCurvatureValidator` and `ProductKappaValidator` use sample-space
inertia, including singular boundaries. For D=diag(beta-kappa), zero entries
of D are eliminated by rank-aware QR of their design columns. Its relative
rank threshold is `10*epsilon*min(samples,zero-columns)`, so a large feature
count alone cannot discard every pivot in a wide float design. If B denotes
the remaining columns projected off that range, and p counts negative entries
of D, the condition is `lambda_p(I+B*D^{-1}*B^T)<=0` (ascending eigenvalues).
If p exceeds the remaining sample dimension, the model is infeasible. The
sample matrix is equilibrated by a positive diagonal congruence before its
inertia is measured. No power-iteration underestimate is used to accept PSD.
The scalar spectrum here is not the spectrum of the feature Hessian:
`validation.usesSampleInertia=true`, `minimumEigenvalue=NaN`, and `tolerance`
refers to the equilibrated sample matrix. These are numerical checks and do
not produce certificates. Unresolved arithmetic keeps an indeterminate
status, rather than falling back silently to a dense feature Gram.

`computeRidgeCurvature(A,beta,withIntercept,avoidGram)` uses thin SVD when
requested. `computeRidgeCMax(A,eta,beta,withIntercept,avoidGram)` then locates
the radial boundary by sample-space inertia bisection. These methods avoid a
feature inverse or feature Gram, at the cost of repeated small eigensolves.
`largestGramEigenvalue(A,true)` uses `sigma_max(A)^2`; it is an ordinary
floating-point estimate, distinct from `gramSpectralNormUpperBound`.

This mode still uses sample-sized dense systems and QR/SVD workspaces. It is
intended particularly for wide designs; the default dense path may be faster
for tall, narrow problems. Required centering and owned prepared-worker data
are retained for safe lifetimes and parallel starts. Evaluation reuses its
gradient product and avoids full design/target copies when centering is not
needed; all-zero-curvature PCG also borrows the complete design instead of
gathering it again. Projected refinement scales q directly without a temporary
scaled vector. No unsafe references to temporary Eigen expressions are kept.

Existing outer MaxMin and legacy continuation configurations reject an enabled
BB option. The [partition-path bound adapter](linear/partitioncontinuation.md)
also supports product preprocessing; its active regime factors remain dense.
The existing outer algorithms are unchanged. Custom C++ bound/reducer policies
must declare `supportsAvoidGram` before the engine accepts this mode.

### Omit only the reduced Hessian

Set `BBOptions::avoidHessian=true` to omit the reduced Schur Hessian for CCD
bounds independently of `avoidGram`. The default is false. In this mode,
`BBReducedNode::hessian` is empty; `applyHessian(y)` and `quadraticForm(y)`
remain available through design products:

```text
H*y = T^T*(T*y) + beta*y
y^T*H*y = ||T*y||^2 + beta*||y||^2
```

Selected-variable elimination still uses its dense selected ridge system and
`selectedCross`; `usesProducts` remains false unless `avoidGram` is enabled.
Changing only `avoidHessian` reuses compatible selected factorizations.
Curvature validation and geometry may still form feature matrices: use
`avoidGram=true` for their sample-space alternatives. That broader option
already omits the reduced Hessian even when `avoidHessian=false`.

CCD bounds and the new partition-path adapter support these switches; existing
outer MaxMin and legacy continuation policies reject them. The partition-path
adapter still uses dense active regime factors. Custom bound/reducer policies must declare
`supportsAvoidHessian` to accept the independent omission option.

## Python

All scalar APIs use `f`/`d`. Direct-q now accepts `states=` just like BCR and
weighted CCD. `CoordinatePartition(columns, states=None)` exposes owned maps.
`solvePartitionedCurvaturef/d` accepts existing direct-q parameters and an
execution enum; `solvePartitionedOTRf/d` accepts existing OTR options. These
functions use call-local workspaces, copy inputs before releasing the GIL and
return independent result arrays. C++ callers can retain a worker-local
workspace for cross-node factorization reuse. The Python reduction helper uses
the standard closest tie policy; custom static policies remain a C++ choice.

`CCDNodeCurvatureRefinementf/d` exposes `family`, `shrinkFraction` and
`select(reducedData,beta)` for inspecting reduced geometry. Pass it as
`refinement=` to `solvePartitionedCurvaturef/d`; inspect the optional
`result.refinement`. Its d/eta/kappa arrays follow `localToOriginal` and are
returned as independent copies. A disabled configuration retains fixed-input
behavior. `solvePartitionedOTRf/d` has no refinement option.

The tests compare all three-coordinate partitions with state-aware BCR and
small original-support enumeration, plus explicit/reduced equivalence, selected
zeros, singular domains/range conditions, child inheritance, scoped OTR evidence,
zero-ridge capability limits and Python ownership/scaling. Partition handling
adds no event recording, clocks, observer payloads or viewer synchronization.
