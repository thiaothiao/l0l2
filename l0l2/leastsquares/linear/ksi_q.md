# Direct-q WBCRKSI migration

The new fixed-model input is `q >= 0` satisfying
`A.transpose()*A - diag(q) >= 0`. It has **no sum constraint**. The existing
`WBCRKSI` and `WeightedBCRRegressor` weight APIs remain available as legacy
adapters; neither the new path engine nor the CCD sweep reconstructs weights
from q or normalizes q.

```cpp
#include <l0l2/core.hpp>
using namespace l0l2::linearmodel::leastsquares;

WBCRKSIQ<double>::Param options;
options.relocation = PathRelocation::Exhaustive;
auto path = WBCRKSIQ<double>(options, WBCRKSIQModel<double>{q}).fit(A, b);
auto point = path.solutionAt(0.5);
auto curvePoint = path.evaluateXi(0.5);

DirectQWeightedBCRRegressor<double>::Param ccdOptions;
ccdOptions.q = q;
ccdOptions.delta = 0.5;
auto ccd = WeightedBCRRegressor<double>::fromCurvature(ccdOptions);
auto result = ccd.solve(A, b); // detailed status, KKT, values and evidence
auto solution = ccd.fit(A, b); // existing Solution-style point API
```

The path aliases share the existing coefficient-driven BCRNEW engine, including
both starts/stopping modes, rank-aware singular solves, dictionary updates,
backtracking, exhaustive/parallel search, relocation, target stopping, endpoint
plateaus and xi queries. `q=0` is BCRKSI. With an intercept, admissibility and
coefficient geometry use the centered design. `extraRidge` is fixed for a run
and does not enter the construction coefficients `kappa=beta+q`,
`a=sqrt(beta*kappa)`, `h=sqrt(beta/kappa)`.

## Domain validation and model identity

`DenseCurvatureValidator` uses a self-adjoint eigensolver, accepting singular
PSD boundaries without relying on unpivoted LLT. Diagnostics distinguish
`FeasibleWithinTolerance`, `Infeasible`, and `Indeterminate`; they retain the
smallest residual eigenvalue and the dimension/scale-dependent tolerance.
Negative q components are rejected. No matrix entries or eigenvalues are
clipped, and an infeasible vector is never silently repaired.

For example, `A=I_2, q=(1,1)` is valid, although legacy weights would sum to two.
For `Q=[[1,.5],[.5,1]]`, `q=(.75,.75)` is invalid despite satisfying individual
projection bounds: the residual has eigenvalue `-.25`.

Numerical PSD acceptance is not an exact certificate. Only the zero-q Gram
construction is intrinsically identified as mathematically PSD by the built-in
validator. `CurvatureValidator` allows an external certified validator to be
injected. Dense Gram/eigenvalue setup is an explicit cost of this implementation.

The returned coefficients retain the actual q, domain diagnostics, a q/beta
fingerprint, and a design/target identity. Path and CCD `modelVersion` also
includes extra ridge. These are noncryptographic numerical identities, not
portable serialization or adversarial integrity hashes. Every fit prepares a
fresh fixed model; no path combines segments from different q vectors.
CCD accepts a previous detailed result as a warm start only when model and
data identities match, and always recomputes residuals and global KKT checks.

## CCD policies and numerical behavior

`DirectQWeightedBCRRegressor<Scalar,Tie,ScalarSolver,Cache,Stop,Validator>`
constrains its static policies with concepts. Supplied ties are
`ClosestCurvatureTie` (default), `ZeroCurvatureTie`, `ThresholdCurvatureTie`,
and `MidpointCurvatureTie`. They select scalar minimizers on an exactly flat
interval, not a globally sparsest or relative-interior full-model minimizer.
An already KKT-converged initial point need not perform a tie-changing sweep.
Legacy weighted CCD keeps its zero-preferring convention.

The scalar solver uses the exact positive-curvature/flat/ridge formulas.
Tiny positive curvature is not silently made flat. Extended-precision candidate
comparison covers near-zero curvature and rounding safeguards, retaining the
old coordinate as a candidate. `safeguards` records those fallback uses.
Sequential residual updates use the latest cyclic values; parallel strategy
runs independent zero/ridge initializations rather than racing coordinate writes.
Residual drift is periodically checked against fresh products.

Termination uses global absolute/relative KKT accuracy and a near-zero Fenchel-gap
safeguard, with separate
`Converged`, `SweepLimit`, `Stagnated`, and `NumericalFailure` outcomes.
Small objective decrease alone never proves convergence. `recordHistory=true`
retains the objective sequence for diagnostics. The legacy parameters
`maximumNumberOfIterations` and `tolerance` map to the new sweep cap and KKT
tolerances; ridge initialization is a direct solve, so its historical iterative
inner controls are not used by the new weighted sweep.

## Objectives, gaps and original-problem bounds

`evaluateCurvature` is the shared objective/KKT/Fenchel/contact implementation.
Detailed CCD results and path endpoint evaluations store:

- relaxation primal, unperturbed and perturbed original objectives;
- stable contact gap `sum_(x_i != 0) max(sqrt(rho)-sqrt(kappa_i)*abs(x_i),0)^2`;
- numerical and exact-zero-branch KKT residuals, including the numerical branch
  tolerance and approximately-zero count;
- numerical Fenchel gap and dual estimate, kept separate from
  `certifiedLowerBound` (empty for built-in floating-point solves).

**Original support always uses exact floating-point nonzeros.** A near-zero
coordinate may satisfy the explicitly reported numerical KKT convention while
still incurring an L0 cost and contact gap. Set `branchTolerance=0` in
`evaluateCurvature` to request exact branch classification. Numerical convergence
does not establish exact minimization or a rigorous original lower bound.

`refitCurvatureSupport` refits discovered supports with the **original beta**,
forming affine upper candidates `constant + rho*cardinality`. Its optional
support threshold is explicit, and its objective rounding is labeled numerical.
`summarizeCurvatureBounds` separates primal, lower, upper and gap estimates.
A positive-extra-ridge dual estimate is never used by default as an unperturbed
original lower bound. External lower certificates must match beta/rho and the
unperturbed target. The built-in upper evaluation has no rigorous outward-rounding
proof, so the resulting numerical gap is not labeled rigorously certified.

`CurvatureLowerCurve` builds the upper hull/least concave majorant in
**rho=beta*delta^2**, merging duplicates by maximum and retaining source evidence.
It rejects uncertified or perturbed-target source samples and never extrapolates
outside the sampled interval. Default interpolation is an extended-precision
**numerical estimate**, even with certified endpoints; it is not falsely promoted
to a rigorously rounded bound. An external conservative interpolation backend
can implement `CurvatureLowerInterpolation` when rigorous interpolation is needed.

## Coordinate descent structure

The direct-q point solver follows the same implementation/regressor structure
as `BCRRegressor`: `DirectQWeightedBCRRegressor<Scalar, ...>` is an alias of
`GenericCyclicCoordinateDescent<DirectQWeightedBCRImplementation<Scalar, ...>>`.
`Implementation`, `Param`, `Result` and `Status` remain accessible through the
regressor. Existing policy constructor arguments, `solve(A,b,warm,initial)`
and const `fit(A,b)` remain supported, including the Python interfaces.

The shared CCD details prepare model geometry once per solve and select zero,
ridge or independent parallel starts. Each direct-q worker owns its residual
cache and retains its KKT stopping, history, refresh and scalar-safeguard
diagnostics. The coordinate traversal is shared with the original BCR, weighted
BCR, Lasso and Elastic Net engines. Coordinate restrictions remain a capability
of the BCR implementation, not the direct-q point API. All families now use
the [same detailed engine contract](../cycliccoordinatedescent/README.md).

## Independent curvature selection

`FixedCurvatureSelector`, `LegacyCurvatureSelector`, and
`OrthogonalCurvatureSelector` return actual validated vectors. The orthogonal
selector checks stored Gram off-diagonal zeros before choosing `q=diag(Q)`;
approximate orthogonality is not advertised as an exact certificate.

`ProjectedCurvatureSelector` is a separate bounded outer algorithm. It uses
the pointwise q derivative and an injected `CurvatureProjector`, revalidating
every returned vector and creating fresh inner model state. It enforces inner
KKT accuracy and retains numerical dual estimates separately from certified
lower bounds. Approximate CCD does not justify exact-supergradient convergence
or a certified outer optimum; result flags explicitly remain false.

The default `NoCurvatureProjector` returns `Unsupported`. **A general coupled
matrix-domain SDP projector is not bundled**, and no dependency is required for
fixed-q solving. `OrthogonalCurvatureProjector` supplies the mathematically
valid box projection only after checking a diagonal stored Gram matrix. It
explicitly rejects coupled designs; clipping and simplex projection are not
substitutes for a general matrix-domain projection.
