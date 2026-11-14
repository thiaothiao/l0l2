# SPCA with BCR, WBCR and OTR relaxations

The public API is `l0l2/pca/relaxations.hpp`, also included by `l0l2/core.hpp`.
One `SPCA` regression–Procrustes loop serves fixed BCR/WBCR/OTR models and
independent-column optimized envelopes. L0L2 and Elastic Net engines are outside
this API. The supplied old `pca/solver.hpp` remains an inactive archival adapter
to an absent legacy solver; it is neither included by this entry point nor used
by the demo, and is excluded from generated relaxation API documentation.

```cpp
using namespace l0l2::linearmodel;
SPCAOptions<double> options;
options.components = 3;
options.beta = 0.1;
options.delta = 0.5;
options.workers = 2;
options.normalizedDisplay = true;
auto result = SPCA<double>{}.fit(SPCARawData<double>{X, 1.0, true}, options);
```

Input semantics are explicit:

| Tag | Effective geometry | Centering |
| --- | --- | --- |
| `SPCARawData{X, scale, center}` | `scale * centeredX.transpose() * centeredX` | Once, if requested; means returned |
| `SPCAGramData{Q, scale}` | `scale * Q` | None; symmetry/PSD validation and a factorization |
| `SPCAFactorData{C, scale}` | `scale * C.transpose() * C` | None |

Gram input is factored as `C.transpose()*C=Q`; the loading target is `C*u`.
Regressing on Q as a design would square the intended geometry and is not used.
The PSD policy rejects material asymmetry/negative eigenvalues. By default it
symmetrizes/clips tolerance-level errors and reports `gramRepairNorm`; repair can
be disabled. Loss scaling does not silently rescale beta or the support penalty.
Prepared backends must remain immutable for the duration of a solve.

Initialization uses leading eigenvectors of effective Q with deterministic
signs. It supports `1 <= components <= n`, including null-space directions for
wide/rank-deficient data. Supplied orthonormal `initialU` and raw `initialB` are
also supported. Ties can give different legitimate eigenspace bases on different
numerical backends. Sparse B is never rotated for subspace alignment.

The fixed model defaults to BCR (`kappa=beta*ones`). Set
`solver.loading.kappa` to an n-by-1 vector or n-by-k matrix for common or distinct
per-column curvature. `requireWBCR=true` enforces kappa >= beta; general OTR
allows kappa >= 0 subject to `Q+beta*I-diag(kappa)` being PSD. Feasibility is
cached for each distinct fixed curvature. CCD uses persistent component-local
regressors, previous raw loadings as explicit primal-only seeds, and fresh
target-dependent residuals/identities/certificates. No component intercept is
fitted. `SPCAFixedLoading<double, leastsquares::OTRPathMinimizer<double>>` selects
continuation; its exact-zero-curvature limitation at positive delta is returned
as `UnsupportedBoundary`, with the old loading retained.

`SPCAEnvelopeLoading` invokes the existing optimized-curvature controller over a
fixed contracted OTR vertex hull. Set `wbcrOnly=true` and optionally supply
`wbcrQVertices` to use the hull of BCR and validated shifted WBCR vertices.
These are finite-polytope envelope models, not full matrix-domain optimizers.
Geometry is shared immutably, but each component independently optimizes its
curvature and owns its controller/inner workspace. A single curvature shared
across all loadings defines a different coupled model and is not supplied.
Contraction is fixed for a run; target-dependent contraction budgets and model
enrichment within a run are rejected.

The best saddle lower-bound point is not automatically an envelope primal
solution. Default recovery independently bounds the pointwise envelope using
curvature ascent and a concavity/support-gap upper estimate, then compares its
upper value with the achieved saddle lower estimate. An unresolved gap returns
`UnsupportedRecovery`. This conservative first version does not implement
weighted averaging/bundle primal recovery. Recovery, inner minimization and the
complete saddle controller are separate static policies. An alternative saddle
adapter receives the fixed domain through `configure(domain, backend)`; its
returned domain/target provenance must match. Other envelope domains/backends
can implement the general `LoadingSolver` interface without changing the loop.

All loading updates pass fixed-model/current-target identity checks and a
numerical upper-new versus lower-old acceptance test. Failed, incomplete,
unsupported or increasing updates retain the previous loading and report an
explicit status. The Procrustes step forms QB once and computes thin SVD;
`SPCAPolarUpdate` supplies an alternative Gram-eigen polar/completion policy.
SVD rank uses the configured relative tolerance; polar rank also includes a
roundoff floor from forming the small Gram matrix. All-zero QB preserves the
previous U. Rank deficiency is recorded per sweep, and zero B columns remain
valid without normalization or hidden reinitialization.

The exact outer budget counts completed loading/Procrustes sweeps. Zero returns
the supplied/initialized variables and their objective, without a loading
solve. Stopping uses objective change, fresh loading KKT/block residuals,
Procrustes tangent/skew residual and orthogonality. Stagnation, iteration limit,
inner failure and unsupported recovery/boundary are distinct. Component jobs
freeze U, materialize targets, own separate solver state and are all collected
before updating U. The default executor supports serial or bounded parallel
execution in submission order; inner parallel starts are disabled.

`B` and `U` are the actual raw optimization variables. `displayLoadings`, when
requested, is a separate normalized view with explicit zero flags and never
feeds back into optimization. `scaledScores` is effective-design times raw B;
for Gram/factor inputs these are factor-space coordinates, not observed sample
scores. `spanVariance=trace(Z.transpose()*Q*Z)` uses an SVD basis for span(B)
with the declared rank tolerance. It is not a sum of independent component
variances. Reconstruction loss and the original sparse objective are separate
diagnostics; only the chosen relaxed/envelope objective is accepted for descent.
Regression target constants are included when assembling that outer objective.

All built-in acceptance, PSD and saddle-gap assessments are numerical.
Convex loading convergence is not global SPCA optimality; `globallyOptimal` and
`rigorous` remain false. No universal iterate-convergence or rate claim is made.
Full SDP domains, shared-curvature coupled envelopes, rigorous interval
certificates and general primal-recovery methods remain external extensions.
The Gram backend currently uses a dense eigendecomposition/factor rather than
a direct quadratic minimization backend.

## Python

The optional [Python benchmark](../../tools/spca_benchmark.md) compares BCR/WBCR CCD
with scikit-learn SparsePCA using separate penalty sweeps and shared
reconstruction/sparsity metrics, retaining stopping statuses and failures.

`l0l2.linearmodel` exposes `SPCAf`/`SPCAd`, `SPCAOptionsf`/`SPCAOptionsd`,
`SPCAPSDPolicyf`/`SPCAPSDPolicyd` and `SPCASaddleOptionsf`/`SPCASaddleOptionsd`.
All C++ outer controls, supplied initial U/B, fixed canonical curvature and
optional WBCR hull vertices can be configured. Engine, inner and orthogonal
choices use `SPCAEngine`, `SPCAInnerSolver` and `SPCAOrthogonalMethod` enums.

```python
from l0l2 import linearmodel as lm

options = lm.SPCAOptionsd(beta=0.1, delta=0.5, components=3,
                          maximumIterations=200, workers=2,
                          normalizedDisplay=True)
solver = lm.SPCAd(options, engine=lm.SPCAEngine.BCR)
result = solver.fit_raw(X, loss_scale=1.0, center=True)
print(result.status, result.objectiveUpper, result.supports)
B, U = result.B, result.U       # raw optimization variables
display = result.displayLoadings  # separate optional view
```

Use `fit_gram(Q, loss_scale=...)` for supplied Gram/covariance input and
`fit_factor(C, loss_scale=...)` for a supplied factor. These methods do not
center their input. `kappa=` selects fixed WBCR/OTR curvature; it is not direct q
or legacy simplex weights. For envelopes select `WBCREnvelope`/`OTREnvelope`,
optionally pass `wbcrQVertices=`, and configure `envelopeOptions=`. The default
fixed WBCR/OTR curvature is the admissible BCR point if no kappa is supplied.
For the prepared OTR radial atom, `envelopeOptions.spectralMethod =
OTRSpectralMethod.GramIteration` selects the [rescaled Gram upper estimate](../leastsquares/otr.md),
with `gramIterations=8` by default. Preparation fixes this geometry; changing
spectral controls invalidates an existing native component workspace.
`inner=SPCAInnerSolver.Continuation` and
`orthogonal=SPCAOrthogonalMethod.Polar` select the alternative C++ strategies.
Unsupported boundary/recovery statuses are preserved in Python.

Options and solver configuration are owned copies; changing the original
options after construction does not change the solver. Its `options` property
can be changed explicitly between fits. Each fit copies its input matrix and
current configuration before releasing the GIL, then joins all component jobs
before returning. Returned result fields are read-only, with independent
NumPy copies for matrices/vectors so edits cannot invalidate stored metrics.
Per-column statuses, scoped bounds, saddle gaps, history, means, score-space
metadata and timing/work counters are exposed. Optional display loadings and
absent inner lower estimates become `None`.

Single-precision classes retain the C++ defaults; for float32 problems use
precision-appropriate tolerances, for example `innerTolerance=1e-5`,
`blockTolerance=1e-4`, `acceptanceTolerance=1e-5`,
`orthogonalityTolerance=1e-4`, and `psdPolicy=SPCAPSDPolicyf(1e-5, True)`.
Registration and scalar configuration do not require NumPy to be importable;
matrix fitting does. Python tests compare both precisions and the supported
strategy choices against ridge/reference results and explicit incomplete cases.

Build the `spca` example and select `bcr`, `wbcr`, `otr`, `bcr-path`,
`wbcr-path`, `otr-path`, `wbcr-envelope` or `otr-envelope`. It reports raw
objectives, supports, block residuals, span metrics and setup/solve timings.
The small Pitprops fixture is copied from the supplied `simucovariance.hpp`;
its original scientific provenance has not been verified. It is used for
deterministic implementation smoke tests, not published benchmark claims.
The large unrelated embedded datasets are not included by the new demo/tests.
