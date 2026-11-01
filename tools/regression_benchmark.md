# Regression benchmark protocols

`tools/benchmark_regression.py` compares native BCR, uniform-on-nonzero-d WBCR
and OTR **regression** with scikit-learn `Lasso` and `ElasticNet`. It does not
construct SPCA variants of those regressors. SPCA comparisons remain in the
[separate SPCA guide](spca_benchmark.md).

## Models and scaling

Native BCR/WBCR use the existing detailed direct-q CCD solver, with q=0 for
BCR and q=d/k for WBCR, reusing the native rank-aware projection routine.
Both start from zero. Regression OTR defaults to the existing standalone
optimized contracted vertex-hull solver (`OTROptimizerd`), with its actual
statuses and scoped gap; `--otr-policy radial` instead selects fixed radial
canonical curvature. This differs from the SPCA benchmark's fixed radial OTR.
The optimized hull is not the full matrix-admissible OTR domain. A retained
inner point is evaluated as a feasible regression candidate; it is not claimed
to be a recovered optimal envelope primal or an original sparse optimum.

Training features are centered and standardized using training statistics;
constant features use scale one. Targets are centered using the training mean.
All models fit with no further intercept. Test data uses the same transforms.
The native regression loss is **unscaled** `||A*x-b||^2`: unlike the SPCA
experiment, A is not divided by sqrt(m). Here **m is the number of samples in
the training regression**, not features or the number before splitting.

Scikit-learn [Lasso](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html)
uses `||A*x-b||^2/(2m) + alpha*||x||_1`.
[ElasticNet](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html)
uses `||A*x-b||^2/(2m) + alpha*r*||x||_1 + alpha*(1-r)*||x||^2/2`.
Multiplying by 2m gives squared-loss coefficients `2*m*alpha*r` and
`m*alpha*(1-r)`. The requested linked experiment therefore sets exactly:

```text
Lasso:       alpha = beta*delta/m
Elastic Net: alpha = beta*(1+delta)/m
             l1_ratio = delta/(1+delta)
```

Both linked references have L1 coefficient `2*beta*delta`; Elastic Net also
has ridge coefficient beta. These identities do not equate their complete
penalties to the piecewise BCR/WBCR/OTR penalties. Alpha=0 uses sklearn OLS;
l1_ratio=0 uses sklearn Ridge/SVD for the identical endpoint objective. These
choices are recorded. No Elastic Net SPCA implementation is involved.

## Free and linked experiments

The free protocol sweeps native delta independently of sklearn alpha and EN
l1_ratio. It pairs each native setting to the nearest sparsity in each sklearn
family, using only support density, never test error. The linked protocol
uses the equations above for each delta and pairs that same delta directly;
it never substitutes another parameter to obtain similar sparsity. Density
gaps remain visible in both reports.

Synthetic tall, wide and singular designs have a known sparse generating
vector and Gaussian noise. The singular fixture includes duplicated and zero
columns. The bundled diabetes dataset provides a real regression target.
A seeded 75/25 train/test split gives training sizes 240, 90, 240 and 332.
No external dataset download is required.

```sh
python -m pip install -r tools/requirements-spca.txt
python tools/benchmark_regression.py --module-dir build/python/Release \
  --protocol both --beta .01 --deltas 1 10 \
  --alphas .0001 .001 .01 --l1-ratios .5 .9 \
  --repeats 3 --warmups 1 --output build-regression-benchmark/comparison
```

The same native fit is attached to both reports because its inputs and
controls do not change between protocols. The linked copy has
`timing_shared=True`; it is not another independent timing sample. Sharing
occurs only within the same invocation and actual data/target/control tuple,
without loading external cached fits. `--protocol free` or `linked` runs just
one experiment. Dataset, seed, grid, work and tolerance flags allow larger runs.

The command above requests 180 fresh measured free-protocol fits and 48 fresh
linked-reference fits, plus 72 native records shared into the linked report.
Warmups are kept separately and excluded from medians. JSON/CSV include all
raw measurements, actual parameters and m, coefficients, model objectives,
KKT/Fenchel/scoped diagnostics, warning messages, prediction MSE and nonzeros.
Exact nonzeros and an absolute `--zero-tolerance` count are both recorded;
predictions always use unthresholded coefficients.

`original_objective_difference_native_minus_reference` compares candidate
values of `RSS + beta*||x||^2 + beta*delta^2*||x||_0` at the native delta.
It is a feasible-point diagnostic difference, **not an optimality certificate**.
Model-specific objectives are separately labeled and must not be subtracted
as if they represented the same problem. OTR's scoped numerical gap is not a
full-domain or original sparse certificate.

All sweep/outer limits and sklearn convergence warnings remain visible.
Finite points at sweep limits remain approximate candidates. An OTR solve
without a retained point gets no manufactured coefficients or prediction
score. Explicit numerical/inner failures remain in reports and make the
process exit nonzero. Equal work/tolerance settings do not imply identical
stopping accuracy across solvers.

`free/` and `linked/` each contain JSON, CSV and Markdown reports with a
complete/prefix flag. Shared source snapshots, dependency/binary hashes,
thread-pool settings, Git state and configuration are saved at the output root.
Public-fit timing includes native geometry and diagnostic work; sklearn's
independent post-fit KKT evaluation is outside its fit timing. Preprocessing,
prediction metrics and report serialization are outside timing. Peak native
memory is not measured. Results describe these implementations and settings,
not isolated numerical kernels or universally tuned best models.

## Validation

```sh
python tests/test_regression_benchmark.py
python tests/test_spca_benchmark.py
python tests/python_spca_benchmark_wbcr.py build/python/Release
```

Independent checks cover orthogonal Lasso/EN soft-threshold expectations,
OLS/ridge endpoints, preserved work-limit candidates, train-only preprocessing,
both parameter-link identities for different sample counts, and linked pairing
that cannot switch delta. The native WBCR/OTR geometry checks are reused.
These optional benchmark dependencies are not required by ordinary solver CI.

## Local run

The command above completed on Windows/MSVC Release with Python 3.15.0,
NumPy 2.5.4, SciPy 1.18.1 and scikit-learn 1.9.1, one thread in every detected
BLAS/OpenMP pool, seed 0, three repeats and one warmup. The free report has 180
fresh measured rows. The linked report has 48 fresh reference rows plus 72
shared native rows. Thus there are **228 distinct measured fits**, not 300.
The native result sharing does not introduce new independent timing evidence.

Twelve fresh OTR fits returned `InnerInconclusive`: all three repeats on wide
delta=1, singular delta=1 and 10, and diabetes delta=1. The process exited one
and retained all of them. Wide delta=10 reached the numerical contracted-hull
gap criterion; tall delta=1/10 and diabetes delta=10 exhausted the OTR outer
budget with retained points. No full-domain or original sparse certificate
was produced. Native BCR/WBCR at delta=1 also reached sweep limits on wide and
singular designs. Weak sklearn penalties likewise produced preserved warnings
and work limits. None of these statuses was relabeled as convergence.

Selected **linked** test MSEs at delta=10 (model-dependent objectives remain
separate):

| Dataset | BCR | WBCR | OTR | Lasso | Elastic Net |
|---|---:|---:|---:|---:|---:|
| Tall | .0991655 | .0902151 | .0991655 (outer limit) | .0991655 | .0991585 |
| Wide | .3525981 | .3525981 | .3525981 (numerical scoped gap) | .3525976 | .3721389 |
| Singular | .0986766 | .0900118 | unresolved | .0986766 | .0986658 (work limit) |
| Diabetes | 2897.9203 | 2897.9637 | 2897.9203 (outer limit) | 2897.9643 | 2897.8968 |

At this delta the tall BCR/WBCR support counts were 60/31; singular counts were
57/29. The linked formulas were verified on every sklearn record, and every
shared native record matched its free-protocol source exactly. Repeated
statuses and coefficients were consistent. These single-seed grids do not
establish tuned-model superiority. Actual alpha values use m=240, 90, 240 and
332 respectively; l1_ratio is 1/2 at delta=1 and 10/11 at delta=10.
