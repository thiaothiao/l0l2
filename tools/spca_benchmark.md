# Python SPCA comparisons

`benchmark_spca.py` compares the supported double-precision BCR/WBCR CCD SPCA Python
facade with scikit-learn `SparsePCA`. It runs actual public fitting calls using
fixed seeds, fresh estimators, interleaved parameter order, optional warmups,
repeated timings and controlled native thread pools. This is an empirical
comparison of different nonconvex models, not a solver-equivalence test.

The runner also accepts `--native-engine otr` for a fixed radial OTR comparison
against built-in SparsePCA. Lasso/Elastic Net comparisons and the sample-count
parameter links belong to the separate [regression benchmarks](regression_benchmark.md).

Use a Release extension, then install the optional benchmark dependencies in
the same Python environment:

```sh
python -m pip install -r tools/requirements-spca.txt
python tools/benchmark_spca.py --module-dir build/python/Release \
  --output build-spca-benchmark --repeats 3
```

The module directory above is typical for MSVC; use `build/python` with a
single-configuration generator, or omit it for an installed extension. No
dependency installation or recompilation is done by the script. The default
comparison uses a single native thread, three components, five values per
penalty, one seed, one untimed warmup per setting and three measured fits.
Increase seed coverage with `--seeds 0 1 2`. Set `--sklearn-method lars` to
compare scikit-learn's default LARS loading algorithm instead of coordinate
descent (`cd`, this benchmark's default).

The datasets are sparse-latent synthetic tall and wide designs, plus the bundled
digits and breast-cancer feature matrices from scikit-learn. No downloads or
labels are used. Each seed controls the synthetic data and a reproducible
75/25 train/test split. Feature means and standard deviations come from training
data only; constant training features use scale one. The held-out samples do
not influence hyperparameter pairing. The wide case has 90 training rows and
160 features; this is a modest scaling probe, not a large-memory stress test.

## What is comparable

### WBCR with uniform weights on nonzero projection curvatures

Pass `--native-engine wbcr` to use the existing fixed-WBCR loading solver. BCR
remains the default. For the effective training design
`A=sqrt(1/n_train)*standardized_train`, the requested construction is
`d_i=min_z ||A_i-A_-i*z||^2`, `k=count(d_i!=0)`, `w_i=1/k` on that support and
zero elsewhere, and `q_i=w_i*d_i`. The SPCA binding accepts canonical
`kappa=beta+q`; it validates that geometry through the existing native policy.

The runner reuses `LegacyCurvatureSelectord` with a positive uniform probe:
its returned `q_probe=d/n_features` supplies the native rank-aware numerical
zero policy. This avoids introducing a second projection implementation.
Zeros use the existing relative threshold `10*eps*max(A.shape)` against each
column norm. No arbitrary absolute cutoff is used to discard small positive d.
The subsequent support normalization supplies the requested weights. The full
d, weights, q, k and probe validation status are saved in measured records.
The geometry is fixed across loading columns and outer iterations.

When k=0, no simplex weights with that support exist. The runner records
`weights=None`, `degenerate_bcr=True`, q=0 and kappa=beta explicitly; this is
the BCR problem. It does not pass an invalid zero-sum simplex to the legacy
selector. In particular, a wide design whose every column is spanned by its
other columns has no WBCR improvement under this construction.

The native projection/validation preparation is repeated for each fresh fit
and included in `fit_seconds`; `curvature_seconds` and `spca_fit_seconds` are
also recorded separately. This geometry path still uses dense native
validation and does not resolve the Gram-matrix TODO.

```sh
python tools/benchmark_spca.py --module-dir build/python/Release \
  --native-engine wbcr --beta .01 --deltas 1 --alphas .3 .6 1 \
  --sklearn-method lars --repeats 1 --warmups 0 \
  --output build-spca-benchmark/wbcr-uniform-d-pilot
python tests/python_spca_benchmark_wbcr.py build/python/Release
```

The native bridge checks six analytic designs (orthogonal, coupled, duplicate
columns, wide, zero and small-positive-curvature), scaling, legacy/direct-q
coefficient equivalence, the delta=0 ridge expectation and exact q=0 BCR behavior. The
ordinary metric checks also cover weight normalization and WBCR pairing.

The beta=.01, delta=1 pilot completed 16 measured fits with no warmups and one
fit per setting. A two-fit tall-case supplement adds alpha=.5 to close the
reference sparsity gap:

```sh
python tools/benchmark_spca.py --module-dir build/python/Release \
  --native-engine wbcr --beta .01 --datasets synthetic-tall --deltas 1 \
  --alphas .5 --sklearn-method lars --repeats 1 --warmups 0 \
  --output build-spca-benchmark/wbcr-uniform-d-tall-match
```

Both sweeps exited zero, but all five native fits returned `IterationLimit`
at 200 sweeps. The BCR references below come from the previous beta=.01 run,
using identical data, delta and budgets. Errors are common held-out relative
squared reconstruction errors, not differences between solver objectives.

| Dataset | Nonzero d (k) | BCR loading nonzeros | WBCR loading nonzeros | BCR test error | WBCR test error |
|---|---:|---:|---:|---:|---:|
| Synthetic tall | 60 | 114 | 100 | 0.73723 | 0.73694 |
| Synthetic wide | 0 | 220 | 220 | 0.81808 | 0.81808 |
| Digits | 61 | 148 | 142 | 0.77804 | 0.77920 |
| Breast-cancer | 30 | 67 | 66 | 0.40426 | 0.41231 |

WBCR sparsifies the three nondegenerate cases at this delta, with mixed
reconstruction changes and no achieved native convergence within the budget.
The wide-case q is exactly zero and its recorded BCR/WBCR numerical results
agree. Maximum q values are approximately .01426, 0, .01474 and .00789 in table
order. Single-run curvature preparation took .0175, .0703, .1013 and .00515 s;
complete WBCR calls took 4.295, 71.301, 8.143 and 43.143 s respectively.
These single-run timings do not establish a speed change relative to BCR.

After the supplement, the selected LARS alphas are .5, .6, 1 and 1. Their
density gaps are .02778, .02083, .04688 and .04444, all within the configured
.05 tolerance. LARS had lower held-out error in each pair; the WBCR-minus-LARS
error gaps are +.00242, +.07276, +.00397 and +.09183. As with earlier comparisons,
these are one-seed, fixed-budget observations of different objectives. The
tall pair in the original four-dataset report remains explicitly unmatched;
its matching supplement is separate, rather than overwriting the pilot.

### Fixed radial OTR pilot

`--native-engine otr` selects the existing OTR loading facade with the native
polytope builder's radial kappa. This is a fixed admissible geometry, not an
optimized SPCA envelope. The four-dataset pilot used beta=.01, delta=1, one
measured fit per setting, no warmup, and the same 200/10000 outer/inner budgets:

```sh
python tools/benchmark_spca.py --module-dir build/python/Release \
  --native-engine otr --beta .01 --deltas 1 --alphas .3 .6 1 \
  --sklearn-method lars --repeats 1 --warmups 0 \
  --output build-spca-benchmark/otr-radial-pilot
```

| Dataset | OTR loading nonzeros | OTR test relative error | OTR status |
|---|---:|---:|---|
| Synthetic tall | 53 | .73607 | IterationLimit |
| Synthetic wide | unresolved | unresolved | InnerFailure |
| Digits | 126 | .78705 | IterationLimit |
| Breast-cancer | 71 | .35161 | IterationLimit |

The wide-case failure came from an inner loading work limit; its partial
candidate remains in JSON and is excluded from sparsity-paired comparisons.
The sweep completed 16 fits and exited one for that explicit failure. The
other OTR results are budget-limited, not convergence claims. The selected
built-in SparsePCA alpha is 1 for the three usable OTR cases; digits has an
unmatched density gap of .13021, while tall and breast-cancer have gaps .01111.
No Lasso/Elastic Net SPCA references are included. Those comparisons use the
separate regression benchmark.

### Shared metrics and interpretation

- Both methods receive the same standardized float64 arrays. Native input is
  raw data with `loss_scale=1/n_train`, `center=False`; native beta defaults to
  0.01. scikit-learn internally centers its input. This has only roundoff effect
  after training centering. Initializations and stopping rules remain native.
- BCR's `delta` and scikit-learn's L1 `alpha` are swept independently. There is
  no asserted parameter conversion. Their native objectives are recorded with
  separate names and must not be subtracted as an optimality gap.
- The common reconstruction is `X @ Z @ Z.T`, where Z is an SVD orthonormal
  basis of the **raw loading span**, with machine-precision rank tolerance.
  Reported relative error is squared Frobenius residual divided by data energy;
  span variance fraction is one minus that error. Test data uses training
  centering/scaling and the learned loading basis. This uses optimal unpenalized
  scores for each basis, rather than either library's native reconstruction.
  In particular it does not call scikit-learn's ridge-based `transform`.
- Sparsity counts unit-column entries above `--zero-tolerance` (default 1e-8)
  and separately records exact nonzeros, per-column support sizes and zero
  components. Thresholding never changes loadings used for reconstruction.
  Component signs, scales and order do not change these comparisons.
- All sweep results are retained. Nearest-density pairs use only sparsity,
  with an absolute density gap of at most `--match-tolerance` (default .05).
  A parameter may pair more than once; larger gaps are explicitly unmatched.
  Increase the grids if sparse regions do not overlap. This is a descriptive
  frontier comparison, not held-out selection of a winning hyperparameter.
- PCA's training-derived subspace supplies an unpenalized reference. Its test
  error is a reference, not a bound on all possible held-out errors.

Wall time covers the fit call, including Python/native conversions, solver
preparation, initialization and native diagnostics. Import, estimator
construction, shared preprocessing and common quality evaluation are outside
timing. Neither algorithm shares preparation between penalty settings. Timings
therefore describe the current Python APIs, including native Gram construction;
they do not isolate optimization kernels. `--threads` controls threadpoolctl,
native component workers and scikit-learn `n_jobs`. Multiworker comparisons may
have different nested threading behavior; the single-thread baseline is the
default. CPU scheduling and thermal effects remain measurement limitations.

`results.json` records the command configuration, dependency versions, platform,
loaded extension path/hash, benchmark hash, Git revision/dirty state, active
thread pools, raw repeats, diagnostics, PCA references and sparsity pairs.
The exact runner is copied to `benchmark_source.py`, and warmup records are
stored separately from measured fits. The `complete` flag distinguishes a
finished sweep from a saved prefix; explicit solver failures can still occur
in a complete sweep.
`runs.csv` contains raw measured records, and `report.md` gives tables. Generated
reports belong under ignored build directories. Results are saved after each
measured fit; fitting exceptions and explicit native failure statuses remain
in reports and cause a nonzero exit. Iteration limits and stagnation remain
visible as approximate results, eligible for descriptive sparsity pairing;
they do not establish convergence or global optimality. scikit-learn
`tolerance_stop` means its dictionary-learning stopping rule ended before the
iteration cap. It is not a BCR stationarity check.

## Validation

```sh
python tests/test_spca_benchmark.py
python tools/benchmark_spca.py --module-dir build/python/Release \
  --datasets synthetic-tall --deltas .4 --alphas 2 \
  --warmups 0 --repeats 1 --output build-spca-benchmark/smoke
```

Unit checks use independent axis-projection expectations, zero/rank-deficient
loadings, scale/sign invariance, training-only preprocessing and sparsity-only
pairing. The optional benchmark dependencies are not required by normal library
builds or the native/Python solver test suite. See the actual JSON for measured
versions and status limitations; no CI benchmark success is implied.

Reference API: [scikit-learn SparsePCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.SparsePCA.html).

## Requested setting: beta=0.01

The benchmark default is now beta=0.01. Solver tolerances, work caps, sample
splits, seeds and loss scaling remain as described above. The lower beta also
changes BCR's sparsity penalty at fixed delta; sparsity must be measured again.
The new runs preserve the previous results in separate output directories:

```sh
python tools/benchmark_spca.py --module-dir build/python/Release \
  --beta .01 --deltas .15 .4 1 --alphas .5 1 2 5 --sklearn-method cd \
  --repeats 3 --warmups 1 --output build-spca-benchmark/beta-001-cd
python tools/benchmark_spca.py --module-dir build/python/Release \
  --beta .01 --deltas 1 --alphas .1 .3 .5 .6 .7 1 2 3 5 7 --sklearn-method lars \
  --repeats 3 --warmups 1 --output build-spca-benchmark/beta-001-lars
```

The LARS grid includes weaker L1 penalties to cover the denser native loadings.
Pairing still uses only observed density, never held-out reconstruction error.

The CD rerun completed all 84 measured fits and exited **1**: six native fits
returned `InnerFailure`, all three repetitions at delta=.15 and .4 on the wide
case. All loading columns hit their inner work limit on the first sweep for
those settings. The remaining 30 native fits returned `IterationLimit`; none
met the native convergence criteria within the unchanged 200-sweep budget.
The scikit-learn CD breast-cancer setting alpha=.5 also reached its cap in all
three repetitions. These outcomes remain in the saved reports.

The LARS rerun completed 132 measured fits and exited **0**, with no explicit
fit failures. All 12 native fits nevertheless returned `IterationLimit`;
exit zero does not imply native convergence. LARS reached its own cap at
alpha=.1 on the tall case and at alpha=.1, .3 and .5 on breast-cancer.

Selected LARS pairs at native delta=1, using the configured .05 absolute
density tolerance (the support counts are close, not identical):

| Dataset | sklearn alpha | BCR / sklearn nonzeros | BCR median seconds | sklearn median seconds | Test error gap (BCR minus sklearn) |
|---|---:|---:|---:|---:|---:|
| Synthetic tall | .3 | 114 / 122 | 4.334 | 1.197 | +0.00113 |
| Synthetic wide | .6 | 220 / 230 | 71.564 | 1.022 | +0.07276 |
| Digits | 1 | 148 / 151 | 8.646 | 0.906 | +0.00281 |
| Breast-cancer | 1 | 67 / 70 | 42.810 | 0.801 | +0.08378 |

Positive gaps mean higher held-out relative squared reconstruction error for
BCR. These are measurements at the fixed budgets, not converged-optimum or
equal-objective comparisons. The smaller beta produces substantially denser
loadings at the same delta. All four pairs meet the density tolerance; none
establishes a result beyond this seed, grid and implementation.

Both reruns were audited for complete JSON/CSV row counts, explicit beta=.01,
matching saved runner hashes and single-thread native pools. Repeated statuses,
support counts and reconstruction errors agreed for each setting. The six
native failures all reported first-sweep `WorkLimit` on all loading columns.

## Previous measurements: beta=0.1, 2026-11-01

The existing MSVC Release extension was measured on Windows 11 using Python
3.15.0, NumPy 2.5.4, SciPy 1.18.1 and scikit-learn 1.9.1. All four detected
BLAS/OpenMP pools reported one thread. Each setting used one warmup and three
measured fits, seed 0, three components, beta 0.1, outer cap 200, outer relative
tolerance 1e-6, loading tolerance 1e-9 and block tolerance 1e-5. These commands
produced 84 measured CD-comparison fits and 96 measured LARS-comparison fits:

```sh
python tools/benchmark_spca.py --module-dir build/python/Release \
  --beta .1 --deltas .15 .4 1 --alphas .5 1 2 5 --sklearn-method cd \
  --repeats 3 --warmups 1 --output build-spca-benchmark/comparison
python tools/benchmark_spca.py --module-dir build/python/Release \
  --beta .1 --deltas 1 --alphas .5 1 2 3 4 5 7 --sklearn-method lars \
  --repeats 3 --warmups 1 --output build-spca-benchmark/lars
```

Both runs completed their sweeps and exited **1** to report the native
breast-cancer failure described below. This is a reported benchmark outcome,
not a passing solver result. The CD report was produced before source-copy,
warmup-record and incremental-save support was added; its exact source has
also been preserved alongside its results. Source hashes match those copies.

Selected sparsity pairs from the LARS comparison, all at native delta=1:

| Dataset (training shape) | sklearn alpha | BCR / sklearn nonzeros | BCR median seconds | sklearn median seconds | BCR / sklearn test relative error |
|---|---:|---:|---:|---:|---:|
| Synthetic tall (240 x 60) | 3 | 19 / 19 | 0.932 | 0.085 | 0.7349 / 0.7308 |
| Synthetic wide (90 x 160) | 3 | 54 / 53 | 14.807 | 0.113 | 0.7929 / 0.7317 |
| Digits (1348 x 64) | 7 | 68 / 68 | 2.226 | 0.155 | 0.8218 / 0.7997 |

BCR returned `Converged` for these settings; scikit-learn returned
`tolerance_stop` under its own criterion. scikit-learn was faster and had lower
held-out error for these three pairs. The synthetic wide gap is substantial;
the observation does not identify its cause or establish a result for other
seeds, regularization settings or models. Native measured fit ranges were
0.797-0.933 s, 14.666-15.043 s and 2.188-2.236 s respectively; full raw repeats
and scikit-learn ranges are in the JSON/CSV reports.

On breast-cancer (427 x 30 training), delta=1 reproducibly returned
`InnerFailure` after 93 sweeps in both runs: the first loading column reported
`WorkLimit`, one loading was rejected and the final loading residual was
approximately 0.00607. That setting is excluded from sparsity-paired timing
comparisons. Lower native deltas .15 and .4 reached the outer iteration cap;
scikit-learn alpha .5 also reached its cap. For the CD pair at native delta=.15
and sklearn alpha=1, both had 70 nonzeros, with median times 3.062 s / 0.205 s
and a native-minus-sklearn test error gap of +0.00880. The native result remains
an iteration-limited approximation.

At delta=1 the synthetic CD runs spent over 99% of native fit time in the
reported loading phase. Initial backend setup alone does not explain the
observed slowdown; profiling inside loading solves is still needed. Peak native
memory was not instrumented, and these runs do not resolve the deferred
Gram-matrix memory TODO. No solver code or tolerances were changed to improve
the measured outcomes. Seven independent benchmark unit checks and all three
existing SPCA CTest checks passed locally; no remote CI result is claimed.
