# Production example in Python

`main.py` mirrors the active entry point of `main.cpp`: four fixed-curvature
paths and an Elastic Net path with betaPrime=beta on a noiseless Gaussian
regression problem (5 samples, 10 features,
seed 184, with the first 4 coefficients potentially nonzero). It uses the
existing `l0l2.linearmodel` bindings. NumPy and C++ normal generators produce
different samples; this preserves the simulation design rather than bitwise
identical data.

Install the Python extension, NumPy and Matplotlib. From the repository root,
using a locally built extension:

```powershell
python -m pip install numpy matplotlib
python examples/production/main.py 0.001 1.0 0.01 --module-dir build/python/Release
```

Positional arguments are `[beta] [delta] [shrink]`, with defaults `0.001`, `1.0`
and `0.01` (the actual C++ delta initializer). Beta must be positive, delta
nonnegative and shrink in `[0,1)`, all finite and representable. Delta is used
only by the optional point-relaxation comparison; full paths always use `-1`
internally. `--help` lists further controls, including sample/feature counts,
seed, float32/float64, zero/ridge traversal and intercept fitting.

Save a headless PNG, PDF or SVG:

```powershell
python examples/production/main.py --module-dir build/python/Release --no-show --save build/production-losses.png
```

The figure contains two plots against actual coefficient cardinality: raw
squared-residual loss on the left, and that loss plus `beta*||x||^2` on the
right. The intercept is used in the residual and is never penalized. Both
plots appear in the same saved PNG, PDF or SVG.

For each solver and cardinality in the raw-loss plot, Matplotlib
`errorbar` places a marker at `group.minimum.loss` with an asymmetric error bar
extending upward to `group.maximum.loss` and zero downward error. Caps mark
both bounds. Markers are unconnected: no straight lines join cardinalities.
These are loss ranges on the computed path, not
statistical confidence intervals. Open-end infima/suprema are included even
when no solution attains the bound. Missing cardinalities are left as gaps.
Partial paths are reported with their status, warned about, and labelled
`(partial)`; their error bars cover only stored solutions.

The regularized plot uses the native `minimumRegularized` and
`maximumRegularized` records with the same unconnected markers and capped
error segments. Its extrema are computed independently over every stored affine
cardinality slice: endpoints provide the maximum bounds, and an interior
stationary point is also checked for the minimum. This uses design products,
without forming a feature Gram or refitting. Adding a ridge term to the
raw-loss extremizers would generally give different bounds. Cached constant
tails and open endpoint limits retain the same coverage as the raw summaries.

The five models match C++:

| Name | Fixed parameters |
| --- | --- |
| BCRPath | beta |
| simplexBCRPath | beta + d/n |
| qBCRPath | beta + (1-shrink) c_d,max d |
| kappaBCRPath | (1-shrink) c_eta,max eta |
| ElasticNetPath | betaPrime = beta; varying gamma >= 0 |

The first four rows specify total curvature kappa and vary delta. Elastic Net
uses the same beta as the other solvers, without applying curvature shrink;
its objective is `||A*x+intercept-y||^2 + beta*||x||^2 + gamma*||x||_1`.
The comparison is against cardinality and raw loss, without equating gamma to
delta. Shared threshold fields in its cardinality summaries contain gamma.

Curvatures and radial multipliers use the native helpers, with centered
geometry for intercept fits. Ridge preprocessing opts into `avoidGram=True`;
the continuation engine still uses its existing dense active systems.
The support tolerance matches C++ (`1e-10`, except `1e-6` for kappaBCRPath).
Elastic Net also uses `1e-10`. Use `--zero-tolerance VALUE` to choose one
tolerance for all five curves.

For programmatic use, import `main.py` and call
`figure, axes, runs = fullpaths(A, y, beta, shrink, strategy, with_intercept)`.
`axes[0]` is the raw-loss plot and `axes[1]` is the regularized-loss plot.
Pass `ax=(raw_axis, regularized_axis)` to reuse two distinct axes in one figure.
The function creates the plots without opening a window. Each `runs[name]`
contains `.result`, `.groups`, `.kappa` and `.seconds` (fit plus the applicable
curvature preprocessing, excluding cardinality analysis and plotting).
For `ElasticNetPath`, `.kappa` is `None`; `.result.betaPrime` retains beta.
`.regularized_bounds[k]` contains the regularized `(minimum, maximum)` loss
bounds at cardinality k, copied from the native group records.
`plot_fullpaths(runs, beta, ax=...)` can replot the raw
summaries; add `regularized=True` to replot the regularized summaries.

`--mode relaxations` runs the separate C++ point-comparison helper, with BCR
CCD and the four continuation models. It prints the common BCR objective,
cardinality, loss, time, numerical gap and native status. The branch-and-bound
code below the unconditional `return` in the C++ entry point is not executed
there and is not included in this Python example.

With Matplotlib installed under the configured Python interpreter, CMake
registers `python_production_example`. The check can also be run directly:

```powershell
python tests/python_production_example.py build/python/Release
```
