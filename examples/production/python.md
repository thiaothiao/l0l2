# Production example in Python

`main.py` compares only BCRPath and ElasticNetPath on a noiseless Gaussian
regression problem (5 samples, 10 features, seed 184, with the first 4
coefficients potentially nonzero). It uses the existing `l0l2.linearmodel`
bindings. NumPy and C++ normal generators produce different samples.

Install the Python extension, NumPy and Matplotlib. From the repository root:

```powershell
python examples/production/main.py 0.001 1.0 0.01 --module-dir build/python/Release
```

Positional arguments are `[beta] [delta] [shrink]`, with defaults `0.001`, `1.0`
and `0.01`. Beta must be positive, delta nonnegative and shrink in `[0,1)`, all
finite and representable. Shrink is retained for call/CLI compatibility and is
unused by these two models. Delta is used only in point-comparison mode;
full paths always request the complete parameter range. `--help` lists sample
and feature counts, seed, precision, traversal and intercept controls.

Save both figures without opening windows:

```powershell
python examples/production/main.py --module-dir build/python/Release --no-show --save build/production-losses.png
```

This produces two separate figures, both with **base-10 logarithmic vertical
axes** and actual coefficient cardinality on the horizontal axis:

| File | Bounds shown |
| --- | --- |
| `production-losses.png` | `minimum.loss` to `maximum.loss` |
| `production-losses_regularized.png` | `minimumRegularized.loss` to `maximumRegularized.loss` |

The same `_regularized` suffix rule applies to PDF and SVG outputs. Each figure
contains only BCRPath and ElasticNetPath. Raw loss is
`||A*x+intercept-y||^2`; regularized loss adds `beta*||x||^2`. The intercept is
never penalized. Zero losses remain zero in the data and are masked on the log
axis rather than replaced with an arbitrary positive floor.

Each figure has exactly four scatter series, without error bars or connecting
lines:

| Solver | Minimum | Maximum | Shared color |
| --- | --- | --- | --- |
| BCRPath | Horizontal dash (`-`) | Plus (`+`) | Blue |
| ElasticNetPath | Horizontal dash (`-`) | Plus (`+`) | Orange |

The legend identifies each solver and bound. Open-end infima/suprema are included
even when unattained; missing cardinalities remain gaps. Partial paths warn and
are labelled `(partial)`.

Regularized bounds come directly from the native records. Their extrema are
computed independently over each affine cardinality slice, including interior
stationary points for minima. They are not obtained by adding ridge penalties
to the raw-loss extremizers. Constant tails retain native coverage semantics.

BCRPath uses `BCRNEW` with the supplied beta and varies delta. ElasticNetPath
uses `betaPrime=beta` and varies gamma in
`||A*x+intercept-y||^2 + beta*||x||^2 + gamma*||x||_1`.
The full-path plots compare cardinalities, without equating gamma and delta.
Both curves default to a `1e-10` support tolerance; override it with
`--zero-tolerance VALUE`.

For programmatic use:

```python
figures, axes, runs = fullpaths(A, y, beta, shrink, strategy, with_intercept)
```

`figures[0]` / `axes[0]` show raw loss and `figures[1]` / `axes[1]` show
regularized loss. Pass `ax=(raw_axis, regularized_axis)` with axes from two
**different figures** to reuse them. No window is opened by this function.
`runs` has exactly the keys `BCRPath` and `ElasticNetPath`. Each entry contains
`.result`, `.groups`, `.kappa`, `.seconds` (fit time), and
`.regularized_bounds[k]` (the native minimum/maximum pair).
Elastic Net has `.kappa=None`. Replot with `plot_fullpaths(runs, beta, ax=...)`,
adding `regularized=True` for the regularized bounds.

`--mode relaxations` compares only BCRPath at delta and ElasticNetPath at
`gamma=2*beta*delta`, matching the small-coefficient L1 slope of BCR. Their
fitted objectives differ. The table evaluates both points with the common BCR
objective and prints cardinality, raw loss, time, each solver's native numerical
gap, and status.

The focused check covers float/double native bounds, independent Elastic Net
solutions, separate figures, log10 scales, missing cardinalities, zero losses,
and both CLI output files:

```powershell
python tests/python_production_example.py build/python/Release
```
