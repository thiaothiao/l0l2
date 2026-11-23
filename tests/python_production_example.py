"""Validate production-example plots against native cardinality summaries."""
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
import numpy as np

module_dir = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(module_dir))
root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("production_example", root / "examples/production/main.py")
example = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = example
spec.loader.exec_module(example)

for dtype in (np.float32, np.float64):
    a = np.vstack((np.eye(3), -np.eye(3))).astype(dtype)
    b = a @ np.array([1, 2, 3], dtype=dtype) + dtype(2.5)
    supplied_figure, supplied_axes = plt.subplots(1, 2)
    with redirect_stdout(StringIO()):
        figure, axes, runs = example.fullpaths(a, b, beta=.7, with_intercept=True,
                                            zero_tolerance=1e-4, ax=supplied_axes)
    assert figure is supplied_figure
    assert all(axis is supplied for axis, supplied in zip(axes, supplied_axes))
    ax, regularized_ax = axes
    assert len(runs) == 5 and "ElasticNetPath" in runs
    assert len(ax.containers) == 5
    assert len(regularized_ax.containers) == 5
    elastic = runs["ElasticNetPath"]
    assert elastic.kappa is None
    np.testing.assert_allclose(elastic.result.betaPrime, .7, rtol=1e-6)
    # Q=2I for this design. Verify the ridge coefficient and an interior gamma
    # against the independent soft-threshold formula with betaPrime=beta.
    truth = np.array([1, 2, 3], dtype=dtype)
    np.testing.assert_allclose(elastic.result.solutionAtGamma(0).x,
                               2 * truth / (2 + .7), rtol=2e-5, atol=1e-6)
    gamma = elastic.result.gammaZero / 4
    expected = np.maximum(2 * truth - gamma / 2, 0) / (2 + .7)
    np.testing.assert_allclose(elastic.result.solutionAtGamma(gamma).x, expected,
                               rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(elastic.regularized_bounds[3][0],
                               2 * .7 / (2 + .7) * (truth @ truth), rtol=2e-5)
    for index, run in enumerate(runs.values()):
        assert run.result.fullPath and set(run.groups) == {0, 1, 2, 3}
        direct = run.result.solutionsByCardinality(a, b, 1e-4)
        minimum = [direct[k].minimum.loss for k in range(4)]
        maximum = [direct[k].maximum.loss for k in range(4)]
        bars = ax.containers[index]
        assert isinstance(bars, ErrorbarContainer) and bars.has_yerr
        line, caps, ranges = bars.lines
        assert line.get_linestyle() == "None" and line.get_marker() == "o"
        np.testing.assert_array_equal(line.get_xdata(), range(4))
        np.testing.assert_array_equal(line.get_ydata(), minimum)
        np.testing.assert_array_equal(caps[0].get_ydata(), minimum)
        np.testing.assert_allclose(caps[1].get_ydata(), maximum, rtol=1e-12)
        endpoints = np.asarray(ranges[0].get_segments())
        np.testing.assert_array_equal(endpoints[:, :, 0], np.repeat(np.arange(4)[:, None], 2, axis=1))
        np.testing.assert_allclose(endpoints[:, :, 1], np.column_stack((minimum, maximum)), rtol=1e-12)
        regularized = regularized_ax.containers[index]
        assert regularized.lines[0].get_linestyle() == "None"
        combined = np.array([run.regularized_bounds[k] for k in range(4)])
        np.testing.assert_array_equal(regularized.lines[0].get_ydata(), combined[:, 0])
        combined_segments = np.asarray(regularized.lines[2][0].get_segments())
        np.testing.assert_allclose(combined_segments[:, :, 1], combined, rtol=1e-12)
        # Zero coefficients with the fitted intercept leave exactly the centered SSE.
        np.testing.assert_allclose(maximum[0], np.sum((b - b.mean())**2), rtol=1e-4)
    assert ax.get_xlabel().startswith("Cardinality")
    assert r"\beta\|x\|" in regularized_ax.get_ylabel()
    plt.close(figure)
    with redirect_stdout(StringIO()):
        rows = example.relaxations(a, b, beta=.7, delta=.3, with_intercept=True)
    assert len(rows) == 5 and all(np.isfinite(row[0].x).all() for row in rows.values())

# Missing cardinalities must have no markers or connecting lines. Include a
# zero-width loss range to exercise an error bar with coincident caps.
groups = {k: SimpleNamespace(minimum=SimpleNamespace(loss=low),
                             maximum=SimpleNamespace(loss=high))
          for k, low, high in ((1, 2., 4.), (3, 1., 1.))}
run = example.PathRun(SimpleNamespace(fullPath=False), groups, np.ones(3), 0.)
figure, ax = example.plot_fullpaths({"partial": run}, .7)
assert len(ax.containers) == 1
assert ax.containers[0].lines[0].get_linestyle() == "None"
np.testing.assert_array_equal(ax.containers[0].lines[0].get_xdata(), [1, 3])
assert ax.get_legend_handles_labels()[1] == ["partial (partial)"]
np.testing.assert_array_equal(ax.containers[0].lines[2][0].get_segments()[1], [[3, 1], [3, 1]])
plt.close(figure)

# Along x in [1,3], with intercept=2 and target=5, SSE is minimized at
# x=3. SSE+x^2 instead has its minimum 4.5 at x=1.5 and maximum 9 at x=3.
# This also checks that the intercept is not included in the ridge penalty.
piece = SimpleNamespace(begin=SimpleNamespace(x=np.array([1.]), intercept=2.),
                        end=SimpleNamespace(x=np.array([3.]), intercept=2.))
synthetic = {1: SimpleNamespace(segments=[piece])}
np.testing.assert_allclose(example._regularized_loss_bounds(
    synthetic, np.ones((1, 1)), np.array([5.]), 1.)[1], [4.5, 9.])
constant_piece = SimpleNamespace(begin=piece.begin, end=piece.begin)
np.testing.assert_allclose(example._regularized_loss_bounds(
    {1: SimpleNamespace(segments=[constant_piece])},
    np.ones((1, 1)), np.array([5.]), 1.)[1], [5., 5.])

for beta, shrink in ((0, .01), (float("nan"), .01), (.7, 1), (.7, -1)):
    try:
        example.fullpaths(a, b, beta=beta, shrink=shrink)
        raise AssertionError("invalid controls accepted")
    except ValueError:
        pass

with TemporaryDirectory() as temporary:
    output = Path(temporary) / "losses.png"
    completed = subprocess.run(
        [sys.executable, str(root / "examples/production/main.py"), ".7", ".3", ".01",
         "--module-dir", str(module_dir), "--samples", "6", "--features", "3",
         "--no-show", "--save", str(output)], capture_output=True, text=True, check=True)
    assert output.stat().st_size > 1000
    assert "Saved" in completed.stdout
    assert "ElasticNetPath:" in completed.stdout
    invalid = subprocess.run(
        [sys.executable, str(root / "examples/production/main.py"), "-1",
         "--module-dir", str(module_dir), "--no-show"], capture_output=True, text=True)
    assert invalid.returncode != 0 and "beta must be" in invalid.stderr

assert not plt.get_fignums()
print("Production plotting example passed (float/double, native bounds, gaps, CLI)")
