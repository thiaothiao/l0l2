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
from matplotlib.collections import PathCollection
from matplotlib.markers import MarkerStyle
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
    supplied_plots = [plt.subplots() for _ in range(2)]
    supplied_figures, supplied_axes = tuple(zip(*supplied_plots))
    with redirect_stdout(StringIO()):
        figures, axes, runs = example.fullpaths(a, b, beta=.7, with_intercept=True,
                                            zero_tolerance=1e-4, ax=supplied_axes)
    assert all(figure is supplied for figure, supplied in zip(figures, supplied_figures))
    assert len(figures) == 2 and figures[0] is not figures[1]
    assert all(axis.figure is figure for axis, figure in zip(axes, figures))
    assert all(axis is supplied for axis, supplied in zip(axes, supplied_axes))
    ax, regularized_ax = axes
    assert set(runs) == {"BCRPath", "ElasticNetPath"}
    assert len(ax.collections) == len(regularized_ax.collections) == 4
    assert not ax.containers and not regularized_ax.containers
    assert not ax.lines and not regularized_ax.lines
    for axis in axes:
        assert axis.get_yscale() == "log"
        np.testing.assert_allclose(axis.yaxis.get_transform().transform([1., 10., 100.]), [0., 1., 2.])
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
        combined = np.array([run.regularized_bounds[k] for k in range(4)])
        np.testing.assert_array_equal(combined, [
            [direct[k].minimumRegularized.loss, direct[k].maximumRegularized.loss]
            for k in range(4)])
        markers = ("_", "+")
        for axis, bounds in ((ax, np.column_stack((minimum, maximum))),
                             (regularized_ax, combined)):
            minimum_points, maximum_points = axis.collections[2 * index:2 * index + 2]
            np.testing.assert_array_equal(minimum_points.get_edgecolors(), maximum_points.get_edgecolors())
            for bound_index, (points, marker) in enumerate(zip((minimum_points, maximum_points), markers)):
                assert isinstance(points, PathCollection)
                np.testing.assert_array_equal(points.get_offsets()[:, 0], range(4))
                np.testing.assert_array_equal(points.get_offsets()[:, 1], bounds[:, bound_index])
                style = MarkerStyle(marker)
                expected_marker = style.get_path().transformed(style.get_transform())
                np.testing.assert_array_equal(points.get_paths()[0].vertices, expected_marker.vertices)
                expected_label = list(runs)[index] + (" minimum" if bound_index == 0 else " maximum")
                assert points.get_label() == expected_label
        assert not np.array_equal(ax.collections[0].get_edgecolors(), ax.collections[2].get_edgecolors())
        # Zero coefficients with the fitted intercept leave exactly the centered SSE.
        np.testing.assert_allclose(maximum[0], np.sum((b - b.mean())**2), rtol=1e-4)
    assert ax.get_xlabel().startswith("Cardinality")
    assert r"\beta\|x\|" in regularized_ax.get_ylabel()
    for figure in figures:
        plt.close(figure)
    with redirect_stdout(StringIO()):
        rows = example.relaxations(a, b, beta=.7, delta=.3, with_intercept=True)
    assert set(rows) == {"BCRPath", "ElasticNetPath"}
    assert all(np.isfinite(row[0].x).all() for row in rows.values())
    np.testing.assert_allclose(rows["ElasticNetPath"][0].x,
                               np.maximum(2 * truth - .7 * .3, 0) / (2 + .7),
                               rtol=2e-5, atol=1e-6)

# Axes supplied for the two loss types must belong to separate figures.
figure, axes = plt.subplots(1, 2)
try:
    example.fullpaths(a, b, ax=axes)
    raise AssertionError("same-figure axes accepted")
except ValueError as error:
    assert "different figures" in str(error)
finally:
    plt.close(figure)

# Missing cardinalities remain gaps; coincident bounds remain separate scatters.
groups = {k: SimpleNamespace(minimum=SimpleNamespace(loss=low),
                             maximum=SimpleNamespace(loss=high))
          for k, low, high in ((1, 2., 4.), (3, 1., 1.))}
run = example.PathRun(SimpleNamespace(fullPath=False), groups, np.ones(3), 0.)
figure, ax = example.plot_fullpaths({"BCRPath": run}, .7)
assert len(ax.collections) == 2 and not ax.lines and not ax.containers
np.testing.assert_array_equal(ax.collections[0].get_offsets()[:, 0], [1, 3])
np.testing.assert_array_equal(ax.collections[1].get_offsets()[:, 0], [1, 3])
assert ax.get_legend_handles_labels()[1] == ["BCRPath minimum (partial)", "BCRPath maximum (partial)"]
np.testing.assert_array_equal(ax.collections[0].get_offsets()[1], [3, 1])
np.testing.assert_array_equal(ax.collections[1].get_offsets()[1], [3, 1])
plt.close(figure)

zero_groups = {0: SimpleNamespace(minimum=SimpleNamespace(loss=0.),
                                 maximum=SimpleNamespace(loss=2.))}
zero_run = example.PathRun(SimpleNamespace(fullPath=True), zero_groups, None, 0.)
figure, ax = example.plot_fullpaths({"zero": zero_run}, .7)
np.testing.assert_array_equal(ax.collections[0].get_offsets()[:, 1], [0.])
assert np.isneginf(ax.yaxis.get_transform().transform([0.])[0])
plt.close(figure)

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
    regularized_output = output.with_name("losses_regularized.png")
    assert output.stat().st_size > 1000
    assert regularized_output.stat().st_size > 1000
    assert "Saved" in completed.stdout
    assert "BCRPath:" in completed.stdout and "ElasticNetPath:" in completed.stdout
    assert str(regularized_output) in completed.stdout
    assert all(name not in completed.stdout for name in ("simplexBCRPath", "qBCRPath", "kappaBCRPath", "BCRCCD"))
    invalid = subprocess.run(
        [sys.executable, str(root / "examples/production/main.py"), "-1",
         "--module-dir", str(module_dir), "--no-show"], capture_output=True, text=True)
    assert invalid.returncode != 0 and "beta must be" in invalid.stderr

assert not plt.get_fignums()
print("Production plotting example passed (float/double, native bounds, gaps, CLI)")
