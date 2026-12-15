"""Python counterpart of the active production example, with cardinality plots.

Run with an installed l0l2 module, or pass --module-dir build/python/Release.
The fullpaths function returns (figures, axes, runs) without opening a window.
Only BCRPath and ElasticNetPath are compared; each loss type has its own figure.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter
import warnings

import numpy as np


@dataclass
class PathRun:
    """One continuation path and its owned cardinality summaries."""

    result: object
    groups: dict
    kappa: np.ndarray | None
    seconds: float
    regularized_bounds: dict[int, tuple[float, float]] | None = None


def _inputs(mat, vect, beta, shrink):
    dtype = np.float32 if np.asarray(mat).dtype == np.float32 else np.float64
    mat, vect = np.asarray(mat, dtype=dtype), np.asarray(vect, dtype=dtype)
    if mat.ndim != 2 or min(mat.shape) == 0 or vect.shape != (mat.shape[0],):
        raise ValueError("mat must be nonempty and vect must match its rows")
    if not np.isfinite(mat).all() or not np.isfinite(vect).all():
        raise ValueError("mat and vect must contain only finite values")
    if not np.isfinite(beta) or beta <= 0 or not np.isfinite(dtype(beta)) or dtype(beta) <= 0:
        raise ValueError("beta must be finite, positive and representable")
    if (not np.isfinite(shrink) or not 0 <= shrink < 1 or
            dtype(shrink) >= 1 or (shrink > 0 and dtype(1) - dtype(shrink) == dtype(1))):
        raise ValueError("shrink must be representable in [0,1)")
    return mat, vect, dtype, "f" if dtype == np.float32 else "d"


def _options(lm, suffix, beta, delta, strategy, with_intercept):
    options = getattr(lm, "PathOptions" + suffix)(beta=beta, delta=delta)
    options.withIntercept = with_intercept
    options.strategy = (lm.Strategy.SequentialFromL2Solution
                        if strategy is None else strategy)
    options.tolerance = 1e-6
    options.blockingAcceleration = True
    options.relocation = lm.PathRelocation.Exhaustive
    return options


def _elastic_options(lm, suffix, options, gamma):
    elastic = getattr(lm, "ElasticNetPathOptions" + suffix)(
        betaPrime=options.beta, gamma=gamma)
    elastic.strategy = options.strategy
    elastic.withIntercept = options.withIntercept
    elastic.tolerance = options.tolerance
    elastic.avoidGram = True
    return elastic


def plot_fullpaths(runs, beta, *, ax=None, regularized=False):
    """Plot separate minimum and maximum scatter series for each solver.

    Missing cardinalities are not interpolated. Bounds may be unattained
    infima/suprema; these are path loss ranges, not statistical confidence levels.
    Zero bounds are retained in the plotted data but masked on the log10 axis.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    plotted = False
    for name, run in runs.items():
        if not run.groups:
            continue
        cardinalities = np.array(sorted(run.groups), dtype=int)
        if regularized:
            if run.regularized_bounds is None:
                raise ValueError(f"{name}: ridge-regularized loss bounds are unavailable")
            minimum = np.array([run.regularized_bounds[int(k)][0] for k in cardinalities])
            maximum = np.array([run.regularized_bounds[int(k)][1] for k in cardinalities])
        else:
            minimum = np.array([run.groups[int(k)].minimum.loss for k in cardinalities])
            maximum = np.array([run.groups[int(k)].maximum.loss for k in cardinalities])
        if (not np.isfinite(minimum).all() or not np.isfinite(maximum).all() or
                np.any(minimum < 0) or np.any(minimum > maximum)):
            raise ValueError(f"{name}: invalid cardinality loss bounds")
        color, minimum_marker, maximum_marker = {
            "BCRPath": ("tab:blue", "_", "+"),
            "ElasticNetPath": ("tab:orange", "_", "+"),
        }.get(name, ("tab:blue", "_", "+"))
        suffix = " (partial)" if not run.result.fullPath else ""
        ax.scatter(cardinalities, minimum, marker=minimum_marker, color=color,
                   s=50, linewidths=1.5, label=f"{name} minimum{suffix}")
        ax.scatter(cardinalities, maximum, marker=maximum_marker, color=color,
                   s=65, linewidths=1.5, label=f"{name} maximum{suffix}")
        plotted = True
    if not plotted:
        raise RuntimeError("No stored path solutions are available to plot")
    ax.set_yscale("log", base=10, nonpositive="mask")
    ax.set_xlabel("Cardinality (number of nonzero coefficients)")
    if regularized:
        ax.set_ylabel(r"$\|Ax + b_0 - y\|_2^2 + \beta\|x\|_2^2$")
    else:
        ax.set_ylabel(r"Least-squares loss $\|Ax + b_0 - y\|_2^2$")
    title = "Ridge-regularized loss" if regularized else "Least-squares loss"
    ax.set_title(f"{title} versus cardinality, beta={beta:g}")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=.25)
    ax.legend()
    return ax.figure, ax


def fullpaths(mat, vect, beta=.001, shrink=.01, strategy=None,
              with_intercept=False, *, zero_tolerance=None, ax=None):
    """Compare BCR and Elastic Net paths in two figures with log10 loss axes.

    Returns (figures, axes, runs), with raw/regularized figures and axes in
    that order. Supply axes from two distinct figures via ax to reuse them.
    Partial results are labelled and warn; only stored coverage is shown.
    Both paths use a 1e-10 support tolerance unless zero_tolerance is given.
    Elastic Net uses betaPrime=beta and varies gamma. The shrink argument is
    retained for command-line/call compatibility; these models do not use it.
    """
    from l0l2 import linearmodel as lm

    mat, vect, _, suffix = _inputs(mat, vect, beta, shrink)
    if ax is not None:
        ax = np.asarray(ax, dtype=object).reshape(-1)
        if (len(ax) != 2 or any(not hasattr(item, "figure") for item in ax) or
                ax[0].figure is ax[1].figure):
            raise ValueError("ax must contain two axes belonging to different figures")
    if zero_tolerance is not None and (not np.isfinite(zero_tolerance) or zero_tolerance < 0):
        raise ValueError("zero_tolerance must be finite and nonnegative")
    options = _options(lm, suffix, beta, -1, strategy, with_intercept)
    tolerance = 1e-10 if zero_tolerance is None else zero_tolerance
    kappa = np.full(mat.shape[1], beta, dtype=mat.dtype)
    start = perf_counter()
    result = getattr(lm, "BCRNEW" + suffix)(options).fit(mat, vect)
    seconds = perf_counter() - start
    groups = result.solutionsByCardinality(mat, vect, tolerance)
    runs = {"BCRPath": PathRun(result, groups, kappa, seconds)}
    elastic_options = _elastic_options(lm, suffix, options, -1)
    start = perf_counter()
    result = getattr(lm, "ElasticNetPath" + suffix)(elastic_options).fit(mat, vect)
    seconds = perf_counter() - start
    groups = result.solutionsByCardinality(mat, vect, tolerance)
    runs["ElasticNetPath"] = PathRun(result, groups, None, seconds)
    for name, run in runs.items():
        run.regularized_bounds = {
            k: (group.minimumRegularized.loss, group.maximumRegularized.loss)
            for k, group in run.groups.items()}
        print(f"\n{name}: {run.seconds * 1e6:.0f} microseconds; "
              f"status={run.result.status}; fullPath={run.result.fullPath}")
        for k, group in sorted(run.groups.items()):
            print(f"  {k}: {group.minimum.loss:.9g}, {group.maximum.loss:.9g}")
        if not run.result.fullPath:
            warnings.warn(f"{name}: {run.result.status}; plotting stored partial coverage only",
                          RuntimeWarning, stacklevel=2)
    if ax is None:
        import matplotlib.pyplot as plt
        plots = [plt.subplots(figsize=(9, 6), constrained_layout=True) for _ in range(2)]
        figures, axes = tuple(zip(*plots))
    else:
        axes = tuple(ax)
        figures = tuple(axis.figure for axis in axes)
    plot_fullpaths(runs, beta, ax=axes[0])
    plot_fullpaths(runs, beta, ax=axes[1], regularized=True)
    return figures, axes, runs


def relaxations(mat, vect, beta=.001, delta=1., shrink=.01, strategy=None,
                with_intercept=False):
    """Compare BCRPath at delta with ElasticNetPath at gamma=2*beta*delta.

    The printed BCR objective evaluates both solutions with the BCR penalty;
    their fitted objectives differ. Intercepts are excluded from penalties.
    """
    from l0l2 import linearmodel as lm

    mat, vect, _, suffix = _inputs(mat, vect, beta, shrink)
    if not np.isfinite(delta) or delta < 0 or not np.isfinite(beta * delta * delta):
        raise ValueError("delta must be finite/nonnegative and beta*delta^2 finite")
    options = _options(lm, suffix, beta, delta, strategy, with_intercept)
    start = perf_counter()
    result = getattr(lm, "BCRNEW" + suffix)(options).fit(mat, vect)
    rows = {"BCRPath": (result.solution, perf_counter() - start, result.status)}
    elastic_options = _elastic_options(lm, suffix, options, 2 * beta * delta)
    start = perf_counter()
    result = getattr(lm, "ElasticNetPath" + suffix)(elastic_options).fit(mat, vect)
    rows["ElasticNetPath"] = (result.solution, perf_counter() - start, result.status)
    print("solver\tBCR objective\tcardinality\tloss\tmicroseconds\tgap\tstatus")
    for name, (solution, seconds, status) in rows.items():
        x = solution.x
        loss = np.sum((mat @ x + solution.intercept - vect) ** 2)
        penalty = np.where(np.abs(x) <= delta, 2 * beta * delta * np.abs(x),
                           beta * x * x + beta * delta * delta).sum()
        gap = solution.evaluation.gap if name == "ElasticNetPath" else solution.dualityGap
        print(f"{name}\t{loss + penalty:.9g}\t{np.count_nonzero(np.abs(x) > 1e-6)}"
              f"\t{loss:.9g}\t{seconds * 1e6:.0f}\t{gap:.6g}\t{status}")
    return rows


def main(argv=None):
    """Parse the production arguments and show or save both full-path figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("beta", nargs="?", type=float, default=.001)
    parser.add_argument("delta", nargs="?", type=float, default=1.,
                        help="point threshold; used only in relaxations mode")
    parser.add_argument("shrink", nargs="?", type=float, default=.01)
    parser.add_argument("--module-dir", type=Path, help="directory containing the l0l2 extension")
    parser.add_argument("--mode", choices=("fullpaths", "relaxations"), default="fullpaths")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--features", type=int, default=10)
    parser.add_argument("--seed", type=int, default=184)
    parser.add_argument("--precision", choices=("float32", "float64"), default="float64")
    parser.add_argument("--strategy", choices=("ridge", "zero"), default="ridge")
    parser.add_argument("--with-intercept", action="store_true")
    parser.add_argument("--zero-tolerance", type=float, default=None)
    parser.add_argument("--save", type=Path, help="save raw losses here and regularized losses with a _regularized suffix")
    parser.add_argument("--no-show", action="store_true", help="use a noninteractive plotting backend")
    args = parser.parse_args(argv)
    if args.module_dir is not None:
        sys.path.insert(0, str(args.module_dir.resolve()))
    try:
        if args.samples <= 0 or args.features <= 0 or args.seed < 0:
            raise ValueError("samples/features must be positive and seed nonnegative")
        if not np.isfinite(args.delta) or args.delta < 0 or not np.isfinite(args.beta * args.delta**2):
            raise ValueError("delta must be finite/nonnegative and beta*delta^2 finite")
        from l0l2 import linearmodel as lm
        dtype = np.dtype(args.precision)
        # Same distribution and sparse support as C++; Gaussian sequences differ
        # between NumPy and std::normal_distribution even with the same seed.
        rng = np.random.Generator(np.random.MT19937(args.seed))
        mat = rng.standard_normal((args.samples, args.features)).astype(dtype)
        truth = rng.standard_normal(args.features).astype(dtype)
        truth[min(args.features, args.samples - 1):] = 0
        vect = mat @ truth
        strategy = (lm.Strategy.SequentialFromL2Solution if args.strategy == "ridge"
                    else lm.Strategy.SequentialFromZeroSolution)
        print(f"beta={args.beta:g}, delta={args.delta:g}, shrink={args.shrink:g}")
        print("Possible true solution:", truth)
        if args.mode == "relaxations":
            relaxations(mat, vect, args.beta, args.delta, args.shrink, strategy,
                        args.with_intercept)
        else:
            if args.no_show:
                import matplotlib
                matplotlib.use("Agg")
            figures, _, _ = fullpaths(
                mat, vect, args.beta, args.shrink, strategy, args.with_intercept,
                zero_tolerance=args.zero_tolerance)
            if args.save:
                regularized_output = args.save.with_name(
                    args.save.stem + "_regularized" + args.save.suffix)
                for figure, output in zip(figures, (args.save, regularized_output)):
                    figure.savefig(output, dpi=160)
                    print(f"Saved {output}")
            import matplotlib.pyplot as plt
            if not args.no_show:
                plt.show()
            for figure in figures:
                plt.close(figure)
    except (ImportError, ValueError, RuntimeError, OSError, OverflowError) as error:
        parser.exit(1, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
