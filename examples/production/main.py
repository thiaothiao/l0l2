"""Python counterpart of the active production example, with cardinality plots.

Run with an installed l0l2 module, or pass --module-dir build/python/Release.
The fullpaths function returns (figure, axes, runs) without opening a window.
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


def _curvatures(lm, suffix, mat, beta, shrink, with_intercept):
    """Reuse the native d/eta and radial multiplier routines; return kappa/time."""
    start = perf_counter()
    d = getattr(lm, "computeProjectedCurvature" + suffix)(mat, with_intercept)
    c_d = getattr(lm, "computeProjectedCMax" + suffix)(mat, d, with_intercept)
    endpoint_d = c_d * d if np.isfinite(c_d) else np.zeros_like(d)
    d_seconds = perf_counter() - start
    start = perf_counter()
    eta = getattr(lm, "computeRidgeCurvature" + suffix)(
        mat, beta, with_intercept, avoidGram=True)
    c_eta = getattr(lm, "computeRidgeCMax" + suffix)(
        mat, eta, beta, with_intercept, avoidGram=True)
    eta_seconds = perf_counter() - start
    shrink_curvature = getattr(lm, "shrinkTotalCurvature" + suffix)
    return {
        "BCRPath": (np.full(mat.shape[1], beta, dtype=mat.dtype), 0.),
        "simplexBCRPath": (beta + d / mat.shape[1], d_seconds),
        "qBCRPath": (beta + shrink_curvature(endpoint_d, shrink), d_seconds),
        "kappaBCRPath": (shrink_curvature(c_eta * eta, shrink), eta_seconds),
    }


def _options(lm, suffix, beta, delta, strategy, with_intercept):
    options = getattr(lm, "PathOptions" + suffix)(beta=beta, delta=delta)
    options.withIntercept = with_intercept
    options.strategy = (lm.Strategy.SequentialFromL2Solution
                        if strategy is None else strategy)
    options.tolerance = 1e-6
    options.blockingAcceleration = True
    options.relocation = lm.PathRelocation.Exhaustive
    return options


def _regularized_loss_bounds(groups, mat, vect, beta):
    """Optimize SSE + beta*||x||^2 on each owned affine cardinality slice.

    Endpoint limits contribute bounds even when open. The intercept is never
    penalized. Products use the original design, without forming a Gram matrix.
    """
    mat, vect = np.asarray(mat, dtype=np.float64), np.asarray(vect, dtype=np.float64)
    bounds = {}
    for k, group in groups.items():
        minimum, maximum = np.inf, -np.inf
        for piece in group.segments:
            x0 = np.asarray(piece.begin.x, dtype=np.float64)
            x1 = np.asarray(piece.end.x, dtype=np.float64)
            r0 = mat @ x0 + piece.begin.intercept - vect
            r1 = mat @ x1 + piece.end.intercept - vect
            dx, dr = x1 - x0, r1 - r0
            first = r0 @ r0 + beta * (x0 @ x0)
            last = r1 @ r1 + beta * (x1 @ x1)
            quadratic = dr @ dr + beta * (dx @ dx)
            slope = r0 @ dr + beta * (x0 @ dx)
            if not np.isfinite([first, last, quadratic, slope]).all():
                raise ValueError("Nonfinite ridge-regularized path loss")
            minimum, maximum = min(minimum, first, last), max(maximum, first, last)
            if quadratic > 0:
                fraction = -slope / quadratic
                if 0 < fraction < 1:
                    residual, x = r0 + fraction * dr, x0 + fraction * dx
                    value = residual @ residual + beta * (x @ x)
                    if not np.isfinite(value):
                        raise ValueError("Nonfinite ridge-regularized path loss")
                    minimum = min(minimum, value)
        if not np.isfinite([minimum, maximum]).all():
            raise ValueError("No finite ridge-regularized cardinality bounds")
        bounds[k] = (float(minimum), float(maximum))
    return bounds


def plot_fullpaths(runs, beta, *, ax=None, regularized=False):
    """Plot unconnected minimum-loss markers and maximum-loss error segments.

    Missing cardinalities are not interpolated. Bounds may be unattained
    infima/suprema; these are path loss ranges, not statistical confidence levels.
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
                np.any(minimum > maximum)):
            raise ValueError(f"{name}: invalid cardinality loss bounds")
        label = name + (" (partial)" if not run.result.fullPath else "")
        ax.errorbar(cardinalities, minimum,
                    yerr=np.stack((np.zeros_like(minimum), maximum - minimum)),
                    fmt="o", linestyle="none", capsize=4, label=label)
        plotted = True
    if not plotted:
        raise RuntimeError("No stored path solutions are available to plot")
    ax.set_xlabel("Cardinality (number of nonzero coefficients)")
    if regularized:
        ax.set_ylabel(r"$\|Ax + b_0 - y\|_2^2 + \beta\|x\|_2^2$")
    else:
        ax.set_ylabel(r"Least-squares loss $\|Ax + b_0 - y\|_2^2$")
    title = "Ridge-regularized loss" if regularized else "Least-squares loss"
    ax.set_title(f"{title} versus cardinality, beta={beta:g}\n"
                 "Markers: minimum; error bars: minimum-maximum loss")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=.25)
    ax.legend()
    return ax.figure, ax


def fullpaths(mat, vect, beta=.001, shrink=.01, strategy=None,
              with_intercept=False, *, zero_tolerance=None, ax=None):
    """Compute five paths and plot raw and ridge-regularized loss ranges.

    Returns (figure, axes, runs), with raw/regularized axes in that order.
    Supply a pair of axes via ax to reuse an existing figure.
    Partial results are labelled and warn; only their stored coverage is shown.
    The OTR curve uses a 1e-6 support tolerance, as in main.cpp; the other
    curves use 1e-10. Elastic Net uses betaPrime=beta and varies gamma.
    Pass zero_tolerance to use one value for every curve.
    """
    from l0l2 import linearmodel as lm

    mat, vect, _, suffix = _inputs(mat, vect, beta, shrink)
    if ax is not None:
        ax = np.asarray(ax, dtype=object).reshape(-1)
        if (len(ax) != 2 or any(not hasattr(item, "figure") for item in ax) or
                ax[0] is ax[1] or ax[0].figure is not ax[1].figure):
            raise ValueError("ax must contain two axes belonging to the same figure")
    if zero_tolerance is not None and (not np.isfinite(zero_tolerance) or zero_tolerance < 0):
        raise ValueError("zero_tolerance must be finite and nonnegative")
    options = _options(lm, suffix, beta, -1, strategy, with_intercept)
    runs = {}
    for name, (kappa, preparation) in _curvatures(
            lm, suffix, mat, beta, shrink, with_intercept).items():
        start = perf_counter()
        result = getattr(lm, "OTRKSI" + suffix)(kappa, options).fit(mat, vect)
        seconds = perf_counter() - start + preparation
        tolerance = (1e-6 if name == "kappaBCRPath" else 1e-10)
        tolerance = tolerance if zero_tolerance is None else zero_tolerance
        groups = result.solutionsByCardinality(mat, vect, tolerance)
        runs[name] = PathRun(result, groups, kappa, seconds)
    elastic_options = getattr(lm, "ElasticNetPathOptions" + suffix)(betaPrime=beta, gamma=-1)
    elastic_options.strategy = options.strategy
    elastic_options.withIntercept = with_intercept
    elastic_options.tolerance = options.tolerance
    elastic_options.avoidGram = True
    start = perf_counter()
    result = getattr(lm, "ElasticNetPath" + suffix)(elastic_options).fit(mat, vect)
    seconds = perf_counter() - start
    tolerance = 1e-10 if zero_tolerance is None else zero_tolerance
    groups = result.solutionsByCardinality(mat, vect, tolerance)
    runs["ElasticNetPath"] = PathRun(result, groups, None, seconds)
    for name, run in runs.items():
        run.regularized_bounds = _regularized_loss_bounds(run.groups, mat, vect, beta)
        print(f"\n{name}: {run.seconds * 1e6:.0f} microseconds; "
              f"status={run.result.status}; fullPath={run.result.fullPath}")
        for k, group in sorted(run.groups.items()):
            print(f"  {k}: {group.minimum.loss:.9g}, {group.maximum.loss:.9g}")
        if not run.result.fullPath:
            warnings.warn(f"{name}: {run.result.status}; plotting stored partial coverage only",
                          RuntimeWarning, stacklevel=2)
    if ax is None:
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)
    else:
        axes = ax
        figure = axes[0].figure
    plot_fullpaths(runs, beta, ax=axes[0])
    plot_fullpaths(runs, beta, ax=axes[1], regularized=True)
    return figure, axes, runs


def relaxations(mat, vect, beta=.001, delta=1., shrink=.01, strategy=None,
                with_intercept=False):
    """Run the C++ point-relaxation comparison, with intercept-aware losses."""
    from l0l2 import linearmodel as lm

    mat, vect, _, suffix = _inputs(mat, vect, beta, shrink)
    if not np.isfinite(delta) or delta < 0 or not np.isfinite(beta * delta * delta):
        raise ValueError("delta must be finite/nonnegative and beta*delta^2 finite")
    options = _options(lm, suffix, beta, delta, strategy, with_intercept)
    param = getattr(lm, "DirectQWeightedBCRParam" + suffix)(
        beta=beta, delta=delta, kappa=np.full(mat.shape[1], beta, dtype=mat.dtype),
        withIntercept=with_intercept)
    param.strategy = options.strategy
    param.absoluteTolerance = param.relativeTolerance = 1e-6
    param.maximumSweeps = 100000
    param.avoidGram = True
    start = perf_counter()
    ccd = getattr(lm, "DirectQWeightedBCRRegressor" + suffix)(param).solve(mat, vect)
    rows = {"BCRCCD": (ccd.solution, perf_counter() - start, ccd.status)}
    for name, (kappa, preparation) in _curvatures(
            lm, suffix, mat, beta, shrink, with_intercept).items():
        start = perf_counter()
        result = getattr(lm, "OTRKSI" + suffix)(kappa, options).fit(mat, vect)
        rows[name] = (result.solution, perf_counter() - start + preparation, result.status)
    print("solver\tBCR objective\tcardinality\tloss\tmicroseconds\tgap\tstatus")
    for name, (solution, seconds, status) in rows.items():
        x = solution.x
        loss = np.sum((mat @ x + solution.intercept - vect) ** 2)
        penalty = np.where(np.abs(x) <= delta, 2 * beta * delta * np.abs(x),
                           beta * x * x + beta * delta * delta).sum()
        print(f"{name}\t{loss + penalty:.9g}\t{np.count_nonzero(np.abs(x) > 1e-6)}"
              f"\t{loss:.9g}\t{seconds * 1e6:.0f}\t{solution.dualityGap:.6g}\t{status}")
    return rows


def main(argv=None):
    """Parse the production arguments and show or save the full-path plot."""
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
    parser.add_argument("--save", type=Path, help="save the figure, e.g. losses.png or losses.pdf")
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
            figure, _, _ = fullpaths(
                mat, vect, args.beta, args.shrink, strategy, args.with_intercept,
                zero_tolerance=args.zero_tolerance)
            if args.save:
                figure.savefig(args.save, dpi=160)
                print(f"Saved {args.save}")
            import matplotlib.pyplot as plt
            if not args.no_show:
                plt.show()
            plt.close(figure)
    except (ImportError, ValueError, RuntimeError, OSError, OverflowError) as error:
        parser.exit(1, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
