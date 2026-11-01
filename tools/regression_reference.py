"""Regression benchmark kernels, parameter links and data preparation."""
import time
import warnings
import numpy as np
import benchmark_spca as geometry


def linked_parameters(beta, delta, samples):
    """m is training samples; return Lasso alpha, ElasticNet alpha and l1_ratio."""
    if (not np.isfinite(beta) or beta <= 0 or not np.isfinite(delta) or delta < 0
            or not isinstance(samples, (int, np.integer)) or samples <= 0):
        raise ValueError("Require finite beta>0, delta>=0 and positive integer samples")
    values = beta * delta / samples, beta * (1 + delta) / samples, delta / (1 + delta)
    if not np.isfinite(values).all():
        raise ValueError("Linked parameters overflow")
    return values


def dataset(name, seed):
    if name == "diabetes":
        from sklearn.datasets import load_diabetes
        data = load_diabetes()
        return data.data, data.target
    rng = np.random.default_rng(seed)
    rows, columns = (120, 160) if name == "wide" else (320, 60)
    x = rng.normal(size=(rows, columns))
    if name == "singular":
        x[:, 1], x[:, -1] = x[:, 0], 0
    truth = np.zeros(columns)
    truth[np.arange(0, 15, 3)] = [2, -1.5, 1, -.7, .4]
    return x, 3 + x @ truth + .3 * rng.normal(size=rows)


def prepare(x, y, seed):
    order = np.random.default_rng(seed).permutation(len(y))
    test, train = order[:len(y) // 4], order[len(y) // 4:]
    mean, scale, target_mean = x[train].mean(axis=0), x[train].std(axis=0), float(y[train].mean())
    scale[scale == 0] = 1
    return (np.asfortranarray((x[train] - mean) / scale), y[train] - target_mean,
            np.asfortranarray((x[test] - mean) / scale), y[test] - target_mean,
            dict(feature_means=mean.tolist(), feature_scales=scale.tolist(), target_mean=target_mean))


def fit_native(lm, a, b, method, delta, args):
    start = time.perf_counter()
    if method == "otr" and args.otr_policy == "optimized":
        options = lm.OTROptionsd()
        options.maximumIterations, options.maximumInnerWork = args.otr_iterations, args.max_sweeps
        options.innerTolerance, options.gapTolerance, options.zeta = args.tol, args.otr_gap, args.zeta
        result = lm.OTROptimizerd(options).solve(a, b, beta=args.beta, delta=delta)
        status = str(result.status).split(".")[-1]
        retained = result.bestPoint
        x = None if retained is None else retained.inner.point.x
        record = dict(status=status, usable=x is not None and status in
                      ("NumericalGapReached", "CertifiedGapReached", "ZeroDataCertified", "WorkLimit"),
                      iterations=result.iterations, inner_work=result.innerWork, otr_policy="optimized-contracted-hull",
                      outer_optimum_certified=result.outerOptimumCertified, zeta=result.zeta,
                      full_domain_optimum_certified=result.fullDomainOptimumCertified,
                      scoped_gap=None if result.lower is None or result.upperContracted is None else
                      result.upperContracted.value - result.lower.value)
        if retained is not None:
            record.update(kkt=retained.inner.evaluation.normalizedKkt, fenchel_gap=retained.inner.evaluation.fenchelGap,
                          model_objective=retained.inner.evaluation.relaxationPrimal, kappa=retained.kappa.tolist())
    else:
        q, metadata = np.zeros(a.shape[1]), None
        if method == "wbcr":
            q, metadata = geometry.wbcr_geometry(lm, a, args.beta)
        if method == "otr":
            kappa, metadata = geometry.otr_geometry(lm, a, args.beta)
            options = lm.DirectQWeightedBCRParamd(beta=args.beta, delta=delta, kappa=kappa)
        else:
            options = lm.DirectQWeightedBCRParamd(beta=args.beta, delta=delta, q=q)
        options.absoluteTolerance = options.relativeTolerance = args.tol
        options.maximumSweeps = args.max_sweeps
        options.strategy = lm.Strategy.SequentialFromZeroSolution
        result = lm.DirectQWeightedBCRRegressord(options).solve(a, b)
        status, x = str(result.status).split(".")[-1], result.solution.x
        record = dict(status=status, usable=status != "NumericalFailure", iterations=result.sweeps,
                      kkt=result.evaluation.normalizedKkt, fenchel_gap=result.evaluation.fenchelGap,
                      model_objective=result.evaluation.relaxationPrimal, curvature=metadata,
                      otr_policy="fixed-radial" if method == "otr" else None)
    return x, time.perf_counter() - start, record


def fit_sklearn(a, b, alpha, ratio, args):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import Lasso, ElasticNet, LinearRegression, Ridge
    if alpha == 0:
        model, endpoint = LinearRegression(fit_intercept=False), "ols"
    elif ratio == 0:
        model, endpoint = Ridge(alpha=len(b) * alpha, fit_intercept=False, solver="svd"), "ridge"
    else:
        settings = dict(alpha=alpha, fit_intercept=False, max_iter=args.max_sweeps, tol=args.tol,
                        selection="cyclic", precompute=False)
        model = Lasso(**settings) if ratio == 1 else ElasticNet(l1_ratio=ratio, **settings)
        endpoint = "ccd"
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        model.fit(a, b)
    elapsed = time.perf_counter() - start
    x = np.asarray(model.coef_)
    l1, ridge = 2 * len(b) * alpha * ratio, len(b) * alpha * (1 - ratio)
    gradient = 2 * (a.T @ (a @ x - b) + ridge * x)
    residual = np.where(x != 0, np.abs(gradient + l1 * np.sign(x)), np.maximum(np.abs(gradient) - l1, 0))
    limited = any(issubclass(item.category, ConvergenceWarning) for item in captured)
    return x, elapsed, dict(status="WorkLimit" if limited else "Converged", usable=True,
                            iterations=int(getattr(model, "n_iter_", None) or 0), endpoint=endpoint,
                            kkt=float(np.max(residual) / (1 + np.max(np.abs(2 * a.T @ b)))),
                            l1_coefficient=l1, ridge_coefficient=ridge,
                            model_objective=float(np.sum((a @ x - b) ** 2) + l1 * np.sum(np.abs(x)) + ridge * np.sum(x ** 2)),
                            warnings=[str(item.message) for item in captured])
