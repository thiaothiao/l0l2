"""Optimized OTR continuation: analytic saddles, negative q and owned results."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from l0l2 import linearmodel as lm


for suffix, dtype in (("f", np.float32), ("d", np.float64)):
    options = getattr(lm, "OTRContinuationOptions" + suffix)()
    options.epsilon = .25
    A = .2 * np.eye(2, dtype=dtype)
    b = np.array([2, -.7], dtype=dtype)
    H = A.astype(float).T @ A.astype(float) + np.eye(2)
    c = A.astype(float).T @ b.astype(float)
    cap = (1-options.epsilon)*np.diag(H)
    Solver = getattr(lm, "OTRContinuation" + suffix)
    for strategy in (lm.Strategy.SequentialFromL2Solution,
                     lm.Strategy.SequentialFromZeroSolution):
        options.strategy = strategy
        solver = Solver(options)
        result = solver.fit(A, b, .3)
        assert result.status == lm.OTRContinuationStatus.Converged
        assert not result.mathematicallyCertified
        assert result.lastAttempt is None
        assert result.points[-1].delta == dtype(.3)
        for point in result.points:
            x = point.inner.point.x.astype(float)
            assert np.all(point.inner.coefficients.q < 0)
            assert np.linalg.eigvalsh((1-options.epsilon)*H-
                                    np.diag(point.inner.coefficients.kappa))[0] >= -1e-5
            reference = np.sign(c)*np.minimum(abs(c)/np.diag(H),
                np.maximum(0, (abs(c)-point.delta*np.sqrt(cap))/(np.diag(H)-cap)))

            def objective(value):
                contact = np.maximum(0, point.delta-np.sqrt(cap)*abs(value))
                return (np.linalg.norm(A@value-b)**2 + value@value +
                        np.sum(point.delta**2-contact**2))

            optimum = objective(reference)
            rounding = 64*np.finfo(dtype).eps*(1+abs(optimum))
            assert point.lower <= optimum+rounding
            assert point.upper+rounding >= optimum
            assert objective(x)-optimum <= point.gap+rounding
            assert point.gap <= options.tolerance*(1+abs(point.inner.evaluation.relaxationPrimal))
        resumed = solver.fit(A, b, 0, start=result.points[-1])
        assert resumed.status == lm.OTRContinuationStatus.Converged
        np.testing.assert_allclose(resumed.points[-1].inner.point.x,
                                   np.linalg.solve(H, c), atol=1e-5)
        copied = result.points[-1].inner.point.x.copy()
        copied[:] = 100
        assert np.all(abs(result.points[-1].inner.point.x) < 2)
        samples = result.points
        samples.clear()
        assert len(result.points) > 0
    options.strategy = lm.Strategy.SequentialFromL2Solution
    options.maximumPoints = 1
    limited = Solver(options).fit(A, b, .3)
    assert limited.status == lm.OTRContinuationStatus.WorkLimit
    assert len(limited.points) == 1 and limited.points[-1].delta == 0
    for epsilon in (0, 1, -.1, np.nan):
        options.epsilon = epsilon
        try:
            Solver(options)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid shrink accepted")

    # Exercise the default one-percent shrink inside its narrow transition.
    defaults = getattr(lm, "OTRContinuationOptions" + suffix)()
    default_path = Solver(defaults).fit(A, b, float(dtype(.392)))
    assert default_path.status == lm.OTRContinuationStatus.Converged
    assert default_path.points[-1].delta == dtype(.392)

    # A curved PSD frontier must be followed within a modest work budget,
    # rather than forcing hundreds of microscopic delta retries.
    rng = np.random.default_rng(431)
    A = rng.normal(size=(6, 4)).astype(dtype)
    b = rng.normal(size=6).astype(dtype)
    options = getattr(lm, "OTRContinuationOptions" + suffix)()
    options.beta = .7
    options.epsilon = .2
    options.maximumPoints = 40
    endpoints = []
    for strategy in (lm.Strategy.SequentialFromL2Solution,
                     lm.Strategy.SequentialFromZeroSolution):
        options.strategy = strategy
        result = Solver(options).fit(A, b, .5)
        assert result.status == lm.OTRContinuationStatus.Converged
        assert result.points[-1].delta == .5
        endpoints.append(result.points[-1])
    assert endpoints[0].lower <= endpoints[1].upper + 1e-6
    assert endpoints[1].lower <= endpoints[0].upper + 1e-6

print("OTR optimized continuation passed for float/double, both directions, resume and seeded PSD frontier")
