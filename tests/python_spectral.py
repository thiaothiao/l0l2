"""Rescaled Gram bounds and actual OTR backend selection in both precisions."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from l0l2 import linearmodel as lm

for suffix, dtype in (("f", np.float32), ("d", np.float64)):
    bound = getattr(lm, "gramSpectralNormUpperBound" + suffix)
    builder = getattr(lm, "DenseOTRPolytopeBuilder" + suffix)()
    rng = np.random.default_rng(3717)
    for shape in ((4, 9), (9, 4), (5, 5)):
        A = rng.normal(size=shape).astype(dtype)
        A[:, -1] = 0
        truth = np.linalg.norm(A.astype(np.float64), 2)
        for steps in (0, 1, 4, 8, 64):
            assert bound(A, steps) >= truth
        assert bound(np.zeros(shape, dtype=dtype)) == 0
    assert bound(np.array([[3, 4]], dtype=dtype)) >= 5
    try:
        bound(np.array([[np.finfo(dtype).max]], dtype=dtype))
    except OverflowError:
        pass
    else:
        raise AssertionError("unrepresentable spectral upper estimate accepted")
    A = np.array([[1, .8, 0, 0], [0, .6, 1, 1], [.5, 0, 0, 0]], dtype=dtype)
    for steps in (0, 4, 8):
        result = builder.build(A, beta=.7,
                               spectralMethod=lm.OTRSpectralMethod.GramIteration,
                               gramIterations=steps)
        assert result.status == lm.OTRBuildStatus.Built
        poly = result.polytope
        H = A.astype(np.float64).T @ A.astype(np.float64)
        H += float(dtype(.7)) * np.eye(A.shape[1])
        roots = np.diag(np.sqrt(poly.eta.astype(np.float64)))
        assert poly.lambdaEstimate >= np.linalg.eigvalsh(roots @ np.linalg.solve(H, roots))[-1]
        assert np.linalg.eigvalsh(H - np.diag(poly.radial))[0] >= -1e-8
        assert not poly.mathematicallyCertified
        options = getattr(lm, "OTROptions" + suffix)()
        options.spectralMethod = lm.OTRSpectralMethod.GramIteration
        options.gramIterations = steps
        options.maximumIterations = 1
        outer = getattr(lm, "OTROptimizer" + suffix)(options).solve(
            A, np.ones(A.shape[0], dtype=dtype), beta=.7, delta=.5)
        assert outer.domain.lambdaEstimate == poly.lambdaEstimate
    for invalid in (np.empty((0, 2), dtype=dtype), np.array([[np.nan]], dtype=dtype)):
        try:
            bound(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid spectral input accepted")
    try:
        builder.build(A, gramIterations=65)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid Gram iteration budget accepted")
print("Gram spectral Python tests passed (float/double)")
