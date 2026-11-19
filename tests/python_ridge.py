"""Compare optional sample-space ridge solves to independent augmented least squares."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import numpy as np
from l0l2 import linearmodel as lm

for suffix, dtype, tolerance in (("f", np.float32, 5e-4), ("d", np.float64, 2e-11)):
    rng = np.random.default_rng(191126)
    for m, n in ((7, 3), (3, 7), (4, 4), (1, 9)):
        for singular in (False, True):
            data = rng.normal(size=(m, n)).astype(dtype)
            if singular:
                data[:, 1] = data[:, 0]
            targets = rng.normal(size=m).astype(dtype)
            before, response_before = data.copy(), targets.copy()
            for intercept in (False, True):
                centered = data.astype(np.float64)
                response = targets.astype(np.float64)
                if intercept:
                    centered -= centered.mean(axis=0)
                    response -= response.mean()
                beta = .7
                augmented = np.vstack((centered, np.sqrt(beta) * np.eye(n)))
                reference = np.linalg.lstsq(augmented, np.r_[response, np.zeros(n)], rcond=None)[0]
                offset = targets.mean() - data.mean(axis=0) @ reference if intercept else 0
                for name in ("LDLTL2Regressor", "QRL2Regressor"):
                    cls = getattr(lm, name + suffix)
                    for avoid in (False, True):
                        point = cls(beta=beta, hasIntercept=intercept, avoidGram=avoid).fit(data, targets)
                        np.testing.assert_allclose(point.x, reference, atol=tolerance, rtol=tolerance)
                        np.testing.assert_allclose(point.intercept, offset, atol=tolerance, rtol=tolerance)
                    # Original positional constructor remains valid.
                    old = cls(beta, intercept).fit(data, targets)
                    np.testing.assert_allclose(old.x, reference, atol=tolerance, rtol=tolerance)
                pcg = getattr(lm, "PCGL2Regressor" + suffix)(beta, intercept).fit(
                    data, targets, epsilon=1e-6 if suffix == "f" else 1e-13)
                np.testing.assert_allclose(pcg.x, reference, atol=tolerance, rtol=tolerance)
            np.testing.assert_array_equal(data, before)
            np.testing.assert_array_equal(targets, response_before)
    wide = np.ones((1, 100_000), dtype=dtype)
    for name in ("LDLTL2Regressor", "QRL2Regressor"):
        result = getattr(lm, name + suffix)(beta=.7, avoidGram=True).fit(wide, np.ones(1, dtype=dtype))
        np.testing.assert_allclose(result.x, 1 / (100_000 + .7), atol=0, rtol=8*np.finfo(dtype).eps)
print("Python ridge sample-space comparisons passed in float and double")
