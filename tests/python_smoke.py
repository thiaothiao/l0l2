"""Check extension loading, exception translation, and optional NumPy fitting."""
import sys
from pathlib import Path

if len(sys.argv) > 1:
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))

from l0l2 import linearmodel

try:
    import numpy as np
except ImportError:
    np = None

for suffix in ("f", "d"):
    param_type = getattr(linearmodel, "BCRRegressorParam" + suffix)
    solver_type = getattr(linearmodel, "BCRRegressor" + suffix)
    try:
        param_type(beta=0)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid beta did not raise ValueError")
    solver = solver_type(param_type(delta=0.6, beta=0.7))
    if np is not None:
        a = np.asfortranarray(np.eye(3))
        b = np.array([2, -0.7, 0.1])
        result = solver.fit(a, b)
        np.testing.assert_allclose(result.x, [2 / 1.7, -0.28, 0], atol=2e-4)
        np.testing.assert_allclose(result.grad, a.T @ (a @ result.x - b), atol=2e-4)

print("Python module smoke test passed" + ("; NumPy fit skipped (not installed)" if np is None else ""))
