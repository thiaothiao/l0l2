"""Native regression and linked sklearn results against orthogonal analytic points."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from l0l2 import linearmodel as lm
import regression_reference as reference

args = SimpleNamespace(beta=.01, tol=1e-10, max_sweeps=10000,
                       otr_policy="optimized", otr_iterations=5, otr_gap=1e-6, zeta=.01)
a, b = np.eye(2), np.array([2., -1.])
expected = {"bcr": [2 / 1.01, -.99], "wbcr": [2 / 1.01, -1 / 1.01], "otr": [2 / 1.01, -1 / 1.01]}
for method, point in expected.items():
    x, _, result = reference.fit_native(lm, a, b, method, 1., args)
    np.testing.assert_allclose(x, point, atol=1e-9)
    assert result["usable"] and result["kkt"] < 1e-8
    if method == "otr":
        assert not result["outer_optimum_certified"] and not result["full_domain_optimum_certified"]
args.otr_policy = "radial"
x, _, result = reference.fit_native(lm, a, b, "otr", 1., args)
np.testing.assert_allclose(x, expected["otr"], atol=1e-9)
assert result["otr_policy"] == "fixed-radial"
la, ea, ratio = reference.linked_parameters(args.beta, 1., len(b))
lasso, _, _ = reference.fit_sklearn(a, b, la, 1., args)
en, _, _ = reference.fit_sklearn(a, b, ea, ratio, args)
np.testing.assert_allclose(lasso, [1.99, -.99], atol=1e-10)
np.testing.assert_allclose(en, [1.99 / 1.01, -.99 / 1.01], atol=1e-10)
a, b = np.array([[1., 0., 1.], [0., 1., 1.]]), np.array([1., -2.])
bcr, _, bs = reference.fit_native(lm, a, b, "bcr", .4, args)
wbcr, _, ws = reference.fit_native(lm, a, b, "wbcr", .4, args)
np.testing.assert_allclose(bcr, wbcr, atol=1e-12)
assert bs["status"] == ws["status"] and ws["curvature"]["k"] == 0
print("Native BCR/WBCR/OTR regression, linked sklearn points and q=0 equivalence passed")
