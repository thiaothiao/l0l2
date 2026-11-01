"""Check the benchmark's native WBCR geometry bridge against analytic fixtures."""
import importlib.util
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from l0l2 import linearmodel as lm

spec = importlib.util.spec_from_file_location(
    "benchmark_spca", Path(__file__).resolve().parents[1] / "tools/benchmark_spca.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)

beta = .01
fixtures = [
    (np.diag([2., 0., 1.]), [4., 0., 1.], [2., 0., .5]),
    (np.array([[1., 1.], [0., 1.]]), [.5, 1.], [.25, .5]),
    (np.array([[1., 1., 0.], [0., 0., 2.], [0., 0., 0.]]), [0., 0., 4.], [0., 0., 4.]),
    (np.array([[1., 0., 1.], [0., 1., 1.]]), [0., 0., 0.], [0., 0., 0.]),
    (np.zeros((4, 3)), [0., 0., 0.], [0., 0., 0.]),
    (np.diag([1., 1e-10]), [1., 1e-20], [.5, 5e-21]),
]
controls = lm.CurvatureSelectionOptionsd()
controls.beta = beta
for design, expected_d, expected_q in fixtures:
    q, geometry = benchmark.wbcr_geometry(lm, design, beta)
    np.testing.assert_allclose(geometry["d"], expected_d, rtol=1e-12, atol=0)
    np.testing.assert_allclose(q, expected_q, rtol=1e-12, atol=0)
    k = np.count_nonzero(expected_d)
    assert geometry["k"] == k
    assert geometry["degenerate_bcr"] == (k == 0)
    if k:
        legacy = lm.LegacyCurvatureSelectord(np.array(geometry["weights"])).select(
            design, np.zeros(len(design)), controls)
        np.testing.assert_allclose(q, legacy.q, rtol=1e-12, atol=0)
        np.testing.assert_allclose(beta + q, legacy.coefficients.kappa, rtol=1e-12)
    else:
        assert geometry["weights"] is None
        np.testing.assert_array_equal(q, np.zeros(design.shape[1]))
    scaled, scaled_geometry = benchmark.wbcr_geometry(lm, 2 * design, beta)
    np.testing.assert_allclose(scaled, 4 * q, rtol=1e-12, atol=0)
    assert scaled_geometry["weights"] == geometry["weights"]

# At delta=0 curvature does not change the ridge solution. Use a coupled
# two-feature design and a direct linear solve as an independent expectation.
design = np.array([[1., 1.], [0., 1.]])
q, _ = benchmark.wbcr_geometry(lm, design, beta)
options = lm.SPCAOptionsd(beta=beta, delta=0, components=2, maximumIterations=1)
options.initialU = np.eye(2)
result = lm.SPCAd(options, engine=lm.SPCAEngine.WBCR, kappa=beta + q).fit_factor(design)
gram = design.T @ design
np.testing.assert_allclose(result.B, np.linalg.solve(gram + beta * np.eye(2), gram), atol=1e-8)

# All columns are redundant: the requested construction is q=0, hence the
# WBCR facade must retain exactly the BCR optimization problem.
design = fixtures[3][0]
q, geometry = benchmark.wbcr_geometry(lm, design, beta)
options = lm.SPCAOptionsd(beta=beta, delta=.4, components=2, maximumIterations=3)
options.initialU = np.eye(3, 2)
bcr = lm.SPCAd(options).fit_factor(design)
wbcr = lm.SPCAd(options, engine=lm.SPCAEngine.WBCR, kappa=beta + q).fit_factor(design)
assert bcr.status == wbcr.status and bcr.supports == wbcr.supports
np.testing.assert_allclose(wbcr.B, bcr.B, atol=1e-13)
np.testing.assert_allclose(wbcr.U, bcr.U, atol=1e-13)
np.testing.assert_allclose(wbcr.objectiveUpper, bcr.objectiveUpper, atol=1e-13)
print("WBCR benchmark bridge passed: six analytic fixtures, scaling, legacy equivalence, ridge and q=0 BCR")

# Native radial OTR reaches H's diagonal on orthogonal data. Its derived q is
# the design diagonal, rather than the uniform-weight WBCR diagonal.
design = np.diag([2., 1.])
kappa, geometry = benchmark.otr_geometry(lm, design, beta)
np.testing.assert_allclose(kappa, [4.01, 1.01], atol=1e-13)
np.testing.assert_allclose(geometry["q"], [4., 1.], atol=1e-13)
assert geometry["kind"] == "otr-fixed-radial" and not geometry["mathematically_certified"]
validation = lm.DenseKappaValidatord().validate(design, kappa, beta)
assert validation.status == lm.CurvatureFeasibility.FeasibleWithinTolerance
options = lm.SPCAOptionsd(beta=beta, delta=0, components=2, maximumIterations=1)
options.initialU = np.eye(2)
otr = lm.SPCAd(options, engine=lm.SPCAEngine.OTR, kappa=kappa).fit_factor(design)
np.testing.assert_allclose(otr.B, np.diag([4 / 4.01, 1 / 1.01]), atol=1e-8)
print("OTR radial geometry, numerical admissibility and ridge endpoint passed")
