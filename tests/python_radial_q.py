"""Radial q/total-kappa domains through the existing float/double Python APIs."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from l0l2 import linearmodel as lm


def rejects(operation):
    try:
        operation()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("Expected invalid radial domain rejection")


checks = 0
for suffix, dtype, tolerance in (("f", np.float32, 4e-4), ("d", np.float64, 2e-8)):
    def cls(name):
        return getattr(lm, name + suffix)

    beta, delta = .7, .6
    # Production QR geometry must obey the same transformations as analytic d.
    r = .4
    for singular in (False, True):
        base = np.array([[1, r], [0, np.sqrt(1-r*r)]])
        expected_d = np.full(2, 1-r*r)
        if singular:
            extended = np.zeros((3, 4))
            extended[:2, :2] = base
            extended[2, 2:] = 1
            base = extended
            expected_d = np.r_[expected_d, 0., 0.]
        v = np.arange(1., base.shape[0]+1)
        U = np.eye(len(v))-2*np.outer(v, v)/(v@v)
        scales = np.linspace(.5, 2., base.shape[1])
        scales[::2] *= -1
        variants = [(base, expected_d), (U@base, expected_d),
                    (.25*base, .25**2*expected_d), (-3*base, 9*expected_d),
                    (base*scales, expected_d*scales**2),
                    (base[:, ::-1], expected_d[::-1])]
        for transformed, target_d in variants:
            matrix = np.asarray(transformed, dtype=dtype)
            singular_values = np.linalg.svd(matrix, compute_uv=False)
            rank_cutoff = 10*np.finfo(dtype).eps*max(matrix.shape)*singular_values[0]
            rank = np.count_nonzero(singular_values > rank_cutoff)
            assert rank == (3 if singular else 2)
            geometry = cls("LegacyCurvatureSelector")(
                np.full(matrix.shape[1], 1/matrix.shape[1], dtype=dtype)).select(
                    matrix, np.zeros(matrix.shape[0], dtype=dtype), cls("CurvatureSelectionOptions")())
            np.testing.assert_allclose(geometry.q*matrix.shape[1], target_d, atol=tolerance, rtol=tolerance)
            boundary_q = np.asarray(target_d/(1+abs(r)), dtype=dtype)
            assert cls("DenseCurvatureValidator")().validate(matrix, boundary_q).status == lm.CurvatureFeasibility.FeasibleWithinTolerance
            gram = matrix.astype(np.float64).T@matrix.astype(np.float64)
            boundary = gram-np.diag(boundary_q.astype(np.float64))
            nullity = np.count_nonzero(np.abs(np.linalg.eigvalsh(boundary)) <= tolerance*max(1., np.linalg.norm(gram)))
            assert nullity == matrix.shape[1]-rank+1
            checks += 1
    for nonzero in (0, 1):
        placed_zero = np.zeros((1, 2), dtype=dtype)
        placed_zero[0, nonzero] = 1
        geometry = cls("LegacyCurvatureSelector")(np.full(2, .5, dtype=dtype)).select(
            placed_zero, np.ones(1, dtype=dtype), cls("CurvatureSelectionOptions")())
        expected = np.zeros(2)
        expected[nonzero] = .5
        np.testing.assert_allclose(geometry.q, expected, atol=tolerance)
        active_weights = np.zeros(2, dtype=dtype)
        active_weights[nonzero] = 1
        active = cls("LegacyCurvatureSelector")(active_weights).select(
            placed_zero, np.ones(1, dtype=dtype), cls("CurvatureSelectionOptions")())
        np.testing.assert_allclose(active.q, 2*expected, atol=tolerance)
        checks += 1
    for r in (0., .4, -.4):
        A = np.array([[1, r], [0, np.sqrt(1-r*r)]], dtype=dtype)
        b = np.array([1.2, -.3], dtype=dtype)
        d = np.full(2, 1-r*r, dtype=dtype)
        cmax = 1/(1+abs(r))
        previous_fixed_value = -np.inf
        for c in (0., .5, .99*cmax, cmax, 1.01*cmax):
            q = np.asarray(c*d, dtype=dtype)
            validation = cls("DenseCurvatureValidator")().validate(A, q)
            param = cls("DirectQWeightedBCRParam")(beta=beta, delta=delta, q=q)
            param.absoluteTolerance = param.relativeTolerance = tolerance/20
            if c > 1.005*cmax:
                assert validation.status == lm.CurvatureFeasibility.Infeasible
                rejects(lambda: cls("DirectQWeightedBCRRegressor")(param).solve(A, b))
                rejects(lambda: cls("makeCurvatureCoefficients")(A, b, q, beta))
            else:
                assert validation.status == lm.CurvatureFeasibility.FeasibleWithinTolerance
                point = cls("DirectQWeightedBCRRegressor")(param).solve(A, b)
                assert point.status == lm.CurvatureSolveStatus.Converged
                np.testing.assert_array_equal(point.coefficients.q, q)
                np.testing.assert_allclose(point.coefficients.kappa, beta+q, atol=tolerance)
                x = point.solution.x.astype(np.float64)
                rho = beta*delta*delta
                value = np.sum((A@x-b)**2) + beta*np.sum(x*x)
                value += np.sum(rho-np.maximum(0, np.sqrt(rho)-np.sqrt(beta+q)*np.abs(x))**2)
                np.testing.assert_allclose(point.evaluation.relaxationPrimal, value, atol=tolerance)
                assert point.evaluation.numericalDualEstimate <= value+tolerance
                fixed = point.solution
                fixed.x = np.array([.1, -.2], dtype=dtype)
                evaluated = cls("evaluateCurvature")(A, b, point.coefficients, fixed, beta)
                fixed_x = fixed.x.astype(np.float64)
                fixed_value = np.sum((A@fixed_x-b)**2)+beta*np.sum(fixed_x*fixed_x)
                fixed_value += np.sum(rho-np.maximum(0, np.sqrt(rho)-np.sqrt(beta+q)*np.abs(fixed_x))**2)
                np.testing.assert_allclose(evaluated.relaxationPrimal, fixed_value, atol=tolerance)
                assert evaluated.relaxationPrimal >= previous_fixed_value-tolerance
                previous_fixed_value = evaluated.relaxationPrimal
                if c == .5:
                    weighted = cls("WeightedBCRRegressor")(cls("WeightedBCRRegressorParam")(
                        weights=np.full(2, .5, dtype=dtype), beta=beta, delta=delta,
                        tolerance=tolerance/20)).solve(A, b)
                    np.testing.assert_allclose(weighted.solution.x, x, atol=tolerance)
            checks += 1

    # Independent H solve oracle; residual d vanishes on this redundant design.
    A = np.array([[1, 0, 1], [0, 1, 1]], dtype=dtype)
    H = A.astype(np.float64).T@A.astype(np.float64)+beta*np.eye(3)
    solved = np.linalg.solve(H, np.eye(3))
    np.testing.assert_allclose(H@solved, np.eye(3), atol=1e-12)
    eta = 1/np.diag(solved)
    normalized = np.sqrt(eta)[:, None]*solved*np.sqrt(eta)[None, :]
    cmax = 1/np.linalg.eigvalsh(normalized)[-1]
    for c in (0., .5*cmax, cmax, 1.01*cmax):
        kappa = np.asarray(c*eta, dtype=dtype)
        validation = cls("DenseKappaValidator")().validate(A, kappa, beta)
        expected = lm.CurvatureFeasibility.Infeasible if c > 1.005*cmax else lm.CurvatureFeasibility.FeasibleWithinTolerance
        assert validation.status == expected
        checks += 1

print(f"Radial Python domains, weighted bridges and original scaling passed: {checks} float/double cases")
