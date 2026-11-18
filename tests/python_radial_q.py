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

    # Public geometry helpers: independent NumPy projection and inverse-diagonal
    # references, with identical centering for d and eta.
    coupled = np.array([[1, .6], [0, .8]], dtype=dtype)
    matrices = [coupled, np.ones((3, 2), dtype=dtype),
                np.zeros((2, 3), dtype=dtype),
                np.array([[1, 0, 1], [0, 1, 0]], dtype=dtype),
                np.array([[1], [2], [4]], dtype=dtype)]
    for matrix in matrices:
        original = matrix.copy()
        for intercept in (False, True):
            design = matrix.astype(np.float64)
            if intercept:
                design -= design.mean(axis=0)
            expected_d = []
            for j in range(design.shape[1]):
                others = np.delete(design, j, axis=1)
                coefficients = np.linalg.lstsq(others, design[:, j], rcond=None)[0]
                expected_d.append(np.linalg.norm(design[:, j] - others @ coefficients)**2)
            hessian = design.T @ design + .7*np.eye(design.shape[1])
            expected_eta = 1/np.diag(np.linalg.solve(hessian, np.eye(len(hessian))))
            actual_d = cls("computeProjectedCurvature")(matrix, intercept)
            actual_eta = cls("computeRidgeCurvature")(matrix, .7, intercept)
            np.testing.assert_allclose(actual_d, expected_d, atol=tolerance, rtol=tolerance)
            np.testing.assert_allclose(actual_eta, expected_eta, atol=tolerance, rtol=tolerance)
            projected_max = cls("computeProjectedCMax")(matrix, actual_d, intercept)
            if np.any(actual_d):
                gram = design.T @ design
                roots = np.sqrt(actual_d.astype(np.float64))
                normalized = roots[:, None]*np.linalg.pinv(gram)*roots[None, :]
                expected_max = 1/np.linalg.eigvalsh(normalized)[-1]
                np.testing.assert_allclose(projected_max, expected_max,
                                           atol=tolerance, rtol=tolerance)
                boundary = gram - projected_max*np.diag(actual_d)
                assert np.linalg.eigvalsh(boundary)[0] >= -tolerance*max(1., np.linalg.norm(gram))
            else:
                assert np.isposinf(projected_max)
            roots = np.sqrt(actual_eta.astype(np.float64))
            normalized = roots[:, None]*np.linalg.solve(hessian, np.eye(len(hessian)))*roots[None, :]
            expected_max = 1/np.linalg.eigvalsh(normalized)[-1]
            ridge_max = cls("computeRidgeCMax")(matrix, actual_eta, .7, intercept)
            np.testing.assert_allclose(ridge_max, expected_max, atol=tolerance, rtol=tolerance)
            boundary = hessian-ridge_max*np.diag(actual_eta)
            assert abs(np.linalg.eigvalsh(boundary)[0]) <= tolerance*max(1., np.linalg.norm(hessian))
            checks += 1
        np.testing.assert_array_equal(matrix, original)
    np.testing.assert_allclose(cls("computeProjectedCurvature")(coupled), [.64, .64],
                               atol=tolerance, rtol=tolerance)
    for invalid in (np.empty((0, 2), dtype=dtype), np.empty((2, 0), dtype=dtype),
                    np.array([[np.nan]], dtype=dtype), np.array([[np.inf]], dtype=dtype)):
        rejects(lambda: cls("computeProjectedCurvature")(invalid))
        rejects(lambda: cls("computeRidgeCurvature")(invalid, .7))
    for invalid_beta in (0, -1, np.nan, np.inf):
        rejects(lambda: cls("computeRidgeCurvature")(coupled, invalid_beta))
        rejects(lambda: cls("computeRidgeCMax")(coupled, np.ones(2, dtype=dtype), invalid_beta))
    for invalid in (np.empty(0, dtype=dtype), np.ones(3, dtype=dtype),
                    np.full(2, -1, dtype=dtype), np.full(2, np.nan, dtype=dtype),
                    np.full(2, np.inf, dtype=dtype)):
        rejects(lambda: cls("computeProjectedCMax")(coupled, invalid))
        rejects(lambda: cls("computeRidgeCMax")(coupled, invalid, .7))
    assert cls("computeProjectedCMax")(np.ones((1, 2), dtype=dtype), np.ones(2, dtype=dtype)) == 0
    assert cls("computeProjectedCMax")(np.zeros((2, 2), dtype=dtype), np.ones(2, dtype=dtype)) == 0
    assert np.isposinf(cls("computeRidgeCMax")(coupled, np.zeros(2, dtype=dtype), .7))
    near = np.eye(2, dtype=dtype)
    near[1, 1] = 40*np.finfo(dtype).eps
    rejects(lambda: cls("computeProjectedCMax")(near, np.ones(2, dtype=dtype)))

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

    # Full OTR: eta comes from H=Q+beta*I, not the possibly zero Q direction d.
    fixtures = [
        ("single", [[2]], 1), ("orthogonal", np.diag([2, 3]), 2),
        ("zero", np.zeros((2, 3)), 3),
        ("correlated+", [[1, .6], [0, .8]], 1),
        ("correlated-", [[1, -.6], [0, .8]], 1),
        ("duplicate", [[1, 1]], 1), ("triplicate", [[1, 1, 1]], 2),
        ("zero column", [[1, 0]], 2),
        ("mixed", [[1, 0, 0], [0, 1, 1]], 1),
        ("wide redundant", [[1, 0, 1], [0, 1, 1]], 1),
    ]
    for ridge in (.1, .7, 3.):
        beta_h = float(dtype(ridge))
        for name, data, nullity in fixtures:
            A = np.asarray(data, dtype=dtype)
            n = A.shape[1]
            H = A.astype(np.float64).T@A.astype(np.float64)+beta_h*np.eye(n)
            solved = np.linalg.solve(H, np.eye(n))
            np.testing.assert_allclose(H@solved, np.eye(n), atol=1e-12)
            eta = 1/np.diag(solved)
            assert np.all(eta > 0), (suffix, name, ridge)
            roots = np.sqrt(eta)
            normalized = roots[:, None]*solved*roots[None, :]
            np.testing.assert_allclose(np.diag(normalized), np.ones(n), atol=1e-12)
            eigenvalues, vectors = np.linalg.eigh(normalized)
            cmax = 1/eigenvalues[-1]
            assert 1/n-1e-12 <= cmax <= 1+1e-12
            witness = np.linalg.solve(H, roots*vectors[:, -1])
            witness /= np.linalg.norm(witness)
            spectral_tol = 128*np.finfo(dtype).eps*n*np.linalg.norm(H)
            b = np.linspace(-.3, .8, A.shape[0], dtype=dtype)
            negative = np.asarray(-.01*eta, dtype=dtype)
            assert cls("DenseKappaValidator")().validate(A, negative, beta_h).status == lm.CurvatureFeasibility.Infeasible
            rejects(lambda: cls("makeKappaCoefficients")(A, b, negative, beta_h))
            checks += 1
            for c in (0., 1/n, .5*cmax, .99*cmax, cmax, 1.01*cmax):
                kappa = np.asarray(c*eta, dtype=dtype)
                validation = cls("DenseKappaValidator")().validate(A, kappa, beta_h)
                residual = H-np.diag(kappa.astype(np.float64))
                spectrum = np.linalg.eigvalsh(residual)
                if c > 1.005*cmax:
                    assert validation.status == lm.CurvatureFeasibility.Infeasible
                    assert spectrum[0] < -spectral_tol
                    assert witness@residual@witness < -spectral_tol
                    rejects(lambda: cls("makeKappaCoefficients")(A, b, kappa, beta_h))
                else:
                    assert validation.status == lm.CurvatureFeasibility.FeasibleWithinTolerance, (suffix, name, ridge, c)
                    model = cls("makeKappaCoefficients")(A, b, kappa, beta_h)
                    np.testing.assert_array_equal(model.kappa, kappa)
                    np.testing.assert_array_equal(model.q, kappa-dtype(beta_h))
                    if c < .995*cmax:
                        assert spectrum[0] > 0
                    if c == cmax:
                        assert np.linalg.norm(residual@witness) <= spectral_tol
                        assert np.count_nonzero(np.abs(spectrum) <= spectral_tol) == nullity, (suffix, name, ridge)
                        for fraction in (0., .01, .2, 1.):
                            original = kappa.copy()
                            shrunk = cls("shrinkTotalCurvature")(kappa, fraction)
                            np.testing.assert_array_equal(kappa, original)
                            interior = H-np.diag(shrunk.astype(np.float64))
                            assert np.linalg.eigvalsh(interior-fraction*H)[0] >= -spectral_tol
                            if fraction > 0:
                                assert np.linalg.eigvalsh(interior)[0] > 0
                            model_shrunk = cls("makeKappaCoefficients")(A, b, shrunk, beta_h)
                            np.testing.assert_array_equal(model_shrunk.kappa, shrunk)
                        double_ridge = np.asarray(kappa+dtype(beta_h), dtype=dtype)
                        assert cls("DenseKappaValidator")().validate(A, double_ridge, beta_h).status == lm.CurvatureFeasibility.Infeasible
                    if c == 0:
                        np.testing.assert_array_equal(model.kappa, np.zeros(n))
                        np.testing.assert_array_equal(model.q, np.full(n, -beta_h, dtype=dtype))
                checks += 1

    # Both endpoint families use total shrink; beta and rho remain fixed.
    A = np.array([[1, 0, 0], [0, 1, 1]], dtype=dtype)
    b = np.array([.8, -.4], dtype=dtype)
    beta_ccd, delta_ccd = .7, .6
    H = A.astype(np.float64).T@A.astype(np.float64)+float(dtype(beta_ccd))*np.eye(3)
    wbcr = np.array([1+dtype(beta_ccd), dtype(beta_ccd), dtype(beta_ccd)], dtype=dtype)
    otr = cls("DenseOTRPolytopeBuilder")().build(A, beta=beta_ccd).polytope.radial
    for endpoint in (wbcr, otr):
        for fraction in (.01, .2, 1.):
            kappa = cls("shrinkTotalCurvature")(endpoint, fraction)
            parameters = cls("DirectQWeightedBCRRegressorParam")(
                kappa=kappa, beta=beta_ccd, delta=delta_ccd)
            parameters.absoluteTolerance = tolerance/50
            parameters.relativeTolerance = tolerance/50
            point = cls("DirectQWeightedBCRRegressor")(parameters).solve(A, b)
            assert point.status == lm.CurvatureSolveStatus.Converged
            np.testing.assert_array_equal(point.coefficients.kappa, kappa)
            assert np.any(point.coefficients.q < 0)
            np.testing.assert_allclose(point.evaluation.beta, beta_ccd, atol=tolerance)
            np.testing.assert_allclose(point.evaluation.rho, beta_ccd*delta_ccd**2, atol=tolerance)
            if fraction == 1:
                np.testing.assert_allclose(point.solution.x,
                                           np.linalg.solve(H, A.T@b), atol=tolerance)
            checks += 1
    valid = np.ones(2, dtype=dtype)
    np.testing.assert_array_equal(cls("shrinkTotalCurvature")(valid),
                                  cls("shrinkTotalCurvature")(valid, .01))
    np.testing.assert_array_equal(cls("shrinkTotalCurvature")(valid, 0), valid)
    np.testing.assert_array_equal(cls("shrinkTotalCurvature")(valid, 1), np.zeros(2))
    for bad_fraction in (-.1, 1.1, np.nan, np.inf, np.finfo(dtype).eps/8):
        rejects(lambda: cls("shrinkTotalCurvature")(valid, bad_fraction))
    for bad_kappa in (np.array([], dtype=dtype), np.array([-1], dtype=dtype),
                      np.array([np.nan], dtype=dtype), np.array([np.inf], dtype=dtype)):
        rejects(lambda: cls("shrinkTotalCurvature")(bad_kappa))

print(f"Radial Python domains, weighted bridges and original scaling passed: {checks} float/double cases")
