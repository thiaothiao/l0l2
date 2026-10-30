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


def expect_error(error, action):
    try:
        action()
    except error:
        return
    raise AssertionError(f'Expected {error.__name__}')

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
    weighted_param = getattr(linearmodel, 'WeightedBCRRegressorParam' + suffix)
    weighted_type = getattr(linearmodel, 'WeightedBCRRegressor' + suffix)
    lasso_param = getattr(linearmodel, 'LASSORegressorParam' + suffix)
    lasso_type = getattr(linearmodel, 'LASSORegressor' + suffix)
    elastic_param = getattr(linearmodel, 'ELASTICNETRegressorParam' + suffix)
    elastic_type = getattr(linearmodel, 'ELASTICNETRegressor' + suffix)
    ridge_types = [getattr(linearmodel, name + suffix) for name in
                   ('LDLTL2Regressor', 'QRL2Regressor', 'PCGL2Regressor')]
    lasso_type(lasso_param())
    elastic_type(elastic_param())
    expect_error(ValueError, lambda: lasso_param(gamma=-1))
    expect_error(ValueError, lambda: elastic_param(beta=-1))
    for ridge_type in ridge_types:
        ridge_type()
        expect_error(ValueError, lambda: ridge_type(beta=0))
    if np is not None:
        dtype = np.float32 if suffix == 'f' else np.float64
        tolerance = 1e-6 if suffix == 'f' else 1e-11
        a = np.asfortranarray(np.eye(3, dtype=dtype))
        b = np.array([2, -0.7, 0.1], dtype=dtype)
        result = solver.fit(a, b)
        np.testing.assert_allclose(result.x, [2 / 1.7, -0.28, 0], atol=2e-4)
        np.testing.assert_allclose(result.grad, a.T @ (a @ result.x - b), atol=2e-4)

        weights = np.array([0.2, 0.3, 0.5], dtype=dtype)
        params = weighted_param(weights=weights, delta=0.6, beta=0.7)
        weights[:] = 0
        copy = params.weights
        copy[:] = 0
        np.testing.assert_allclose(params.weights, [0.2, 0.3, 0.5], atol=1e-7)
        expect_error(AttributeError, lambda: setattr(params, 'weights', copy))
        expect_error(ValueError, lambda: weighted_param(np.array([0.2, 0.2], dtype=dtype)))
        weights = params.weights
        kappa = 0.7 + weights
        threshold = 0.6 * np.sqrt(0.7 * kappa)
        tau = 0.6 * np.sqrt(0.7 / kappa)
        weighted_expected = np.where(np.abs(b) <= threshold, 0,
            np.where(np.abs(b) >= 1.7 * tau, b / 1.7,
                     (b - np.sign(b) * threshold) / (1 - weights)))
        for strategy in (linearmodel.SequentialFromZeroSolution,
                         linearmodel.SequentialFromL2Solution, linearmodel.Parallel):
            controls = dict(strategy=strategy, tolerance=tolerance, innerEpsilon=tolerance)
            models = (
                (weighted_type(weighted_param(weights, delta=0.6, beta=0.7, **controls)), weighted_expected, 0.6),
                (lasso_type(lasso_param(gamma=0.5, **controls)), [1.75, -0.45, 0], 0),
                (elastic_type(elastic_param(gamma=0.5, beta=0.7, **controls)),
                 np.array([1.75, -0.45, 0]) / 1.7, 0),
            )
            for model, expected, delta in models:
                for repeat in range(2):
                    result = model.fit(matData=a, vectData=b)
                    assert isinstance(result, getattr(linearmodel, 'Solution' + suffix))
                    np.testing.assert_allclose(result.x, expected, atol=2e-4)
                    np.testing.assert_allclose(result.grad, a.T @ (a @ result.x - b), atol=2e-4)
                    assert abs(result.delta - delta) < 1e-6
                    assert np.isfinite(result.dualityGap) and result.dualityGap >= 0
                expect_error(ValueError, lambda: model.fit(a, b[:2]))
                invalid = a.copy()
                invalid[0, 0] = np.nan
                expect_error(ValueError, lambda: model.fit(invalid, b))

        centered_design = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=dtype, order='F')
        truth = np.array([2, -1], dtype=dtype)
        target = centered_design @ truth + 3
        bb_param_type = getattr(linearmodel, 'SimpleBranchAndBoundParam' + suffix)
        bb_solver_type = getattr(linearmodel, 'SimpleBranchAndBound' + suffix)
        bb_controls = param_type(delta=0.6, beta=0.7, tolerance=tolerance)
        bb = bb_solver_type(bb_param_type(bb_controls, localEpsilon=1.0))
        sparse_result = bb.fit(a, b)
        sparse_expected = np.where(b * b / 1.7 > 0.7 * 0.6**2, b / 1.7, 0)
        np.testing.assert_allclose(sparse_result.x, sparse_expected, atol=2e-4)
        sparse_objective = (np.sum((a @ sparse_result.x - b)**2)
                            + 0.7 * np.sum(sparse_result.x**2)
                            + 0.7 * 0.6**2 * np.count_nonzero(sparse_result.x))
        np.testing.assert_allclose(bb.objectiveValue(a, b, sparse_result), sparse_objective, atol=2e-4)
        initial_bb = bb_solver_type(bb_param_type(
            param_type(delta=0.6, beta=0.7, hasIntercept=True), maximumNumberOfIterations=0))
        initial_result = initial_bb.fit(centered_design, target)
        np.testing.assert_array_equal(initial_result.x, np.zeros(2))
        np.testing.assert_allclose(initial_result.intercept, 3, atol=2e-4)
        intercept_models = (
            weighted_type(weighted_param(np.array([0.4, 0.6], dtype=dtype), delta=0.6,
                                         beta=0.7, hasIntercept=True, tolerance=tolerance)),
            lasso_type(lasso_param(gamma=0.5, hasIntercept=True, tolerance=tolerance)),
            elastic_type(elastic_param(gamma=0.5, beta=0.7, hasIntercept=True, tolerance=tolerance)),
        )
        for model in intercept_models:
            result = model.fit(centered_design, target)
            np.testing.assert_allclose(result.intercept, 3, atol=2e-4)
            np.testing.assert_allclose(result.grad,
                centered_design.T @ (centered_design @ result.x + result.intercept - target), atol=2e-4)

        for ridge_type in ridge_types:
            ridge = ridge_type(beta=0.7)
            result = ridge.fit(matData=a, vectData=b)
            np.testing.assert_allclose(result.x, b / 1.7, atol=2e-4)
            result = ridge_type(beta=0.7, hasIntercept=True).fit(centered_design, target)
            np.testing.assert_allclose(result.x, (2 / 2.7) * truth, atol=2e-4)
            np.testing.assert_allclose(result.intercept, 3, atol=2e-4)
            expect_error(ValueError, lambda: ridge.fit(a, b[:2]))
        pcg = ridge_types[-1](beta=0.7)
        np.testing.assert_allclose(pcg.fit(a, b, epsilon=tolerance, maxNumberOfIterations=1000).x,
                                   b / 1.7, atol=2e-4)
        expect_error(ValueError, lambda: pcg.fit(a, b, epsilon=0))
        expect_error(ValueError, lambda: pcg.fit(a, b, maxNumberOfIterations=0))
        mismatch = weighted_type(weighted_param(np.array([0.4, 0.6], dtype=dtype)))
        expect_error(ValueError, lambda: mismatch.fit(a, b))

print("Python module smoke test passed" + ("; NumPy fit skipped (not installed)" if np is None else ""))
