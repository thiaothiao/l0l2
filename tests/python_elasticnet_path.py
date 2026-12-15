"""Fixed-ridge gamma continuation: CCD comparisons, queries and owned results."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from l0l2 import linearmodel as lm

for suffix, dtype, tolerance in (("f", np.float32, 2e-3), ("d", np.float64, 3e-7)):
    def cls(name):
        return getattr(lm, name + suffix)

    a = np.array([[1, 1, 0, .2], [0, 0, 1, .1], [.2, .2, .3, 1]], dtype=dtype)
    b = np.array([2, -1, .4], dtype=dtype)
    for direction in (lm.Strategy.SequentialFromZeroSolution, lm.Strategy.SequentialFromL2Solution):
        for workers in (1, 3):
            for selection in (lm.PathSelection.Fast, lm.PathSelection.Deterministic):
                options = cls("ElasticNetPathOptions")(betaPrime=.7)
                options.strategy = direction
                options.workers = workers
                options.selection = selection
                options.blockingAcceleration = workers == 1
                options.tolerance = 2e-6 if suffix == "f" else 1e-10
                options.stopping = lm.PathStoppingMode.FirstPositive
                assert options.selection == selection
                assert options.stopping == lm.PathStoppingMode.FirstPositive
                solver = cls("ElasticNetPath")(options)
                path = solver.fit(a, b)
                assert path.status == lm.ElasticNetPathStatus.Complete, path.message
                assert path.fullPath and path.solution is not None
                np.testing.assert_allclose(path.gammaZero, 2 * np.max(np.abs(a.T @ b)), rtol=1e-6)
                for fraction in (0, .03, .17, .41, .73, .98, 1, 1.5):
                    gamma = path.gammaZero * fraction
                    point = path.solutionAtGamma(gamma)
                    param = cls("ELASTICNETRegressorParam")(
                        gamma=gamma, beta=.7, tolerance=1e-6 if suffix == "f" else 1e-11,
                        maximumNumberOfIterations=100000)
                    reference = cls("ELASTICNETRegressor")(param).fit(a, b)
                    np.testing.assert_allclose(point.x, reference.x, atol=tolerance, rtol=tolerance)
                    loss = np.sum((a @ point.x + point.intercept - b)**2)
                    np.testing.assert_allclose(point.evaluation.loss, loss, atol=tolerance, rtol=tolerance)
                    np.testing.assert_allclose(point.evaluation.primal,
                        loss + .7 * (point.x @ point.x) + gamma * np.abs(point.x).sum(),
                        atol=tolerance, rtol=tolerance)
                    assert abs(point.evaluation.gap) < tolerance * (1 + point.evaluation.primal)
                    assert point.evaluation.normalizedKkt < tolerance
                target = path.gammaZero * .37
                partial = solver.fitAt(a, b, target)
                assert partial.status == lm.ElasticNetPathStatus.Complete and not partial.fullPath
                np.testing.assert_allclose(partial.solution.gamma, target, rtol=1e-6)
                np.testing.assert_allclose(partial.solution.x, path.solutionAtGamma(target).x,
                                           atol=tolerance, rtol=tolerance)
                gap = target / 2 if direction == lm.Strategy.SequentialFromZeroSolution else (target + path.gammaZero) / 2
                assert partial.solutionAtGamma(gap) is None
                assert partial.solutionAtGamma(0) is not None
                assert partial.solutionAtGamma(path.gammaZero * 2) is not None
                copied = path.curve[0].begin.x
                copied[:] = 999
                assert np.max(path.curve[0].begin.x) < 999
                for bad in (-1, float("inf"), float("nan")):
                    for action in (lambda: path.solutionAtGamma(bad), lambda: solver.fitAt(a, b, bad)):
                        try:
                            action()
                            raise AssertionError("invalid gamma accepted")
                        except ValueError:
                            pass

    # Orthogonal path has exact breakpoints at gamma=2 and 6.
    eye = np.eye(2, dtype=dtype)
    response = np.array([3, -1], dtype=dtype)
    for direction in (lm.Strategy.SequentialFromZeroSolution, lm.Strategy.SequentialFromL2Solution):
        options = cls("ElasticNetPathOptions")(betaPrime=1)
        options.strategy = direction
        solver = cls("ElasticNetPath")(options)
        path = solver.fit(eye, response)
        groups = path.solutionsByCardinality(eye, response)
        assert sorted(groups) == [0, 1, 2]
        np.testing.assert_allclose([groups[2].minimumRegularized.loss,
                                   groups[2].maximumRegularized.loss,
                                   groups[1].minimumRegularized.loss,
                                   groups[1].maximumRegularized.loss],
                                  [5, 6, 6, 10], atol=tolerance)
        assert groups[2].beta == 1
        assert groups[2].minimumRegularized.attained
        assert not groups[2].maximumRegularized.attained
        np.testing.assert_allclose([groups[2].minimum.loss, groups[2].maximum.loss,
                                   groups[1].minimum.loss, groups[1].maximum.loss],
                                  [2.5, 5, 5, 10], atol=tolerance)
        assert groups[2].minimum.attained and not groups[2].maximum.attained
        assert groups[1].minimum.attained and not groups[1].maximum.attained
        assert groups[1].maximum.solution is None
        np.testing.assert_allclose(groups[1].maximum.limit.delta, 6, atol=tolerance)
        assert any(s.analytic and np.isinf(s.deltaUpper) for s in groups[0].segments)
        assert all(s.sourceInCurve and not s.relocation for s in groups[1].segments)
        threshold = path.solutionsByCardinality(eye, response, zeroTolerance=.25)
        np.testing.assert_allclose(threshold[1].minimum.loss, 3.625, atol=tolerance)
        np.testing.assert_allclose(threshold[0].minimum.loss, 8.5625, atol=tolerance)
        held = path.solutionsByCardinality(np.array([[1, 0]], dtype=dtype),
                                           np.array([1.25], dtype=dtype))
        np.testing.assert_allclose(held[2].minimum.loss, 0, atol=tolerance)
        np.testing.assert_allclose(held[2].minimum.solution.delta, 1, atol=tolerance)
        copied = groups[2].minimum.solution
        copied.x = np.full(2, 999, dtype=dtype)
        np.testing.assert_allclose(groups[2].minimum.solution.x, [1.5, -.5], atol=tolerance)
        np.testing.assert_allclose(path.solutionAtGamma(0).x, [1.5, -.5], atol=tolerance)
        partial = solver.fitAt(eye, response, 4 if direction == lm.Strategy.SequentialFromZeroSolution else 1)
        partial_groups = partial.solutionsByCardinality(eye, response)
        if direction == lm.Strategy.SequentialFromZeroSolution:
            np.testing.assert_allclose(partial_groups[1].minimum.loss, 7.25, atol=tolerance)
            np.testing.assert_allclose(partial_groups[2].maximum.loss, 2.5, atol=tolerance)
        else:
            assert 1 not in partial_groups
        for bad in (-1, float("nan"), float("inf")):
            try:
                path.solutionsByCardinality(eye, response, bad)
                raise AssertionError("invalid zero tolerance accepted")
            except ValueError:
                pass
        try:
            path.solutionsByCardinality(np.ones((2, 3), dtype=dtype), response)
            raise AssertionError("mismatched design accepted")
        except ValueError:
            pass

    options = cls("ElasticNetPathOptions")(betaPrime=1)
    options.tolerance = 2e-6 if suffix == "f" else 1e-10
    centered = np.vstack((np.eye(3), -np.eye(3))).astype(dtype)
    targets = centered @ np.array([1, 2, 3], dtype=dtype) + dtype(2.5)
    options.withIntercept = True
    path = cls("ElasticNetPath")(options).fit(centered, targets)
    assert path.fullPath
    for segment in path.curve:
        assert segment.begin.gamma < segment.end.gamma
        np.testing.assert_allclose(segment.begin.intercept, 2.5, atol=tolerance)
    constant = cls("ElasticNetPath")(options).fit(centered, np.full(6, 2.5, dtype=dtype))
    assert constant.fullPath and not constant.segments
    np.testing.assert_allclose(constant.solutionAtGamma(10).intercept, 2.5, atol=tolerance)
    constant_groups = constant.solutionsByCardinality(centered, np.full(6, 2.5, dtype=dtype))
    assert list(constant_groups) == [0]
    np.testing.assert_allclose(constant_groups[0].minimum.loss, 0, atol=tolerance)
    source = lm.CancellationSource()
    source.requestStop()
    options.cancellation = source.token()
    assert cls("ElasticNetPath")(options).fit(a, b).status == lm.ElasticNetPathStatus.Cancelled
    options.betaPrime = 0
    try:
        cls("ElasticNetPath")(options)
        raise AssertionError("zero betaPrime accepted")
    except ValueError:
        pass

print("Elastic Net gamma paths passed: float/double CCD, targets, gaps, parallel fallback, ownership")
