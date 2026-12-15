"""Cardinality/loss summaries for fixed convex-relaxation paths, both scalars."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import l0l2

lm = l0l2.linearmodel
for suffix, dtype, tolerance in (("f", np.float32, 4e-4), ("d", np.float64, 2e-10)):
    def cls(name):
        return getattr(lm, name + suffix)

    assert not hasattr(cls("OTRContinuationResult"), "solutionsByCardinality")
    a = np.vstack((np.eye(3), -np.eye(3))).astype(dtype)
    b = a @ np.array([1, 2, 3], dtype=dtype) + dtype(2.5)
    options = cls("PathOptions")()
    options.beta = .7
    options.withIntercept = True
    options.strategy = lm.Strategy.SequentialFromL2Solution
    options.tolerance = 2e-6 if suffix == "f" else 1e-10
    for solver in (cls("BCRNEW")(options),
                   cls("WBCRKSI")(np.full(3, 1 / 3, dtype=dtype), options),
                   cls("WBCRKSIQ")(np.zeros(3, dtype=dtype), options),
                   cls("OTRKSI")(np.full(3, .5, dtype=dtype), options)):
        result = solver.fit(a, b)
        assert result.fullPath
        groups = result.solutionsByCardinality(a, b)
        assert set(groups) == {0, 1, 2, 3}
        for k, group in groups.items():
            assert group.cardinality == k and group.segments
            np.testing.assert_allclose(group.beta, .7, rtol=tolerance)
            for extremum in (group.minimum, group.maximum):
                point = extremum.solution if extremum.attained else extremum.limit
                loss = np.linalg.norm(a @ point.x + point.intercept - b)**2
                np.testing.assert_allclose(loss, extremum.loss, atol=tolerance, rtol=tolerance)
                if extremum.attained:
                    assert np.count_nonzero(point.x) == k
                else:
                    assert extremum.solution is None
            for extremum in (group.minimumRegularized, group.maximumRegularized):
                point = extremum.solution if extremum.attained else extremum.limit
                loss = (np.linalg.norm(a @ point.x + point.intercept - b)**2
                        + group.beta * np.linalg.norm(point.x)**2)
                np.testing.assert_allclose(loss, extremum.loss, atol=tolerance, rtol=tolerance)
                if extremum.attained:
                    assert np.count_nonzero(point.x) == k
                else:
                    assert extremum.solution is None
            for piece in group.segments:
                samples = [0., .13, .5, .87, 1.]
                for t in samples:
                    if (t == 0 and not piece.beginClosed) or (t == 1 and not piece.endClosed):
                        continue
                    x = (1 - t) * piece.begin.x + t * piece.end.x
                    intercept = (1 - t) * piece.begin.intercept + t * piece.end.intercept
                    assert np.count_nonzero(x) == k
                    loss = np.linalg.norm(a @ x + intercept - b)**2
                    assert loss >= group.minimum.loss - tolerance
                    assert loss <= group.maximum.loss + tolerance
                    regularized = loss + group.beta * np.linalg.norm(x)**2
                    assert regularized >= group.minimumRegularized.loss - tolerance
                    assert regularized <= group.maximumRegularized.loss + tolerance
                if piece.sourceSegment is not None:
                    source = result.curve if piece.sourceInCurve else result.segments
                    assert piece.sourceSegment < len(source)
        assert any(np.isinf(piece.deltaUpper) for piece in groups[0].segments)
        # The maximal-cardinality loss grows until a coefficient first hits zero.
        # Check every non-attainment explicitly; a different cardinality limit is valid.
        for group in groups.values():
            if not group.maximum.attained:
                assert np.count_nonzero(group.maximum.limit.x) != group.cardinality
        copied = groups[3].minimum.solution
        copied.x = np.full(3, 999, dtype=dtype)
        assert np.max(result.ridgePlateau.x) < 999
        heldout = result.solutionsByCardinality(a, np.zeros(6, dtype=dtype), zeroTolerance=1e-4)
        assert heldout
        for bad in (-1., float("nan")):
            try:
                result.solutionsByCardinality(a, b, zeroTolerance=bad)
                raise AssertionError("invalid zero tolerance accepted")
            except ValueError:
                pass

    partition_options = cls("PartitionPathOptions")()
    partition_options.path.beta = 1
    partition_options.path.strategy = lm.Strategy.SequentialFromL2Solution
    partition_options.path.tolerance = options.tolerance
    design = np.array([[1, 1], [0, 1]], dtype=dtype)
    response = np.array([1, 3], dtype=dtype)
    states = [lm.CoordinateState.Nonzero, lm.CoordinateState.Unknown]
    node = cls("PartitionContinuation")(partition_options).fit(design, response, states=states)
    groups = node.solutionsByCardinality(design, response)
    assert set(groups) == {1, 2}
    assert any(piece.deltaLower == piece.deltaUpper and abs(piece.begin.delta - 2) < tolerance
               and piece.begin.x[0] == 0 for piece in groups[1].segments)
    assert any(piece.analytic and np.isinf(piece.deltaUpper) for piece in groups[1].segments)
    for k, group in groups.items():
        assert group.beta == 1
        for extremum in (group.minimumRegularized, group.maximumRegularized):
            point = extremum.solution if extremum.attained else extremum.limit
            loss = (np.linalg.norm(design @ point.x + point.intercept - response)**2
                    + np.linalg.norm(point.x)**2)
            np.testing.assert_allclose(loss, extremum.loss, atol=tolerance, rtol=tolerance)
            if extremum.attained:
                assert np.count_nonzero(extremum.solution.x) == k

print("Python inner path cardinality/loss analysis passed (float/double)")
