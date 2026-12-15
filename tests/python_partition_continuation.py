"""Independent scalar/CCD/support checks for the owned partition path API."""
import itertools
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import l0l2

lm = l0l2.linearmodel
for suffix, dtype, tolerance in (("f", np.float32, 3e-3), ("d", np.float64, 3e-7)):
    def cls(name):
        return getattr(lm, name + suffix)

    def compare_segments(path, a, b, kappa, beta, states):
        unknown = np.array([state == lm.CoordinateState.Unknown for state in states])
        selected = np.array([state == lm.CoordinateState.Nonzero for state in states])
        excluded = np.array([state == lm.CoordinateState.Zero for state in states])
        for segment in path.path.segments:
            for t in (0., .37, 1.):
                delta = (1 - t) * segment.begin.delta + t * segment.end.delta
                x = (1 - t) * segment.begin.x + t * segment.end.x
                intercept = (1 - t) * segment.begin.intercept + t * segment.end.intercept
                residual = a @ x + intercept - b
                rho = beta * delta**2
                penalty = rho - np.maximum(0, np.sqrt(beta) * delta - np.sqrt(kappa) * np.abs(x))**2
                value = residual @ residual + beta * (x @ x) + rho * selected.sum() + penalty[unknown].sum()
                param = cls("DirectQWeightedBCRParam")()
                param.beta, param.delta, param.kappa = beta, delta, kappa
                param.absoluteTolerance = param.relativeTolerance = 2e-6 if suffix == "f" else 1e-10
                reference = cls("DirectQWeightedBCRRegressor")(param).solve(a, b, states=states)
                np.testing.assert_allclose(value, reference.evaluation.relaxationPrimal,
                    atol=tolerance, rtol=tolerance)
                gradient = a.T @ residual + beta * x
                scale = 1 + np.linalg.norm(a.T @ b) + beta * np.linalg.norm(x) + delta * np.linalg.norm(np.sqrt(beta * kappa))
                assert np.all(x[excluded] == 0)
                for i in np.flatnonzero(~excluded):
                    if selected[i] or kappa[i] == 0:
                        error = abs(gradient[i])
                    elif abs(x[i]) <= tolerance:
                        error = max(0., abs(gradient[i]) - np.sqrt(beta * kappa[i]) * delta)
                    elif abs(x[i]) >= np.sqrt(beta / kappa[i]) * delta - tolerance:
                        error = abs(gradient[i])
                    else:
                        error = abs(gradient[i] - kappa[i] * x[i] + np.sqrt(beta * kappa[i]) * delta * np.sign(x[i]))
                    assert error <= tolerance * scale

    options = cls("PartitionPathOptions")()
    assert options.path.virtualAlternatives is False
    assert options.path.maximumDirectionUpdates == 32
    assert options.path.directionFirst is False
    assert options.path.extendFirstPositive is False
    options.path.beta = 1
    options.path.strategy = lm.Strategy.SequentialFromL2Solution
    options.path.tolerance = 2e-6 if suffix == "f" else 1e-10
    options.path.relocation = lm.PathRelocation.Exhaustive
    a = np.eye(3, dtype=dtype)
    b = np.array([1, 1, 2], dtype=dtype)
    solver = cls("PartitionContinuation")(options, kappa=np.ones(3, dtype=dtype))
    full = solver.fit(a, b)
    assert full.status == lm.PartitionPathStatus.Complete
    assert full.path.fullPath and not full.unresolved and not full.rigorouslyCertified
    assert full.regimes and all(type(label) is int and 0 <= label <= 5
                               for key in full.regimes for label in key)
    copied_regimes = full.regimes
    next(key for key in copied_regimes if key)[0] = 255
    assert all(label <= 5 for key in full.regimes for label in key)
    # The binding still returns owned integer lists.
    for delta in np.linspace(0, 3, 41):
        # Scalar formula: ridge below |b|/2, then sign(b)*(|b|-delta), then zero.
        expected = np.minimum(np.abs(b) / 2, np.maximum(np.abs(b) - delta, 0)) * np.sign(b)
        point = full.solutionAt(float(delta))
        np.testing.assert_allclose(point.x, expected, atol=tolerance)
        evaluation = solver.evaluateAt(a, b, full, float(delta))
        assert evaluation.normalizedKkt < tolerance
        assert evaluation.fenchelGap < tolerance * (1 + abs(evaluation.relaxationPrimal))
    query = solver.fitAt(a, b, .7)
    assert query.status == lm.PartitionPathStatus.Complete
    assert abs(query.path.solution.delta - .7) < tolerance and not query.path.fullPath
    assert query.solutionAt(1.2) is None
    assert query.solutionAt(3) is not None  # Independently known analytic tail.
    owned = full.sourceKappa
    owned[:] = 999
    assert np.max(full.sourceKappa) == 1
    path_copy = full.path
    point_copy = path_copy.solution
    point_copy.x = np.full(3, 999, dtype=dtype)
    assert np.max(full.solutionAt(0).x) <= 1 + tolerance

    flat_options = cls("PartitionPathOptions")()
    flat_options.path.tolerance = options.path.tolerance
    flat_options.path.strategy = lm.Strategy.SequentialFromL2Solution
    flat_options.path.relocation = lm.PathRelocation.Exhaustive
    scalar = np.ones((1, 1), dtype=dtype)
    response = np.ones(1, dtype=dtype)
    flat = cls("PartitionContinuation")(flat_options, kappa=np.array([2], dtype=dtype)).fit(scalar, response)
    boundary = flat.path.zeroPlateau.delta
    assert flat.evaluateDelta(boundary, lm.PathRepresentative.Interval).ambiguous
    assert flat.solutionAt(boundary) is None
    flat_options.path.delta = boundary
    flat_child = cls("PartitionContinuation")(flat_options, kappa=np.array([2], dtype=dtype)).fitChild(
        scalar, response, flat, states=[lm.CoordinateState.Zero], delta=boundary)
    assert flat_child.status == lm.PartitionPathStatus.Complete and flat_child.path.solution.x[0] == 0

    states = [lm.CoordinateState.Zero, lm.CoordinateState.Nonzero, lm.CoordinateState.Unknown]
    child_options = cls("PartitionPathOptions")()
    child_options.path = options.path
    child_options.path.delta = .7
    child_solver = cls("PartitionContinuation")(child_options, kappa=np.ones(3, dtype=dtype))
    child = child_solver.fitChild(a, b, full, states, .7)
    assert child.status == lm.PartitionPathStatus.Complete and child.corrected
    assert child.identity != full.identity and child.path.solution.x[0] == 0
    evidence = child_solver.evaluateAt(a, b, child, .7)
    assert evidence.normalizedKkt < tolerance and evidence.fenchelGap < tolerance

    options.path.maximumSegments = 1
    partial = cls("PartitionContinuation")(options).fit(a, b)
    assert partial.status == lm.PartitionPathStatus.SegmentLimit and partial.unresolved
    options.path.maximumSegments = 100
    resumed = cls("PartitionContinuation")(options).resume(a, b, partial)
    assert resumed.status == lm.PartitionPathStatus.Complete and resumed.path.fullPath
    np.testing.assert_allclose(resumed.solutionAt(.8).x, full.solutionAt(.8).x, atol=tolerance)

    a = np.array([[1, .4, 0], [0, 1, .3], [.2, 0, 1], [1, -.2, .5], [.3, .7, -.2]], dtype=dtype)
    b = np.array([2, -1, .4, .8, -.3], dtype=dtype)
    options.path.beta = .7
    options.path.workers = 2
    options.path.stopping = lm.PathStoppingMode.FirstPositive
    options.path.directionFirst = True
    options.path.virtualAlternatives = True
    options.path.extendFirstPositive = True
    options.path.blockingAcceleration = False
    weights = np.full(3, 1 / 3, dtype=dtype)
    d = cls("computeProjectedCurvature")(a)
    q = weights * d
    models = ({"weights": weights}, {"q": q}, {"kappa": q + dtype(.7)})
    for execution in (lm.PartitionExecution.ExplicitStates, lm.PartitionExecution.EliminateSelected):
        options.execution = execution
        for model in models:
            path_solver = cls("PartitionContinuation")(options, **model)
            for states in ([lm.CoordinateState.Unknown] * 3,
                           [lm.CoordinateState.Nonzero, lm.CoordinateState.Unknown, lm.CoordinateState.Zero]):
                path = path_solver.fit(a, b, states=states)
                assert path.status == lm.PartitionPathStatus.Complete
                compare_segments(path, a, b, q + dtype(.7), .7, states)
                for delta in (.13, .49, 1.17, 3):
                    param = cls("DirectQWeightedBCRParam")()
                    param.beta, param.delta = .7, delta
                    param.kappa = q + dtype(.7)
                    param.absoluteTolerance = param.relativeTolerance = options.path.tolerance
                    reference = cls("DirectQWeightedBCRRegressor")(param).solve(a, b, states=states)
                    evaluation = path_solver.evaluateAt(a, b, path, delta)
                    np.testing.assert_allclose(evaluation.relaxationPrimal,
                        reference.evaluation.relaxationPrimal, atol=tolerance, rtol=tolerance)
                    assert evaluation.fenchelGap < tolerance * (1 + abs(evaluation.relaxationPrimal))
        for beta in (.01, 2.):
            options.path.beta = beta
            canonical = np.array([.5, 0, .7], dtype=dtype) * dtype(beta)
            path_solver = cls("PartitionContinuation")(options, kappa=canonical)
            for states in ([lm.CoordinateState.Unknown] * 3,
                           [lm.CoordinateState.Nonzero, lm.CoordinateState.Unknown, lm.CoordinateState.Zero]):
                path = path_solver.fit(a, b, states=states)
                assert path.status == lm.PartitionPathStatus.Complete, (
                    suffix, execution, beta, states, path.status, path.message)
                compare_segments(path, a, b, canonical, beta, states)
        options.path.beta = .7

    # Full support enumeration is independent of the relaxation and tree.
    bb = cls("BBOptions")(beta=.7, delta=.8)
    bb.innerTolerance = options.path.tolerance
    bb.absoluteTolerance = bb.relativeTolerance = tolerance
    bb.avoidGram = bb.avoidHessian = True
    exact = float(b @ b)
    for mask in itertools.product((False, True), repeat=3):
        indices = np.flatnonzero(mask)
        if not len(indices):
            continue
        design = a[:, indices].astype(np.float64)
        augmented = np.vstack((design, np.sqrt(.7) * np.eye(len(indices))))
        response = np.concatenate((b, np.zeros(len(indices))))
        x = np.linalg.lstsq(augmented, response, rcond=None)[0]
        value = np.linalg.norm(design @ x - b)**2 + .7 * (x @ x) + .7 * .8**2 * len(indices)
        exact = min(exact, float(value))
    for workers in (1, 2):
        bb.workers = workers
        result = cls("partitionPathBranchAndBound")(a, b, options=bb,
            pathOptions=options, kappa=np.array([.4, .6, 0], dtype=dtype))
        assert result.failures == 0 and not result.rigorouslyCertified
        np.testing.assert_allclose(result.upper, exact, atol=tolerance, rtol=tolerance)
    # Node-local radial models share CCD geometry but remain fixed along delta.
    refinement_options = cls("PartitionPathOptions")()
    refinement_options.path.beta = .7
    refinement_options.path.tolerance = 2e-6 if suffix == "f" else 1e-10
    refinement_options.path.strategy = lm.Strategy.SequentialFromL2Solution
    refinement_options.path.relocation = lm.PathRelocation.Exhaustive
    families = (lm.CCDNodeCurvatureFamily.ProjectedMaximum,
                lm.CCDNodeCurvatureFamily.ProjectedUniformActive,
                lm.CCDNodeCurvatureFamily.RidgeMaximum)
    for family in families:
        refinement_options.refinement.family = family
        refinement_options.refinement.shrinkFraction = .05
        for execution in (lm.PartitionExecution.ExplicitStates,
                          lm.PartitionExecution.EliminateSelected):
            refinement_options.execution = execution
            refined_solver = cls("PartitionContinuation")(refinement_options)
            for states in ([lm.CoordinateState.Unknown] * 3,
                           [lm.CoordinateState.Nonzero, lm.CoordinateState.Unknown,
                            lm.CoordinateState.Zero]):
                refined = refined_solver.fit(a, b, states=states)
                assert refined.status == lm.PartitionPathStatus.Complete
                assert refined.refinementPolicy.family == family
                unknown = np.flatnonzero([state == lm.CoordinateState.Unknown for state in states])
                selected = np.flatnonzero([state == lm.CoordinateState.Nonzero for state in states])
                design = a[:, unknown].astype(np.float64)
                schur = design.T @ design
                if len(selected):
                    paid = a[:, selected].astype(np.float64)
                    cross = paid.T @ design
                    schur -= cross.T @ np.linalg.solve(paid.T @ paid + .7 * np.eye(len(selected)), cross)
                ridge_family = family == lm.CCDNodeCurvatureFamily.RidgeMaximum
                base = schur + (.7 * np.eye(len(unknown)) if ridge_family else 0)
                radial = 1 / np.diag(np.linalg.inv(base))
                scale = 1 / np.sqrt(radial)
                maximum = np.linalg.eigvalsh(base * scale[:, None] * scale[None, :])[0]
                multiplier = (1 / len(unknown) if family == lm.CCDNodeCurvatureFamily.ProjectedUniformActive
                              else maximum)
                expected = (.0 if ridge_family else .7) + .95 * multiplier * radial
                np.testing.assert_allclose(refined.refinement.kappa, expected, atol=tolerance, rtol=tolerance)
                np.testing.assert_allclose(refined.sourceKappa[unknown], expected, atol=tolerance, rtol=tolerance)
                assert np.all(refined.sourceKappa[np.setdiff1d(np.arange(3), unknown)] == 0)
                compare_segments(refined, a, b, refined.sourceKappa, .7, states)
                evidence = refined_solver.evaluateAt(a, b, refined, .49)
                assert evidence.normalizedKkt < tolerance
                assert evidence.fenchelGap < tolerance * (1 + abs(evidence.relaxationPrimal))
                selection_copy = refined.refinement
                controls_copy = refined.refinementPolicy
                controls_copy.family = lm.CCDNodeCurvatureFamily.Disabled
                assert refined.refinementPolicy.family == family
                assert selection_copy.kappa.shape == (len(unknown),)
        bb.workers = 2
        result = cls("partitionPathBranchAndBound")(a, b, options=bb, pathOptions=refinement_options)
        assert result.failures == 0
        np.testing.assert_allclose(result.upper, exact, atol=tolerance, rtol=tolerance)
    refinement_options.refinement.family = lm.CCDNodeCurvatureFamily.ProjectedUniformActive
    refinement_options.execution = lm.PartitionExecution.ExplicitStates
    refinement_options.path.maximumSegments = 1
    partial = cls("PartitionContinuation")(refinement_options).fit(a, b)
    assert partial.status == lm.PartitionPathStatus.SegmentLimit
    refinement_options.path.maximumSegments = 100
    refined_solver = cls("PartitionContinuation")(refinement_options)
    resumed = refined_solver.resume(a, b, partial)
    assert resumed.status == lm.PartitionPathStatus.Complete
    np.testing.assert_array_equal(resumed.sourceKappa, partial.sourceKappa)
    refinement_options.path.delta = .6
    child_solver = cls("PartitionContinuation")(refinement_options)
    states = [lm.CoordinateState.Nonzero, lm.CoordinateState.Unknown, lm.CoordinateState.Zero]
    child = child_solver.fitChild(a, b, resumed, states, .6)
    fresh = child_solver.fit(a, b, states=states)
    np.testing.assert_array_equal(child.sourceKappa, fresh.sourceKappa)
    assert child.corrected and child.sourceKappa[1] > resumed.sourceKappa[1]
    for convention in ({"q": np.ones(3, dtype=dtype)}, {"kappa": np.ones(3, dtype=dtype)},
                       {"weights": np.full(3, 1 / 3, dtype=dtype)}):
        try:
            cls("PartitionContinuation")(refinement_options, **convention)
            raise AssertionError("fixed inputs silently replaced by radial refinement")
        except ValueError:
            pass
    # Zero projection curvatures keep a fixed baseline model even at delta=0.
    edge_options = cls("PartitionPathOptions")()
    edge_options.path.strategy = lm.Strategy.SequentialFromL2Solution
    edge_options.path.tolerance = 2e-6 if suffix == "f" else 1e-10
    edge_options.refinement.family = lm.CCDNodeCurvatureFamily.ProjectedUniformActive
    singular = np.array([[1, 1, 0], [0, 0, 0]], dtype=dtype)
    edge = cls("PartitionContinuation")(edge_options).fitAt(singular, np.array([1, 0], dtype=dtype), 0)
    assert edge.status == lm.PartitionPathStatus.Complete
    assert edge.refinement.activeCount == 0 and edge.refinement.multiplier == 0
    np.testing.assert_array_equal(edge.refinement.d, np.zeros(3, dtype=dtype))
    np.testing.assert_array_equal(edge.sourceKappa, np.ones(3, dtype=dtype))
    edge_options.refinement.family = lm.CCDNodeCurvatureFamily.RidgeMaximum
    edge_options.refinement.shrinkFraction = .9
    orthogonal = np.eye(2, dtype=dtype)
    response = np.array([1, 2], dtype=dtype)
    edge = cls("PartitionContinuation")(edge_options).fit(orthogonal, response)
    assert edge.status == lm.PartitionPathStatus.Complete
    np.testing.assert_allclose(edge.sourceKappa, np.full(2, .2), atol=tolerance)
    assert np.all(edge.path.coefficients.q < 0)
    compare_segments(edge, orthogonal, response, edge.sourceKappa, 1.,
                     [lm.CoordinateState.Unknown] * 2)
    for family in families:
        edge_options.path.beta = .7
        edge_options.refinement.family = family
        edge_options.refinement.shrinkFraction = 0
        frontier = cls("PartitionContinuation")(edge_options).fitAt(a, b, 0)
        assert frontier.status == lm.PartitionPathStatus.Complete and frontier.curvatureFeasible
        assert frontier.refinement is not None
    refinement_options.refinement.family = lm.CCDNodeCurvatureFamily.RidgeMaximum
    try:
        cls("PartitionContinuation")(refinement_options).evaluateAt(a, b, resumed, .6)
        raise AssertionError("changed radial family accepted for an existing path")
    except ValueError:
        pass
    try:
        cls("PartitionContinuation")(options, weights=weights, kappa=np.ones(3, dtype=dtype))
        raise AssertionError("mixed parameter conventions accepted")
    except ValueError:
        pass

print("Python partition continuation passed (float/double)")
