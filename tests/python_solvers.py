"""Validate every least-squares Python solver family, path coverage and certificate scope."""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from l0l2 import linearmodel as lm

try:
    import numpy as np
except ImportError:
    print("Solver matrix tests skipped: NumPy unavailable")
    raise SystemExit(0)


def rejects(error, operation):
    try:
        operation()
    except error:
        return
    raise AssertionError(f"Expected {error.__name__}")


checks = 0
for suffix in ("f", "d"):
    dtype = np.float32 if suffix == "f" else np.float64
    tolerance = 3e-5 if suffix == "f" else 1e-10
    atol = 5e-4 if suffix == "f" else 2e-7

    def cls(name):
        return getattr(lm, name + suffix)

    A = np.eye(3, dtype=dtype)
    b = np.array([2, -.7, .1], dtype=dtype)
    beta, delta = .7, .6
    q = np.array([.2, .1, .05], dtype=dtype)
    params = cls("DirectQWeightedBCRParam")(beta=beta, delta=delta, q=q)
    params.absoluteTolerance = params.relativeTolerance = tolerance
    params.recordHistory = True
    solver = cls("DirectQWeightedBCRRegressor")(params)
    result = solver.solve(A, b)
    assert result.status == lm.CurvatureSolveStatus.Converged
    kappa = beta + q
    threshold = delta * np.sqrt(beta / kappa)
    penalty = delta * np.sqrt(beta * kappa)
    expected = np.where(np.abs(b) <= penalty, 0,
                        np.where(np.abs(b) >= (1 + beta) * threshold, b / (1 + beta),
                                 (b - np.sign(b) * penalty) / (1 - q)))
    np.testing.assert_allclose(result.solution.x, expected, atol=atol)
    np.testing.assert_allclose(solver.fit(A, b).x, expected, atol=atol)
    assert result.evaluation.fenchelGap >= 0 and result.evaluation.normalizedKkt <= tolerance
    assert result.evaluation.certifiedLowerBound is None
    assert result.evaluation.relaxationPrimal <= result.evaluation.originalObjective + atol
    assert result.tiePolicy == "closest-to-current" and result.objectiveHistory
    assert solver.solve(A, b, warm=result).warmStartAccepted
    assert not solver.solve(A, 2*b, warm=result).warmStartAccepted
    seeded = solver.solve(A, 2*b, initial=result.solution.x)
    assert seeded.status == lm.CurvatureSolveStatus.Converged
    edited = result.solution
    edited.x = np.zeros(3, dtype=dtype)
    np.testing.assert_allclose(result.solution.x, expected, atol=atol)
    checks += 5
    centered_A = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=dtype)
    centered_b = centered_A @ np.array([2, -1], dtype=dtype) + dtype(3.5)
    centered_param = cls("DirectQWeightedBCRParam")(beta=beta, delta=.3,
        q=np.zeros(2, dtype=dtype), withIntercept=True)
    centered_param.absoluteTolerance = centered_param.relativeTolerance = tolerance
    centered_result = cls("DirectQWeightedBCRRegressor")(centered_param).solve(centered_A, centered_b)
    np.testing.assert_allclose(centered_result.solution.intercept, 3.5, atol=atol)
    np.testing.assert_allclose(centered_result.solution.grad,
        centered_A.T @ (centered_A @ centered_result.solution.x + centered_result.solution.intercept - centered_b), atol=atol)
    legacy_path = cls("LinearSolver")(cls("LinearSolverParam")(delta=delta, beta=beta)).fit(A, b)
    bcr_reference = cls("BCRRegressor")(cls("BCRRegressorParam")(delta=delta, beta=beta)).fit(A, b)
    np.testing.assert_allclose(legacy_path[-1].x, bcr_reference.x, atol=atol)
    checks += 2

    # Every CCD family now exposes the detailed immutable-worker API.
    coupled = np.array([[1, .9, .2], [.1, 1, .3], [.2, .1, 1]], dtype=dtype)
    for family, penalty in (
        ("BCR", dict(delta=.3, beta=.7)),
        ("LASSO", dict(gamma=.5)),
        ("ELASTICNET", dict(gamma=.5, beta=.7)),
        ("WeightedBCR", dict(weights=np.full(3, 1/3, dtype=dtype), delta=.3, beta=.7)),
    ):
        parameter = cls(family + "RegressorParam")
        regressor = cls(family + "Regressor")
        native = regressor(parameter(**penalty, tolerance=tolerance, recordHistory=True))
        detailed = native.solve(coupled, b)
        assert detailed.status == lm.CoordinateDescentStatus.Converged
        assert detailed.evaluation.normalizedKkt <= tolerance
        assert len(detailed.objectiveHistory) == detailed.sweeps + 1
        np.testing.assert_allclose(native.fit(coupled, b).x, detailed.solution.x, atol=atol)
        warmed = native.solve(coupled, b, warm=detailed)
        assert warmed.warmStartAccepted and warmed.sweeps == 0
        assert not native.solve(coupled, 2*b, warm=detailed).warmStartAccepted
        seeded = native.solve(coupled, b, warm=detailed, initial=detailed.solution.x)
        assert not seeded.warmStartAccepted and seeded.sweeps == 0
        edited = detailed.solution
        edited.x = np.zeros(3, dtype=dtype)
        assert np.linalg.norm(detailed.solution.x) > 0
        # Multiple active correlated coordinates require more than one sweep.
        limited_b = np.array([2, -2, 1], dtype=dtype)
        limited = regressor(parameter(**penalty, tolerance=tolerance,
                                      maximumNumberOfIterations=1, recordHistory=True)).solve(coupled, limited_b)
        assert limited.status == lm.CoordinateDescentStatus.SweepLimit, (suffix, family, limited.status)
        assert limited.sweeps == 1 and len(limited.objectiveHistory) == 2
        rejects(ValueError, lambda: native.solve(coupled, b, initial=np.ones(2, dtype=dtype)))
        states = [lm.CoordinateState.Zero, lm.CoordinateState.Nonzero, lm.CoordinateState.Unknown]
        if family in ("BCR", "WeightedBCR"):
            restricted = native.solve(coupled, b, states=states)
            assert restricted.solution.x[0] == 0
            assert not native.solve(coupled, b, warm=restricted).warmStartAccepted
        else:
            rejects(ValueError, lambda: native.solve(coupled, b, states=states))
        huge = np.full(3, np.finfo(dtype).max/4, dtype=dtype)
        assert native.solve(coupled, huge).status == lm.CoordinateDescentStatus.NumericalFailure
        rejects(RuntimeError, lambda: native.fit(coupled, huge))
        checks += 8

    canonical = cls("DirectQWeightedBCRParam")(beta=beta, delta=delta, kappa=np.zeros(3, dtype=dtype))
    canonical.absoluteTolerance = canonical.relativeTolerance = tolerance
    ridge = cls("CanonicalBCRRegressor")(canonical).solve(A, b)
    np.testing.assert_allclose(ridge.solution.x, b/(1+beta), atol=atol)
    assert np.all(ridge.coefficients.q < 0) and not ridge.coefficients.finitePositiveThresholds
    assert cls("DenseKappaValidator")().validate(A, np.zeros(3, dtype=dtype), beta).status == lm.CurvatureFeasibility.FeasibleWithinTolerance
    assert cls("DenseCurvatureValidator")().validate(A, -np.ones(3, dtype=dtype)).status == lm.CurvatureFeasibility.Infeasible
    rejects(ValueError, lambda: cls("DirectQWeightedBCRRegressor")(
        cls("DirectQWeightedBCRParam")(q=-np.ones(3, dtype=dtype))).solve(A, b))
    checks += 3

    # beta=9, kappa=25 and delta=4 give exactly representable lambda=60
    # and correlation=4*15=60 in both precisions.
    flat = cls("DirectQWeightedBCRParam")(beta=9, delta=4, q=np.full(1, 16, dtype=dtype))
    flat.absoluteTolerance = flat.relativeTolerance = tolerance
    for policy, expected_value, label in ((lm.CurvatureTiePolicy.Closest, 0, "closest-to-current"),
                                          (lm.CurvatureTiePolicy.Zero, 0, "zero"),
                                          (lm.CurvatureTiePolicy.Threshold, 2.4, "threshold"),
                                          (lm.CurvatureTiePolicy.Midpoint, 1.2, "midpoint")):
        tied = cls("DirectQWeightedBCRRegressor")(flat, tie=policy).solve(
            np.full((1, 1), 4, dtype=dtype), np.full(1, 15, dtype=dtype), initial=np.array([-1], dtype=dtype))
        np.testing.assert_allclose(tied.solution.x, [expected_value], atol=atol)
        assert tied.tiePolicy == label
        checks += 1

    coeff = cls("makeCurvatureCoefficients")(A, b, q, beta)
    evaluated = cls("evaluateCurvature")(A, b, coeff, result.solution, beta)
    np.testing.assert_allclose(evaluated.relaxationPrimal, result.evaluation.relaxationPrimal, atol=atol)
    refit = cls("refitCurvatureSupport")(A, b, result.solution.x, beta, beta*delta*delta)
    summary = cls("summarizeCurvatureBounds")(evaluated, refit=refit)
    assert summary.gapEstimate is not None and not summary.gapRigorouslyCertified
    assert summary.certifiedLowerBound is None
    zero_point = cls("Solution")(3)
    cert = cls("bcrCertificate")(np.zeros((2, 3), dtype=dtype), np.zeros(2, dtype=dtype),
        cls("BCRRegressorParam")(delta=delta, beta=beta), zero_point,
        [lm.CoordinateState.Nonzero, lm.CoordinateState.Zero, lm.CoordinateState.Zero])
    np.testing.assert_allclose(cert.primal, beta*delta*delta, atol=atol)
    assert cert.absoluteGap == 0 and cert.numericalDualEstimate == cert.primal
    selection_options = cls("CurvatureSelectionOptions")()
    selection_options.beta, selection_options.delta = beta, delta
    selection_options.innerTolerance = tolerance
    selection_options.maximumIterations = 5
    selected = cls("FixedCurvatureSelector")(q).select(A, b, selection_options)
    assert selected.status == lm.CurvatureSelectionStatus.Selected
    legacy = cls("LegacyCurvatureSelector")(np.full(3, 1/3, dtype=dtype)).select(A, b, selection_options)
    np.testing.assert_allclose(legacy.q, np.full(3, 1/3), atol=atol)
    assert cls("OrthogonalCurvatureSelector")().select(A, b).status == lm.CurvatureSelectionStatus.Selected
    assert cls("projectedCurvatureSelect")(A, b, selection_options).status == lm.CurvatureSelectionStatus.Unsupported
    projected = cls("projectedCurvatureSelect")(A, b, selection_options,
                                               backend=lm.CurvatureProjectionBackend.Orthogonal)
    assert projected.status not in (lm.CurvatureSelectionStatus.Unsupported, lm.CurvatureSelectionStatus.Infeasible)
    assert np.all(projected.q >= 0) and np.all(projected.q <= 1+atol)
    samples = []
    for rho, lower in ((0, 0), (1, 1)):
        sample = cls("CurvatureLowerSample")()
        sample.rho, sample.lower = rho, lower
        sample.status = lm.CurvatureCertificateStatus.ExternallyCertified
        sample.source = "test external assertion"
        samples.append(sample)
    curve = cls("CurvatureLowerCurve")(samples)
    assert curve.evaluate(2) is None
    np.testing.assert_allclose(curve.evaluate(.5).lower, .5, atol=atol)
    assert curve.evaluate(.5).status == lm.CurvatureCertificateStatus.NumericalEstimate
    checks += 9

    path_options = cls("PathOptions")(beta=beta)
    assert path_options.avoidGram is False
    assert path_options.virtualAlternatives is False
    assert path_options.maximumDirectionUpdates == 32
    assert path_options.directionFirst is False
    assert path_options.extendFirstPositive is False
    path_options.tolerance = tolerance
    path_options.relocation = lm.PathRelocation.Exhaustive
    path_options.stopping = lm.PathStoppingMode.FirstPositive
    path_options.selection = lm.PathSelection.Deterministic
    assert cls("BCRNEW") is cls("BCRKSI")
    constructors = [(cls("BCRNEW"), None, np.zeros(3, dtype=dtype)),
                    (cls("WBCRKSI"), np.full(3, 1/3, dtype=dtype), np.full(3, 1/3, dtype=dtype)),
                    (cls("WBCRKSIQ"), q, q),
                    (cls("OTRKSI"), beta+q, q)]
    for constructor, parameter, direct_q in constructors:
        path_solver = constructor(path_options) if parameter is None else constructor(parameter, path_options)
        full = path_solver.fit(A, b)
        assert full.status == lm.PathStatus.Complete and full.fullPath
        point_params = cls("DirectQWeightedBCRParam")(beta=beta, delta=delta, q=direct_q)
        point_params.absoluteTolerance = point_params.relativeTolerance = tolerance
        point_reference = cls("DirectQWeightedBCRRegressor")(point_params).solve(A, b)
        np.testing.assert_allclose(full.solutionAt(delta).x, point_reference.solution.x, atol=atol)
        np.testing.assert_allclose(full.evaluateDelta(delta, lm.PathRepresentative.Left).value.x,
                                   full.solutionAt(delta).x, atol=atol)
        np.testing.assert_allclose(full.solutionAt(0).x, b/(1+beta), atol=atol)
        assert full.evaluateXi(0) is not None
        assert full.coefficients.dataIdentity == full.dataIdentity
        partial = path_solver.solveAt(A, b, delta)
        assert partial.status == lm.PathStatus.Complete and not partial.fullPath
        np.testing.assert_allclose(partial.solution.delta, delta, atol=atol)
        np.testing.assert_allclose(partial.solution.x, point_reference.solution.x, atol=atol)
        assert partial.solutionAt(.3) is None
        assert path_solver.param.delta < 0
        if constructor is cls("WBCRKSI"):
            np.testing.assert_allclose(full.omega, parameter, atol=atol)
        checks += 2
    path_options.strategy = lm.SequentialFromL2Solution
    path_options.workers = 2
    path_options.selection = lm.PathSelection.Fast
    assert cls("BCRNEW")(path_options).fit(A, b).status == lm.PathStatus.Complete
    path_options.avoidGram = True
    path_options.directionFirst = True
    path_options.virtualAlternatives = True
    path_options.extendFirstPositive = True
    product_path = cls("BCRNEW")(path_options).fit(A, b)
    assert product_path.status == lm.PathStatus.Complete
    assert np.all(np.isfinite(product_path.solutionAt(0).x))
    path_options.avoidGram = False
    path_options.directionFirst = False
    path_options.virtualAlternatives = False
    path_options.extendFirstPositive = False
    # A zero coefficient's gradient changes sign at delta=1.5. Keeping the
    # dictionary's original dual orientation stops there, but full optimality
    # permits the same physical ray down to its ridge contact at delta=1.
    ray_a = np.array([[1, .5], [0, np.sqrt(.75)]], dtype=dtype)
    ray_b = np.array([.25, 15 / (4 * np.sqrt(3))], dtype=dtype)
    ray_options = cls("PathOptions")(beta=1., delta=1.)
    ray_options.tolerance = tolerance
    ray_options.stopping = lm.PathStoppingMode.FirstPositive
    ray_options.strategy = lm.SequentialFromZeroSolution
    ray_options.maximumSegments = 1
    ray_baseline = cls("BCRNEW")(ray_options).fit(ray_a, ray_b)
    assert ray_baseline.status == lm.PathStatus.SegmentLimit
    np.testing.assert_allclose(ray_baseline.segments[0].end.delta, 1.5,
                               atol=100 * tolerance)
    ray_options.extendFirstPositive = True
    ray_extended = cls("BCRNEW")(ray_options).fit(ray_a, ray_b)
    assert ray_extended.status == lm.PathStatus.Complete
    np.testing.assert_allclose(ray_extended.solution.x, [0, 1],
                               atol=100 * tolerance)
    cancellation = lm.CancellationSource()
    path_options.cancellation = cancellation.token()
    assert cancellation.requestStop()
    assert cls("BCRNEW")(path_options).fit(A, b).status == lm.PathStatus.Cancelled
    path_options.cancellation = lm.CancellationToken()
    unsupported = cls("OTRKSI")(np.zeros(3, dtype=dtype), path_options).solveAt(A, b, delta)
    assert unsupported.status == lm.PathStatus.UnsupportedBoundaryPath
    checks += 4

    builder = cls("DenseOTRPolytopeBuilder")()
    built = builder.build(A, beta=1)
    assert built.status == lm.OTRBuildStatus.Built and built.factorizationSolves > 0
    domain = built.polytope
    weights = np.full(domain.size, 1/domain.size, dtype=dtype)
    gradient = np.arange(3, dtype=dtype)
    np.testing.assert_allclose(gradient @ domain.map(weights, .1), weights @ domain.adjoint(gradient, .1), atol=atol)
    assert len(domain.atomKinds) == len(domain.atomProvenance) == domain.size
    outer_options = cls("OTROptions")()
    outer_options.zeta, outer_options.initialStep = .1, 20
    outer_options.maximumIterations = 80
    outer_options.innerTolerance = tolerance
    outer_options.gapTolerance = atol
    outer_options.retainWBCandidates = True
    scalar_A, scalar_b = np.ones((1, 1), dtype=dtype), np.ones(1, dtype=dtype)
    for inner in (lm.InnerSolver.CCD, lm.InnerSolver.Continuation):
        outer = cls("OTROptimizer")(outer_options, inner=inner).solve(scalar_A, scalar_b, beta=1, delta=.7)
        assert outer.lower is not None and outer.bestPoint is not None and outer.originalUpper is not None
        assert outer.retainedWBCR and not outer.fullDomainOptimumCertified
        assert cls("otrScopedGap")(outer.lower, outer.upperContracted) >= -atol
        rejects(ValueError, lambda: cls("otrScopedGap")(outer.lower, outer.upperFullOTR))
        assert outer.lower.scope == lm.OTRDomainScope.ContractedPolytope
        assert outer.bestPoint.inner.evaluation.extraRidge == 0
        assert outer.innerSeconds >= 0 and outer.certificateSeconds >= 0
        checks += 1
    exact_zero = cls("OTROptimizer")(outer_options).solve(scalar_A, np.zeros(1, dtype=dtype), beta=1, delta=.7)
    assert exact_zero.status == lm.OTRSolveStatus.ZeroDataCertified
    kappa_value = cls("otrCurvatureFromThresholds")(np.array([0, 2], dtype=dtype), beta, delta)
    np.testing.assert_allclose(cls("otrThresholdsFromCurvature")(kappa_value, beta, delta), [0, 2], atol=atol)
    checks += 3

    costs = []
    for mask in itertools.product((False, True), repeat=3):
        support = np.array(mask, dtype=bool)
        x = np.zeros(3, dtype=dtype)
        if support.any():
            restricted = A[:, support]
            x[support] = np.linalg.solve(restricted.T @ restricted + beta*np.eye(support.sum()), restricted.T @ b)
        costs.append(np.sum((A@x-b)**2) + beta*np.sum(x*x) + beta*delta*delta*np.count_nonzero(x))
    reference = min(costs)
    bb_options = cls("BBOptions")(beta=beta, delta=delta)
    bb_options.innerTolerance = tolerance
    bb_options.absoluteTolerance = bb_options.relativeTolerance = atol
    bb_options.recordHistory = True
    node_outer = cls("OTROptions")()
    node_outer.maximumIterations = 3
    node_outer.innerTolerance = tolerance
    for family in (lm.BBBoundFamily.BCR, lm.BBBoundFamily.StateBCR, lm.BBBoundFamily.WBCR, lm.BBBoundFamily.StateWBCR, lm.BBBoundFamily.OTR):
        bb = cls("BranchAndBound")(bb_options, bound=family,
            q=q if family in (lm.BBBoundFamily.WBCR, lm.BBBoundFamily.StateWBCR) else None, envelopeOptions=node_outer)
        search = bb.solve(A, b)
        np.testing.assert_allclose(search.upper, reference, atol=atol)
        assert search.lower <= reference + atol and search.history
        assert not search.rigorouslyCertified and search.failures == 0, (suffix, family, search.failures, search.status)
        heuristic = cls("BCRCandidateHeuristic")()
        heuristic.maximumSweeps = 3
        heuristic.maximumRefits = 1
        heuristic.nodePeriod = 1
        heuristic.recordStatistics = True
        bb.candidateHeuristic = heuristic
        bb.useBCRCandidates = True
        enhanced = bb.solve(A, b)
        np.testing.assert_allclose(enhanced.upper, reference, atol=atol)
        assert enhanced.failures == 0 and not enhanced.rigorouslyCertified
        for call in enhanced.auxiliaryHistory:
            assert call.sweeps <= 3 and call.refits <= 1
            assert call.status != lm.HeuristicStatus.Failed
        if family in (lm.BBBoundFamily.BCR, lm.BBBoundFamily.StateBCR):
            assert not enhanced.auxiliaryHistory
        heuristic.maximumSweeps = 0
        bb.candidateHeuristic = heuristic
        skipped = bb.solve(A, b)
        assert skipped.upper == search.upper and skipped.processed == search.processed
        assert not skipped.auxiliaryHistory
        checks += 1
    bb_options.workers = 2
    state_parallel = cls("BranchAndBound")(
        bb_options, bound=lm.BBBoundFamily.StateWBCR, q=q).solve(A, b)
    np.testing.assert_allclose(state_parallel.upper, reference, atol=atol)
    assert state_parallel.failures == 0 and not state_parallel.rigorouslyCertified
    assert state_parallel.lower <= reference + atol
    checks += 1
    parallel = cls("BranchAndBound")(bb_options, inner=lm.InnerSolver.Continuation).solve(A, b)
    np.testing.assert_allclose(parallel.upper, reference, atol=atol)
    bb_options.maximumNodes = 0
    budget = cls("BranchAndBound")(bb_options).solve(A, b)
    assert budget.status == lm.BBSearchStatus.NodeLimit and len(budget.frontier) == 1
    assert len(budget.frontier[0].states) == 3 and budget.frontier[0].states[0] == lm.CoordinateState.Unknown
    bb_options.maximumNodes = 1000
    bb_options.reliability = lm.BBReliability.Strict
    strict = cls("BranchAndBound")(bb_options).solve(A, b)
    assert strict.status == lm.BBSearchStatus.StrictUnresolvedLeaves and strict.frontier
    legacy = cls("SimpleBranchAndBound")(cls("SimpleBranchAndBoundParam")(
        cls("BCRRegressorParam")(delta=delta, beta=beta)))
    detailed = legacy.fitDetailed(A, b)
    np.testing.assert_allclose(detailed.upper, reference, atol=atol)
    np.testing.assert_allclose(legacy.objectiveValue(A, b, detailed.solution), detailed.upper, atol=atol)
    checks += 4

print(f"All solver Python bindings passed; {checks} float/double comparisons and scoped checks")
