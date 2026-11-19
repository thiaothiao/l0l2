"""Partition semantics, index maps and explicit/reduced Python APIs in both precisions."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import numpy as np
from l0l2 import linearmodel as lm

for suffix, dtype, tolerance in (("f", np.float32, 3e-4), ("d", np.float64, 2e-7)):
    def cls(name): return getattr(lm, name + suffix)
    a = np.array([[1,0,2],[0,1,-1],[2,-1,0],[-1,2,1],[1,1,-2]], dtype=dtype)
    b = np.array([2,-1,1,3,-2], dtype=dtype)
    states = [lm.CoordinateState.Nonzero, lm.CoordinateState.Unknown, lm.CoordinateState.Zero]
    mapping = lm.CoordinatePartition(3, states)
    assert mapping.allowed == [0,1] and mapping.undecided == [1]
    assert mapping.originalToAllowed == [0,1,-1] and mapping.originalToUndecided == [-1,0,-1]
    assert cls("BCRRegressor").partitionCapability == lm.PartitionCapability.PaidSupport
    assert cls("WeightedBCRRegressor").partitionCapability == lm.PartitionCapability.PaidSupport
    assert cls("DirectQWeightedBCRRegressor").partitionCapability == lm.PartitionCapability.PaidSupport
    assert cls("LASSORegressor").partitionCapability == lm.PartitionCapability.Unsupported
    options = cls("DirectQWeightedBCRParam")(beta=.7, delta=.6, q=np.zeros(3,dtype=dtype), withIntercept=True)
    options.absoluteTolerance = options.relativeTolerance = 2e-6 if suffix == "f" else 1e-10
    solver = cls("DirectQWeightedBCRRegressor")(options)
    parent = solver.solve(a,b)
    node = solver.solve(a,b,warm=parent,states=states)
    assert node.warmStartAccepted and node.solution.x[2] == 0
    assert node.partitionIdentity == mapping.identity and node.nodeIdentity != parent.nodeIdentity
    assert node.states == states and node.evaluation.certifiedLowerBound is None
    residual = a @ node.solution.x + node.solution.intercept - b
    np.testing.assert_allclose(node.solution.grad, a.T @ residual, atol=tolerance)
    assert node.evaluation.originalObjective <= node.evaluation.paidOriginalObjective + tolerance
    np.testing.assert_allclose(node.evaluation.contactGap,
        node.evaluation.paidOriginalObjective + options.extraRidge*np.sum(node.solution.x**2)
        - node.evaluation.relaxationPrimal, atol=tolerance)
    gradient = cls("curvatureSupergradient")(node.coefficients,node.solution.x,.7,.6,states=states)
    assert gradient[0] == 0 and gradient[2] == 0
    checked = cls("evaluateCurvature")(a,b,node.coefficients,node.solution,.7,withIntercept=True,states=states)
    np.testing.assert_allclose(checked.relaxationPrimal,node.evaluation.relaxationPrimal,atol=tolerance)
    explicit = cls("solvePartitionedCurvature")(a,b,options,states=states)
    reduced = cls("solvePartitionedCurvature")(a,b,options,states=states,execution=lm.PartitionExecution.EliminateSelected)
    assert reduced.reduction == lm.PartitionReductionStatus.Applied and reduced.point is not None
    assert reduced.termination == reduced.point.status
    assert reduced.localToOriginal == [1] and reduced.originalToLocal == [-1,0,-1]
    np.testing.assert_allclose(reduced.point.solution.x,explicit.point.solution.x,atol=tolerance)
    np.testing.assert_allclose(reduced.point.evaluation.relaxationPrimal,explicit.point.evaluation.relaxationPrimal,atol=tolerance)
    zero = np.zeros(5,dtype=dtype)
    paid = solver.solve(a,zero,states=[lm.CoordinateState.Nonzero]*3)
    assert paid.evaluation.originalObjective == 0
    np.testing.assert_allclose(paid.evaluation.relaxationPrimal,3*.7*.6**2,atol=tolerance)
    np.testing.assert_allclose(paid.evaluation.paidOriginalObjective
        - paid.evaluation.relaxationPrimal, paid.evaluation.contactGap, atol=tolerance)
    options.beta = 0
    unsupported = cls("solvePartitionedCurvature")(a,b,options,states=states,execution=lm.PartitionExecution.EliminateSelected)
    assert unsupported.point is None and unsupported.reduction == lm.PartitionReductionStatus.UnsupportedZeroRidge
    assert unsupported.termination is None
    outer_options = cls("OTROptions")()
    outer_options.maximumIterations = 3
    outer_options.innerTolerance = 2e-6 if suffix == "f" else 1e-9
    outer = cls("solvePartitionedOTR")(a,b,.7,.6,states=states,options=outer_options,withIntercept=True)
    assert outer.solution is not None and outer.solution.x[2] == 0
    assert outer.evaluation.partitionIdentity == mapping.identity and outer.certifiedLowerBound is None
    assert outer.numericalLower <= outer.evaluation.relaxationPrimal + tolerance
    assert outer.saddleUpper + tolerance >= outer.numericalLower
    # CCD-only radial refinement, including local diagnostics and paid zeros.
    options = cls("DirectQWeightedBCRParam")(beta=.7, delta=.6, withIntercept=True)
    options.absoluteTolerance = options.relativeTolerance = 2e-6 if suffix == "f" else 1e-10
    for family in (lm.CCDNodeCurvatureFamily.ProjectedMaximum,
                   lm.CCDNodeCurvatureFamily.ProjectedUniformActive,
                   lm.CCDNodeCurvatureFamily.RidgeMaximum):
        refinement = cls("CCDNodeCurvatureRefinement")()
        refinement.family = family
        refinement.shrinkFraction = .01
        explicit = cls("solvePartitionedCurvature")(a,b,options,states=states,refinement=refinement)
        reduced = cls("solvePartitionedCurvature")(a,b,options,states=states,refinement=refinement,
            execution=lm.PartitionExecution.EliminateSelected)
        np.testing.assert_allclose(explicit.point.evaluation.relaxationPrimal,
            reduced.point.evaluation.relaxationPrimal,atol=tolerance)
        assert reduced.refinement.kappa.shape == (1,)
        assert reduced.refinement.activeCount == 1 and reduced.refinement.multiplier > 0
        expected_curvature = reduced.refinement.kappa.copy()
        reduced.refinement.kappa[:] = 100
        np.testing.assert_array_equal(reduced.refinement.kappa,expected_curvature)
        assert reduced.point.solution.x[2] == 0
        np.testing.assert_allclose(reduced.point.evaluation.selectedOffset,.7*.6**2,atol=tolerance)
        options.avoidGram = True
        product = cls("solvePartitionedCurvature")(a,b,options,states=states,refinement=refinement,
            execution=lm.PartitionExecution.EliminateSelected)
        np.testing.assert_allclose(product.point.evaluation.relaxationPrimal,
            reduced.point.evaluation.relaxationPrimal,atol=tolerance)
        options.avoidGram = False
        bb_options = cls("BBOptions")(beta=.7,delta=.6,withIntercept=True)
        bb_options.innerTolerance = options.absoluteTolerance
        bb_options.absoluteTolerance = bb_options.relativeTolerance = tolerance
        reference = cls("BranchAndBound")(bb_options).solve(a,b)
        for bound in (lm.BBBoundFamily.BCR,lm.BBBoundFamily.WBCR,
                      lm.BBBoundFamily.StateBCR,lm.BBBoundFamily.StateWBCR):
            search = cls("BranchAndBound")(bb_options,bound=bound)
            search.refinement = refinement
            result = search.solve(a,b)
            np.testing.assert_allclose(result.upper,reference.upper,atol=tolerance)
            assert result.failures == 0 and not result.rigorouslyCertified
            for avoid_gram, avoid_hessian in ((False,True),(True,False),(True,True)):
                for workers in (1,2):
                    bb_options.avoidGram = avoid_gram
                    bb_options.avoidHessian = avoid_hessian
                    bb_options.workers = workers
                    search.options = bb_options
                    product_search = search.solve(a,b)
                    np.testing.assert_allclose(product_search.upper,reference.upper,atol=tolerance)
                    assert product_search.failures == 0 and not product_search.rigorouslyCertified
            bb_options.avoidGram = False
            bb_options.avoidHessian = False
        for bound, inner in ((lm.BBBoundFamily.OTR,lm.InnerSolver.CCD),
                             (lm.BBBoundFamily.WBCR,lm.InnerSolver.Continuation)):
            search = cls("BranchAndBound")(bb_options,bound=bound,inner=inner)
            search.refinement = refinement
            try:
                search.solve(a,b)
                raise AssertionError("non-CCD refinement accepted")
            except ValueError:
                pass
    options.q = np.zeros(3,dtype=dtype)
    try:
        cls("solvePartitionedCurvature")(a,b,options,states=states,refinement=refinement)
        raise AssertionError("fixed q/refinement conflict accepted")
    except ValueError:
        pass
    eta = cls("computeRidgeCurvature")(a,.7,withIntercept=True,avoidGram=True)
    np.testing.assert_allclose(eta,cls("computeRidgeCurvature")(a,.7,withIntercept=True),atol=tolerance)
    bound = cls("computeRidgeCMax")(a,eta,.7,withIntercept=True,avoidGram=True)
    np.testing.assert_allclose(bound,cls("computeRidgeCMax")(a,eta,.7,withIntercept=True),atol=tolerance)
    np.testing.assert_allclose(cls("largestGramEigenvalue")(a,avoidGram=True),np.linalg.norm(a,ord=2)**2,atol=tolerance*10)
    for family in (lm.BBBoundFamily.OTR,lm.BBBoundFamily.WBCR):
        for avoid_gram, avoid_hessian in ((True,False),(False,True)):
            bb_options.avoidGram = avoid_gram
            bb_options.avoidHessian = avoid_hessian
            search = cls("BranchAndBound")(bb_options,bound=family,
                inner=lm.InnerSolver.Continuation if family==lm.BBBoundFamily.WBCR else lm.InnerSolver.CCD)
            try:
                search.solve(a,b)
                raise AssertionError("unsupported matrix omission configuration accepted")
            except ValueError:
                pass
# An exact null-space witness e_0-e_1 has curvature -q_0, even with
# a million zero-shift columns. A feature-count-scaled QR cutoff loses it.
wide = np.ones((1, 1_000_000), dtype=np.float32)
wide_q = np.zeros(wide.shape[1], dtype=np.float32)
wide_q[0] = .25
assert lm.ProductCurvatureValidatorf().validate(wide, wide_q).status == lm.CurvatureFeasibility.Infeasible
print("Python partition APIs passed in float and double")
