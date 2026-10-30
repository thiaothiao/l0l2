"""Exercise the Python SPCA facade, data semantics, status/provenance and result ownership."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from l0l2 import linearmodel as lm

try:
    import numpy as np
except ImportError:
    print("SPCA NumPy fits skipped; type registration is checked separately")
    raise SystemExit(0)


def rejects(exception, operation):
    try:
        operation()
    except exception:
        return
    raise AssertionError(f"Expected {exception.__name__}")


fits = 0
for suffix in ("f", "d"):
    dtype = np.float32 if suffix == "f" else np.float64
    atol = 3e-4 if suffix == "f" else 1e-8
    Options = getattr(lm, "SPCAOptions" + suffix)
    Solver = getattr(lm, "SPCA" + suffix)
    PSD = getattr(lm, "SPCAPSDPolicy" + suffix)
    Saddle = getattr(lm, "SPCASaddleOptions" + suffix)

    def options(**kwargs):
        out = Options(**kwargs)
        if suffix == "f":
            out.innerTolerance = 1e-5
            out.absoluteTolerance = 1e-6
            out.relativeTolerance = 1e-5
            out.blockTolerance = 1e-4
            out.acceptanceTolerance = 1e-5
            out.orthogonalityTolerance = 1e-4
            out.rankTolerance = 1e-5
            out.psdPolicy = PSD(tolerance=1e-5)
        return out

    x = np.array([[1, 2, -1], [2, .2, 1], [-.3, 1, 2],
                  [1, -2, .4], [-1, .4, .2], [.7, 1.2, -.8]], dtype=dtype)
    x += np.array([2, -3, 1], dtype=dtype)
    centered = x - x.mean(axis=0)
    q = centered.T @ centered
    controls = options(beta=.7, delta=0, components=2, maximumIterations=1, normalizedDisplay=True)
    controls.initialU = np.eye(3, 2, dtype=dtype)
    solver = Solver(controls)
    raw = solver.fit_raw(x, loss_scale=.25)
    gram = solver.fit_gram(q, loss_scale=.25)
    factor = solver.fit_factor(centered, loss_scale=.25)
    fits += 3
    expected = np.linalg.solve(.25 * q + .7 * np.eye(3), .25 * q @ controls.initialU)
    for result in (raw, gram, factor):
        assert isinstance(result, getattr(lm, "SPCAResult" + suffix))
        np.testing.assert_allclose(result.B, expected, atol=atol)
        np.testing.assert_allclose(result.U.T @ result.U, np.eye(2), atol=atol)
        assert result.B.dtype == dtype
        assert len(result.history) == result.iterations == 1
        assert len(result.columns) == len(result.componentCalls) == 2
        assert result.columns[0].value.scope == lm.SPCALoadingScope.FixedCurvature
        assert result.modelIdentities[0] == result.columns[0].value.modelIdentity
        assert result.columns[0].innerLower is not None
        assert result.objectiveLower <= result.objectiveUpper + atol
        assert result.objectiveUpper <= result.originalSparseObjective + atol
        assert not result.globallyOptimal and not result.rigorous
        assert 0 <= result.spanVarianceFraction <= 1 + atol
        assert result.setupSeconds >= 0 and result.loadingSeconds >= 0
        assert result.displayLoadings is not None
        np.testing.assert_allclose(np.linalg.norm(result.displayLoadings, axis=0), 1, atol=atol)
    assert raw.inputKind == lm.SPCAInputKind.Raw
    assert gram.inputKind == lm.SPCAInputKind.Gram and factor.inputKind == lm.SPCAInputKind.Factor
    np.testing.assert_allclose(raw.means, x.mean(axis=0), atol=atol)
    np.testing.assert_allclose(gram.means, np.zeros(3), atol=atol)
    np.testing.assert_allclose([raw.objectiveUpper, factor.objectiveUpper], gram.objectiveUpper, atol=atol)
    direct = .25 * np.sum((centered - centered @ raw.B @ raw.U.T)**2) + .7 * np.sum(raw.B**2)
    np.testing.assert_allclose(raw.objectiveUpper, direct, atol=atol)
    copied = raw.B
    copied[:] = 42
    np.testing.assert_allclose(raw.B, expected, atol=atol)
    rejects(AttributeError, lambda: setattr(raw, "objectiveUpper", -1))
    assert np.linalg.norm(raw.B - raw.displayLoadings) > .01

    diagonal = np.diag(np.array([4, 1, .25], dtype=dtype))
    controls = options(beta=1, delta=.2, components=3, maximumIterations=2)
    controls.initialU = np.eye(3, dtype=dtype)
    for engine, curvature in ((lm.SPCAEngine.BCR, None),
                              (lm.SPCAEngine.WBCR, np.array([2, 1.5, 1.1], dtype=dtype)),
                              (lm.SPCAEngine.OTR, np.array([1, .5, .1], dtype=dtype))):
        for method in (lm.SPCAOrthogonalMethod.SVD, lm.SPCAOrthogonalMethod.Polar):
            ccd = Solver(controls, engine=engine, kappa=curvature, orthogonal=method).fit_gram(diagonal)
            path = Solver(controls, engine=engine, kappa=curvature, inner=lm.SPCAInnerSolver.Continuation,
                          orthogonal=method).fit_gram(diagonal)
            fits += 2
            assert ccd.status not in (lm.SPCAStatus.InnerFailure, lm.SPCAStatus.NumericalFailure)
            assert path.status not in (lm.SPCAStatus.InnerFailure, lm.SPCAStatus.NumericalFailure)
            np.testing.assert_allclose(ccd.B, path.B, atol=atol)
            np.testing.assert_allclose(ccd.objectiveUpper, path.objectiveUpper, atol=atol)
    zero = Solver(controls, engine=lm.SPCAEngine.OTR, kappa=np.zeros(3, dtype=dtype)).fit_gram(diagonal)
    unsupported = Solver(controls, engine=lm.SPCAEngine.OTR, kappa=np.zeros(3, dtype=dtype),
                         inner=lm.SPCAInnerSolver.Continuation).fit_gram(diagonal)
    fits += 2
    assert zero.status != lm.SPCAStatus.NumericalFailure
    assert unsupported.status == lm.SPCAStatus.UnsupportedBoundary
    np.testing.assert_array_equal(unsupported.B, np.zeros((3, 3)))
    rejects(ValueError, lambda: Solver(controls, engine=lm.SPCAEngine.WBCR,
                                     kappa=np.full(3, .5)).fit_gram(diagonal))
    rejects(ValueError, lambda: Solver(controls, engine=lm.SPCAEngine.BCR,
                                     kappa=np.ones(3)).fit_gram(diagonal))

    controls = options(beta=1, delta=.1, components=2, maximumIterations=2)
    controls.initialU = np.eye(2, dtype=dtype)
    envelope_options = Saddle()
    envelope_options.maximumIterations = 3
    for engine in (lm.SPCAEngine.WBCREnvelope, lm.SPCAEngine.OTREnvelope):
        for inner in (lm.SPCAInnerSolver.CCD, lm.SPCAInnerSolver.Continuation):
            vertices = np.ones((2, 1), dtype=dtype) if engine == lm.SPCAEngine.WBCREnvelope else None
            envelope = Solver(controls, engine=engine, inner=inner, wbcrQVertices=vertices,
                              envelopeOptions=envelope_options).fit_gram(4 * np.eye(2, dtype=dtype))
            fits += 1
            assert envelope.status not in (lm.SPCAStatus.InnerFailure, lm.SPCAStatus.NumericalFailure,
                                          lm.SPCAStatus.UnsupportedRecovery)
            assert envelope.columns[0].value.scope == lm.SPCALoadingScope.FixedEnvelope
            assert envelope.columns[0].saddleGap < atol

    controls = options(beta=1, delta=.5, components=1, maximumIterations=1)
    controls.initialU = np.full((2, 1), 1 / np.sqrt(2), dtype=dtype)
    envelope_options.maximumIterations = 1
    unrecovered = Solver(controls, engine=lm.SPCAEngine.OTREnvelope,
                         envelopeOptions=envelope_options).fit_factor(np.ones((1, 2), dtype=dtype))
    fits += 1
    assert unrecovered.status == lm.SPCAStatus.UnsupportedRecovery
    assert unrecovered.columns[0].status == lm.SPCALoadingStatus.UnsupportedRecovery
    assert unrecovered.columns[0].saddleGap > 1e-7
    np.testing.assert_array_equal(unrecovered.B, np.zeros((2, 1)))

    controls = options(beta=1, delta=100, components=2, maximumIterations=3, normalizedDisplay=True)
    strong = Solver(controls).fit_gram(np.eye(2, dtype=dtype))
    fits += 1
    assert all(strong.zeroComponents) and strong.spanRank == 0
    np.testing.assert_array_equal(strong.displayLoadings, np.zeros((2, 2)))
    controls = options(components=2, maximumIterations=0)
    controls.initialB = np.full((3, 2), .1, dtype=dtype)
    initial = Solver(controls).fit_raw(x)
    fits += 1
    assert initial.status == lm.SPCAStatus.IterationLimit and initial.iterations == 0
    assert initial.displayLoadings is None and len(initial.history) == 0
    np.testing.assert_allclose(initial.B, controls.initialB, atol=0)
    bad = options(beta=0, components=2)
    rejects(ValueError, lambda: Solver(bad).fit_raw(x))
    rejects(ValueError, lambda: Solver().fit_gram(np.diag([1, -1]).astype(dtype)))
    rejects(ValueError, lambda: Solver().fit_raw(x, loss_scale=0))

    controls = options(beta=.7, delta=.2, components=2, maximumIterations=4)
    serial = Solver(controls).fit_raw(x)
    controls.workers = 2
    parallel = Solver(controls).fit_raw(x)
    fits += 2
    np.testing.assert_allclose(serial.B, parallel.B, atol=atol)
    assert len(parallel.objectiveHistory) == parallel.iterations + 1

print(f"Python SPCA tests passed; {fits} float/double fits")
