"""Float/double integration contracts for exact original cardinality paths."""
from fractions import Fraction
from pathlib import Path
import sys
import tempfile

if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
import numpy as np
import l0l2

ls = l0l2.linearmodel
for suffix, dtype in [('f', np.float32), ('d', np.float64)]:
    Engine = getattr(ls, 'CardinalityPath' + suffix)
    Options = getattr(ls, 'CardinalityPathOptions' + suffix)
    A, b = np.eye(3, dtype=dtype), np.full(3, 2, dtype=dtype)
    with tempfile.TemporaryDirectory() as directory:
        log = str(Path(directory) / 'events.txt')
        engine = Engine(A, b, logPath=log)
        result = engine.advance()
        assert result.pathComplete and not result.cardinalityClassificationComplete
        assert result.cardinalities[1].status == ls.CardinalityStatus.Unknown
        assert result.processedCompletionNodes == 0
        raw_count = len(result.segments)
        merged = result.mergedSegments()
        assert [(str(s.domain.lower), None if s.domain.upper is None else str(s.domain.upper))
                for s in merged] == [('0', '2'), ('2', None)]
        assert len(result.segments) == raw_count
        assert [p for s in merged for p in s.proofs] == [s.proof for s in result.segments]
        assert [len(result.supports[s.support].indices) for s in merged] == [3, 0]
        assert Fraction(str(result.solutionAt('2').cost)) + 2 * len(result.solutionAt('2').indices) == 12
        assert result.solutionAt(Fraction(0)).x.shape == (3,)
        assert not result.segments[-1].domain.upper or any(s.domain.upper is None for s in result.segments)
        replay = getattr(ls, 'replayCardinality' + suffix)(log)
        assert replay.pathComplete and replay.traceComplete
        assert [(str(s.domain.lower), None if s.domain.upper is None else str(s.domain.upper))
                for s in replay.mergedSegments()] == [('0', '2'), ('2', None)]
        assert [r.status for r in replay.cardinalities] == [r.status for r in result.cardinalities]
        del engine  # Close the owned recording file before Windows temporary-directory cleanup.
        completion = Engine(A, b, workers=2, completeUnknown=True)
        complete = completion.advance(completionBudget=1000)
        assert complete.pathComplete and complete.cardinalityClassificationComplete
        for k in (1, 2):
            activity = complete.cardinalities[k].completeActivity
            assert str(activity.lower) == '2' and str(activity.upper) == '2'
        assert len(complete.handshakes[0].witnesses) >= 4
        candidates = Engine(A, b)
        candidates.addCandidate(np.array([1, 0, 0], dtype=dtype))
        discovered = candidates.advance()
        assert discovered.cardinalities[1].status == ls.CardinalityStatus.Solved
        path_options = getattr(ls, 'PathOptions' + suffix)()
        path_options.workers = 1
        for continuation in (
            getattr(ls, 'BCRNEW' + suffix)(path_options),
            getattr(ls, 'WBCRKSI' + suffix)(np.full(3, 1/3, dtype=dtype), path_options),
            getattr(ls, 'WBCRKSIQ' + suffix)(np.full(3, 1/3, dtype=dtype), path_options),
            getattr(ls, 'OTRKSI' + suffix)(np.full(3, 4/3, dtype=dtype), path_options),
        ):
            seeded = Engine(A, b)
            relaxation = seeded.seedContinuation(continuation)
            assert relaxation.segments
            certified = seeded.advance()
            witness = certified.solutionAt('2')
            assert certified.pathComplete
            assert Fraction(str(witness.cost)) + 2*len(witness.indices) == 12
        checkpoint = str(Path(directory) / 'checkpoint.txt')
        correlated = np.array([[1, 2, 0], [0, 1, 1], [1, 0, 2]], dtype=dtype)
        y = np.array([3, 2, -1], dtype=dtype)
        partial = Engine(correlated, y)
        first = partial.advance(valueBudget=0)
        assert not first.pathComplete and first.pending
        partial.saveCheckpoint(checkpoint)
        restored = Engine(correlated, y)
        restored.restoreCheckpoint(checkpoint)
        restored.cancel()
        cancelled = restored.advance()
        assert cancelled.status == ls.CardinalityPathStatus.Cancelled and cancelled.pending
        restored.resume()
        resumed = restored.advance()
        expected = partial.advance()
        assert resumed.pathComplete
        assert resumed.processedValueNodes == expected.processedValueNodes
        assert [r.status for r in resumed.cardinalities] == [r.status for r in expected.cardinalities]
        for rho in ('0', '1/4', '2', '100'):
            a, c = resumed.solutionAt(rho), expected.solutionAt(rho)
            assert Fraction(str(a.cost)) + Fraction(rho)*len(a.indices) == Fraction(str(c.cost)) + Fraction(rho)*len(c.indices)
        try:
            result.solutionAt(-1)
            raise AssertionError('negative rho accepted')
        except ValueError:
            pass
        options = Options()
        options.withIntercept = True
        trivial = Engine(np.ones((3, 2), dtype=dtype), np.ones(3, dtype=dtype), options).advance()
        assert trivial.pathComplete and trivial.cardinalityClassificationComplete
        assert str(trivial.solutionAt(0).intercept) == '1'
print('Exact cardinality Python bindings passed for float and double')
