"""Stored relocation metadata for inner convex paths, in both precisions."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import l0l2

lm = l0l2.linearmodel
for suffix, dtype in (("f", np.float32), ("d", np.float64)):
    def cls(name):
        return getattr(lm, name + suffix)

    methods = ("relocationDeltas", "relocationsByDelta", "relocationsAt")
    for method in methods:
        assert not hasattr(cls("OTRContinuationResult"), method)
    a = np.ones((1, 1), dtype=dtype)
    b = np.ones(1, dtype=dtype)
    for direction in (lm.Strategy.SequentialFromL2Solution,
                      lm.Strategy.SequentialFromZeroSolution):
        options = cls("PathOptions")()
        options.strategy = direction
        options.relocation = lm.PathRelocation.Exhaustive
        options.tolerance = 2e-6 if suffix == "f" else 1e-10
        path = cls("OTRKSI")(np.array([2], dtype=dtype), options).fit(a, b)
        partition_options = cls("PartitionPathOptions")()
        partition_options.path = options
        node = cls("PartitionContinuation")(
            partition_options, kappa=np.array([2], dtype=dtype)).fit(a, b)
        for result in (path, node):
            native = result if result is path else result.path
            deltas = result.relocationDeltas()
            assert len(deltas) == 1
            np.testing.assert_allclose(deltas, [1 / np.sqrt(2)], rtol=2e-6)
            delta = deltas[0]
            assert set(result.relocationsByDelta()) == set(deltas)
            record, = result.relocationsAt(delta)
            assert record.sourceInCurve and record.xiKnown
            source = native.curve[record.sourceSegment]
            piece = record.segment
            assert piece.relocation and piece.begin.delta == piece.end.delta == delta
            np.testing.assert_allclose(piece.begin.x, [.5], atol=2e-6)
            np.testing.assert_allclose(piece.end.x, [0], atol=2e-6)
            assert piece.xiBegin == source.xiBegin and piece.xiEnd == source.xiEnd
            assert piece.optimalityResidual == source.optimalityResidual
            assert piece.beginEvaluation is not None and piece.endEvaluation is not None
            assert piece.beginEvaluation.contactGap == source.beginEvaluation.contactGap
            assert result.relocationsAt(0) == [] and result.solutionAt(delta) is None
            # Nested fields are copies, including the segment's diagnostics.
            copied = record.segment.begin
            copied.x = np.array([99], dtype=dtype)
            assert result.relocationsAt(delta)[0].segment.begin.x[0] == .5
            assert record.segment.begin.x[0] == .5
            for bad in (-1., float("inf"), float("nan")):
                try:
                    result.relocationsAt(bad)
                    raise AssertionError("invalid delta accepted")
                except ValueError:
                    pass
    # All inner model names share these utilities; ordinary paths have no relocations.
    for solver in (cls("BCRNEW")(), cls("WBCRKSI")(np.ones(1, dtype=dtype)),
                   cls("WBCRKSIQ")(np.zeros(1, dtype=dtype)),
                   cls("OTRKSI")(np.ones(1, dtype=dtype))):
        result = solver.fit(a, b)
        assert result.relocationDeltas() == []
        assert result.relocationsByDelta() == {} and result.relocationsAt(0) == []

print("Inner path relocation queries passed (float/double)")
