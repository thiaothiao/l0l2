"""SPCA type registration must not eagerly import NumPy or require Eigen array defaults."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))


class NoNumPy:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "numpy" or fullname.startswith("numpy."):
            raise ModuleNotFoundError("NumPy deliberately unavailable for module registration test")
        return None


sys.meta_path.insert(0, NoNumPy())
from l0l2 import linearmodel as lm

for suffix in ("f", "d"):
    options = getattr(lm, "SPCAOptions" + suffix)(components=1)
    solver = getattr(lm, "SPCA" + suffix)(options=options)
    assert solver.engine == lm.SPCAEngine.BCR
    assert solver.inner == lm.SPCAInnerSolver.CCD
    assert options.components == 1
    assert getattr(lm, "BCRNEW" + suffix)().param.delta < 0
    getattr(lm, "DirectQWeightedBCRRegressor" + suffix)()
    getattr(lm, "OTROptimizer" + suffix)()
    getattr(lm, "BranchAndBound" + suffix)()
print("SPCA registrations work without NumPy")
