"""Compare primary-only, root-only and periodic BCR candidates on small sparse targets."""
import argparse
import itertools
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

from benchmark_spca import wbcr_geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("build-bb-candidates/results.json"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--features", type=int, default=6)
    parser.add_argument("--beta", type=float, default=.01)
    parser.add_argument("--delta", type=float, default=2.)
    parser.add_argument("--sweeps", type=int, default=10)
    parser.add_argument("--period", type=int, default=4)
    args = parser.parse_args()
    if min(args.repeats, args.features, args.sweeps, args.period) < 1 or args.features > 12:
        parser.error("Require positive counts, at most 12 features for support enumeration")
    if not np.isfinite(args.beta) or args.beta <= 0 or not np.isfinite(args.delta) or args.delta < 0:
        parser.error("Require finite beta>0 and delta>=0")
    sys.path.insert(0, str(args.module_dir.resolve()))
    from l0l2 import linearmodel as lm

    rows = []
    for singular in (False, True):
        rng = np.random.default_rng(193)
        A = rng.normal(size=(24, args.features))
        A[:, 1:] = .85*A[:, :1] + .15*A[:, 1:]
        if singular and args.features > 1:
            A[:, -1] = A[:, 0]
        A -= A.mean(axis=0)
        x = np.zeros(args.features)
        x[0] = 2
        if args.features > 2:
            x[2] = -1
        b = A @ x + .03*rng.normal(size=A.shape[0])
        b -= b.mean()
        rho = args.beta*args.delta**2
        optimum = float(b@b)
        for mask in itertools.product((False, True), repeat=args.features):
            support = np.asarray(mask)
            candidate = np.zeros(args.features)
            if support.any():
                B = A[:, support]
                augmented = np.vstack((B, np.sqrt(args.beta)*np.eye(support.sum())))
                candidate[support] = np.linalg.lstsq(augmented, np.r_[b, np.zeros(support.sum())], rcond=None)[0]
            cost = float(np.sum((A@candidate-b)**2)+args.beta*(candidate@candidate)+rho*np.count_nonzero(candidate))
            optimum = min(optimum, cost)
        q, geometry = wbcr_geometry(lm, A, args.beta)
        for family in (lm.BBBoundFamily.WBCR, lm.BBBoundFamily.OTR):
            for mode in ("primary", "disabled-selected", "root", "periodic"):
                for repeat in range(args.repeats):
                    options = lm.BBOptionsd(args.beta, args.delta)
                    options.recordHistory = True
                    options.maximumNodes = 10000
                    options.maximumInnerWork = 500
                    options.innerTolerance = 1e-9
                    outer = lm.OTROptionsd()
                    outer.maximumIterations = 3
                    solver = lm.BranchAndBoundd(options, bound=family,
                        q=q if family == lm.BBBoundFamily.WBCR else None, envelopeOptions=outer)
                    h = lm.BCRCandidateHeuristicd()
                    h.maximumSweeps = args.sweeps
                    h.maximumRefits = 2
                    h.recordStatistics = True
                    h.nodePeriod = args.period if mode == "periodic" else 0
                    solver.candidateHeuristic = h
                    solver.useBCRCandidates = mode in ("root", "periodic")
                    # disabled-selected carries nonzero budgets but uses disabled dispatch.
                    if mode == "primary":
                        solver.candidateHeuristic = lm.BCRCandidateHeuristicd()
                    begun = time.perf_counter()
                    result = solver.solve(A, b)
                    elapsed = time.perf_counter()-begun
                    actual = float(np.sum((A@result.solution.x-b)**2)+args.beta*np.sum(result.solution.x**2)+
                                   rho*np.count_nonzero(result.solution.x))
                    if (result.failures or abs(actual-result.upper) > 1e-7*(1+actual) or
                            abs(result.upper-optimum) > 1e-6*(1+optimum) or result.lower > optimum+1e-6*(1+optimum)):
                        raise RuntimeError(f"Benchmark correctness failed: {family}, {mode}, {singular}, failures={result.failures}")
                    history = result.auxiliaryHistory
                    rows.append(dict(dataset="rank-deficient" if singular else "correlated",
                        family=str(family), mode=mode, repeat=repeat, seconds=elapsed,
                        processed=result.processed, upper=result.upper, lower=result.lower,
                        reference=optimum, status=str(result.status), rigorously_certified=result.rigorouslyCertified,
                        auxiliary_calls=len(history), auxiliary_seconds=sum(c.seconds for c in history),
                        auxiliary_sweeps=sum(c.sweeps for c in history), auxiliary_refits=sum(c.refits for c in history),
                        auxiliary_improvements=sum(c.improvements for c in history),
                        incumbent_trajectory=[dict(processed=p.processed, upper=p.upper) for p in result.history],
                        weighted_geometry=geometry))
    report = dict(configuration=vars(args) | {"module_dir": str(args.module_dir), "output": str(args.output)},
                  platform=platform.platform(), python=sys.version, numpy=np.__version__, runs=rows,
                  scope="Local floating-point comparisons; support enumeration is a numerical reference, not an exact certificate.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {len(rows)} measured runs to {args.output}")


if __name__ == "__main__":
    main()
