"""Compare Python SPCA implementations on a common reconstruction/sparsity frontier.

Run with --help; optional dependencies are listed in requirements-spca.txt.
No solver objective, convergence criterion, or regularization parameter is equated
across implementations. All quality metrics use the returned loading span.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def prepare_data(data, seed, test_fraction=0.25):
    """Split before centering/scaling; never estimate preprocessing on test data."""
    indices = np.random.default_rng(seed).permutation(len(data))
    count = max(1, int(len(data) * test_fraction))
    train, test = np.asarray(data[indices[count:]], dtype=np.float64), data[indices[:count]]
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale == 0] = 1
    return (np.asfortranarray((train - mean) / scale),
            np.asfortranarray((test - mean) / scale))


def dataset(name, seed):
    """Use reproducible sparse latent data or scikit-learn's bundled datasets."""
    if name.startswith("synthetic-"):
        rows, columns = (320, 60) if name == "synthetic-tall" else (120, 160)
        rng = np.random.default_rng(seed)
        loadings = np.zeros((columns, 3))
        for j, support in enumerate(np.array_split(np.arange(columns), 3)):
            loadings[support[:max(2, len(support) // 3)], j] = rng.uniform(.8, 1.2, max(2, len(support) // 3))
        return rng.normal(size=(rows, 3)) @ loadings.T + .3 * rng.normal(size=(rows, columns))
    from sklearn.datasets import load_breast_cancer, load_digits
    return {"digits": load_digits, "breast-cancer": load_breast_cancer}[name]().data


def quality(train, test, loadings, zero_tolerance=1e-8):
    """Project onto span(B), using unthresholded B and SVD rank, for both solvers.

    Thresholded supports are measured on unit-norm columns only; neither raw B
    nor its subspace is changed to obtain a favorable sparsity/reconstruction.
    """
    b = np.asarray(loadings, dtype=np.float64)
    if b.ndim != 2 or b.shape[0] != train.shape[1] or not np.isfinite(b).all():
        raise ValueError("Invalid/nonfinite loading matrix")
    norms = np.linalg.norm(b, axis=0)
    display = np.divide(b, norms, out=np.zeros_like(b), where=norms > 0)
    u, singular, _ = np.linalg.svd(b, full_matrices=False)
    cutoff = np.finfo(float).eps * max(b.shape) * (singular[0] if len(singular) else 0)
    rank = int(np.count_nonzero(singular > cutoff))
    basis = u[:, :rank]
    out = {"span_rank": rank, "nnz": int(np.count_nonzero(np.abs(display) > zero_tolerance)),
           "exact_nnz": int(np.count_nonzero(b)),
           "supports": np.count_nonzero(np.abs(display) > zero_tolerance, axis=0).tolist(),
           "zero_components": int(np.count_nonzero(norms == 0))}
    out["density"] = out["nnz"] / b.size
    for label, x in (("train", train), ("test", test)):
        total = float(np.sum(x * x))
        if total <= 0:
            raise ValueError("Reconstruction metric requires nonzero data energy")
        residual = x - (x @ basis) @ basis.T
        error = float(np.sum(residual * residual)) / total
        out[label + "_relative_error"] = error
        out[label + "_variance_fraction"] = 1 - error
    return out


def uniform_nonzero_weights(d):
    """Return the requested simplex weights, or None when ||d||_0 is zero."""
    d = np.asarray(d, dtype=np.float64)
    if d.ndim != 1 or not d.size or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("Projection curvatures must be a finite nonnegative vector")
    active = d != 0
    count = int(np.count_nonzero(active))
    return active.astype(np.float64) / count if count else None


def wbcr_geometry(lm, design, beta):
    """Reuse native rank-aware residual projections and their numerical zero policy.

    A uniform positive probe gives q_probe=d/n. Native zero snapping determines
    support(d); normalization then gives q=d/k. SPCA validates beta+q again.
    """
    n = design.shape[1]
    controls = lm.CurvatureSelectionOptionsd()
    controls.beta = beta
    selected = lm.LegacyCurvatureSelectord(np.full(n, 1 / n)).select(
        design, np.zeros(design.shape[0]), controls)
    if selected.status != lm.CurvatureSelectionStatus.Selected:
        raise RuntimeError(f"WBCR projection preparation failed: {selected.status}")
    d = np.asarray(selected.q) * n
    weights = uniform_nonzero_weights(d)
    q = d * weights if weights is not None else np.zeros(n)
    return q, {"d": d.tolist(), "weights": None if weights is None else weights.tolist(),
               "q": q.tolist(), "k": int(np.count_nonzero(d)),
               "degenerate_bcr": weights is None,
               "rank_relative_tolerance": 10 * np.finfo(float).eps * max(design.shape),
               "probe_validation": str(selected.coefficients.validation.status).split(".")[-1]}


def otr_geometry(lm, design, beta):
    """Select the native fixed radial canonical curvature; no envelope optimization."""
    built = lm.DenseOTRPolytopeBuilderd().build(design, beta)
    if built.status != lm.OTRBuildStatus.Built:
        raise RuntimeError(f"OTR radial construction failed: {built.status}")
    kappa = np.asarray(built.polytope.radial)
    return kappa, {"kind": "otr-fixed-radial", "kappa": kappa.tolist(),
                   "q": (kappa - beta).tolist(),
                   "lambda_upper": built.polytope.lambdaUpper,
                   "condition_estimate": built.polytope.conditionEstimate,
                   "mathematically_certified": built.polytope.mathematicallyCertified}


def fit_l0l2(lm, train, parameter, args):
    options = lm.SPCAOptionsd(beta=args.beta, delta=parameter, components=args.components,
                              maximumIterations=args.max_iter, workers=args.threads)
    options.relativeTolerance = args.tol
    options.innerTolerance = args.inner_tol
    options.blockTolerance = args.block_tol
    options.maximumInnerWork = args.inner_work
    geometry, curvature_seconds = None, 0.
    if args.native_engine == "wbcr":
        start = time.perf_counter()
        q, geometry = wbcr_geometry(lm, train / np.sqrt(len(train)), args.beta)
        curvature_seconds = time.perf_counter() - start
        solver = lm.SPCAd(options, engine=lm.SPCAEngine.WBCR, kappa=args.beta + q)
    elif args.native_engine == "otr":
        start = time.perf_counter()
        kappa, geometry = otr_geometry(lm, train * np.sqrt(1 / len(train)), args.beta)
        curvature_seconds = time.perf_counter() - start
        solver = lm.SPCAd(options, engine=lm.SPCAEngine.OTR, kappa=kappa)
    else:
        solver = lm.SPCAd(options)
    start = time.perf_counter()
    result = solver.fit_raw(train, loss_scale=1 / len(train), center=False)
    spca_seconds = time.perf_counter() - start
    elapsed = spca_seconds + curvature_seconds
    status = str(result.status).split(".")[-1]
    return result.B, elapsed, {
        "status": status, "iterations": result.iterations,
        "usable": status in ("Converged", "Stagnated", "IterationLimit"),
        "objective": result.objectiveUpper,
        "objective_name": args.native_engine.upper() + " regression-Procrustes",
        "curvature_seconds": curvature_seconds, "spca_fit_seconds": spca_seconds,
        "curvature": geometry,
        "loading_residual": result.loadingResidual,
        "procrustes_residual": result.procrustesResidual,
        "column_statuses": [str(column.status).split(".")[-1] for column in result.columns],
        "rejected_loadings": result.rejectedLoadings, "inner_work": result.innerWork,
        "setup_seconds": result.setupSeconds, "loading_seconds": result.loadingSeconds,
        "orthogonal_seconds": result.orthogonalSeconds, "warnings": [],
    }


def fit_sklearn(train, parameter, seed, args):
    from sklearn.decomposition import SparsePCA
    solver = SparsePCA(n_components=args.components, alpha=parameter, method=args.sklearn_method,
                       max_iter=args.max_iter, tol=args.tol, n_jobs=args.threads,
                       random_state=seed)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        start = time.perf_counter()
        solver.fit(train)
        elapsed = time.perf_counter() - start
    return solver.components_.T, elapsed, {
        "status": "iteration_limit" if solver.n_iter_ >= args.max_iter else "tolerance_stop",
        "usable": True, "iterations": int(solver.n_iter_),
        "objective": float(solver.error_[-1]), "objective_name": "sklearn dictionary-learning",
        "warnings": [str(item.message) for item in captured],
    }


def summarize(rows):
    """Aggregate repeats while retaining every failure/warning in the raw records."""
    groups = {}
    for row in rows:
        key = (row["dataset"], row["seed"], row["method"], row["parameter"])
        groups.setdefault(key, []).append(row)
    out = []
    for (name, seed, method, parameter), group in groups.items():
        successful = [row for row in group if row["usable"]]
        record = {"dataset": name, "seed": seed, "method": method, "parameter": parameter,
                  "runs": len(group), "usable_runs": len(successful),
                  "statuses": sorted({row["status"] for row in group})}
        if successful:
            for key in ("fit_seconds", "nnz", "density", "train_relative_error", "test_relative_error",
                        "train_variance_fraction", "test_variance_fraction", "iterations", "span_rank"):
                record[key] = statistics.median(row[key] for row in successful)
            record["fit_seconds_min"] = min(row["fit_seconds"] for row in successful)
            record["fit_seconds_max"] = max(row["fit_seconds"] for row in successful)
        out.append(record)
    return sorted(out, key=lambda row: (row["dataset"], row["seed"], row["method"], row["parameter"]))


def match_sparsity(summary, tolerance):
    """Use nearest density only, never held-out error, to pair successful settings."""
    out = []
    for row in summary:
        if row["method"] not in ("l0l2-bcr", "l0l2-wbcr", "l0l2-otr") or row["usable_runs"] != row["runs"]:
            continue
        candidates = [r for r in summary if r["method"] == "sklearn" and
                      (r["dataset"], r["seed"]) == (row["dataset"], row["seed"]) and
                      r["usable_runs"] == r["runs"]]
        if not candidates:
            continue
        other = min(candidates, key=lambda r: (abs(r["density"] - row["density"]), r["parameter"]))
        gap = abs(row["density"] - other["density"])
        out.append({"dataset": row["dataset"], "seed": row["seed"], "native_method": row["method"],
                    "delta": row["parameter"],
                    "alpha": other["parameter"], "density_gap": gap, "matched": gap <= tolerance,
                    "l0l2_density": row["density"], "sklearn_density": other["density"],
                    "l0l2_seconds": row["fit_seconds"], "sklearn_seconds": other["fit_seconds"],
                    "sklearn_over_l0l2_time": other["fit_seconds"] / row["fit_seconds"],
                    "test_error_gap_l0l2_minus_sklearn": row["test_relative_error"] - other["test_relative_error"],
                    "l0l2_statuses": row["statuses"], "sklearn_statuses": other["statuses"]})
    return out


def markdown(report):
    lines = ["# Python SPCA benchmark", "", "Single-machine measurements; objectives and stopping rules differ.",
             f'Scikit-learn method: {report["configuration"]["sklearn_method"]}.',
             "Quality uses least-squares reconstruction from the raw loading span; lower error is better.",
             "Timing includes public fit, input conversion, centering checks, initialization and native diagnostics.",
             "WBCR timing also includes native projection-curvature preparation, recorded separately.",
             "Preprocessing and common quality evaluation are outside timing. Failed fits stay in JSON/CSV.", "",
             "| Dataset | Seed | Method | Parameter | Seconds (median) | Density | Test error | Status |",
             "|---|---:|---|---:|---:|---:|---:|---|"]
    for row in report["summary"]:
        cells = [row["dataset"], str(row["seed"]), row["method"], f'{row["parameter"]:g}']
        cells += [f'{row[key]:.4f}' if key in row else "failed" for key in
                  ("fit_seconds", "density", "test_relative_error")]
        cells.append(", ".join(row["statuses"]))
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Nearest sparsity pairs (absolute density tolerance " +
              str(report["configuration"]["match_tolerance"]) + "). Unmatched pairs are labeled explicitly.", "",
              "| Dataset | Seed | Native method | Delta | Alpha | Density gap | Matched | sklearn/l0l2 time | Test error gap (l0l2 - sklearn) |",
              "|---|---:|---|---:|---:|---:|---|---:|---:|"]
    for row in report["sparsity_pairs"]:
        lines.append(f'| {row["dataset"]} | {row["seed"]} | {row["native_method"]} | {row["delta"]:g} | {row["alpha"]:g} | '
                     f'{row["density_gap"]:.4f} | {row["matched"]} | {row["sklearn_over_l0l2_time"]:.3f} | '
                     f'{row["test_error_gap_l0l2_minus_sklearn"]:+.4f} |')
    geometries = {}
    for row in report["runs"]:
        if row.get("curvature") is not None and row["method"] == "l0l2-wbcr":
            geometries.setdefault((row["dataset"], row["seed"]), row["curvature"])
    if geometries:
        lines += ["", "WBCR uses q_i=w_i*d_i, w_i=1/k on nonzero d_i. k=0 is explicitly q=0 (BCR).", "",
                  "| Dataset | Seed | Nonzero d (k) | max q | Degenerate BCR |",
                  "|---|---:|---:|---:|---|"]
        for (name, seed), geometry in geometries.items():
            lines.append(f'| {name} | {seed} | {geometry["k"]} | {max(geometry["q"]):.6g} | {geometry["degenerate_bcr"]} |')
    lines += ["", "PCA reference (train-derived subspace; no sparsity penalty):", ""]
    for row in report["pca_reference"]:
        lines.append(f'- {row["dataset"]}, seed {row["seed"]}: test relative error {row["test_relative_error"]:.4f}.')
    if any(row["method"] == "l0l2-otr" for row in report["runs"]):
        lines += ["", "OTR uses the native fixed radial kappa, not an optimized envelope; construction time is included."]
    return "\n".join(lines) + "\n"


def write_report(report, destination):
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    fields = sorted(set().union(*(row.keys() for row in report["runs"])))
    with (destination / "runs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in report["runs"]:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})
    (destination / "report.md").write_text(markdown(report), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module-dir", type=Path, help="Directory containing the built l0l2 extension")
    parser.add_argument("--output", type=Path, default=Path("build-spca-benchmark"))
    parser.add_argument("--datasets", nargs="+", choices=["synthetic-tall", "synthetic-wide", "digits", "breast-cancer"],
                        default=["synthetic-tall", "synthetic-wide", "digits", "breast-cancer"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--deltas", nargs="+", type=float, default=[.05, .15, .4, 1., 2.])
    parser.add_argument("--alphas", nargs="+", type=float, default=[.1, .5, 1., 2., 5.])
    parser.add_argument("--beta", type=float, default=.01)
    parser.add_argument("--native-engine", choices=["bcr", "wbcr", "otr"], default="bcr",
                        help="WBCR uses q=d/k; OTR uses native fixed radial canonical curvature")
    parser.add_argument("--components", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--inner-work", type=int, default=10000)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--inner-tol", type=float, default=1e-9)
    parser.add_argument("--block-tol", type=float, default=1e-5)
    parser.add_argument("--zero-tolerance", type=float, default=1e-8)
    parser.add_argument("--match-tolerance", type=float, default=.05)
    parser.add_argument("--sklearn-method", choices=["cd", "lars"], default="cd")
    args = parser.parse_args(argv)
    if any(getattr(args, key) < 1 for key in ("components", "threads", "repeats", "max_iter", "inner_work")) or args.warmups < 0:
        parser.error("Counts must be positive (warmups may be zero)")
    if any(seed < 0 for seed in args.seeds):
        parser.error("Seeds must be nonnegative")
    if any(not np.isfinite(v) or v <= 0 for v in (args.beta, args.tol, args.inner_tol, args.block_tol)):
        parser.error("beta and solver tolerances must be finite and positive")
    if any(not np.isfinite(v) or v < 0 for v in args.deltas + args.alphas + [args.zero_tolerance, args.match_tolerance]):
        parser.error("Penalties and comparison tolerances must be finite and nonnegative")
    if args.module_dir:
        sys.path.insert(0, str(args.module_dir.resolve()))
    import l0l2
    import scipy
    import sklearn
    from threadpoolctl import threadpool_info, threadpool_limits
    from l0l2 import linearmodel as lm
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    args.output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).read_bytes()
    (args.output / "benchmark_source.py").write_bytes(source)
    report = {"complete": False,
              "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
              "environment": {"python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
                              "cpu_count": os.cpu_count(),
                              "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                              "extension": l0l2.__file__, "extension_sha256": hashlib.sha256(Path(l0l2.__file__).read_bytes()).hexdigest(),
                              "benchmark_sha256": hashlib.sha256(source).hexdigest(),
                              "revision": revision, "working_tree_changes": dirty},
              "runs": [], "warmups": [], "pca_reference": []}
    failures = 0
    with threadpool_limits(limits=args.threads):
        report["environment"]["threadpools"] = threadpool_info()
        for name in args.datasets:
            for seed in args.seeds:
                train, test = prepare_data(dataset(name, seed), seed)
                if args.components > min(train.shape):
                    parser.error("components must not exceed the smaller training dimension")
                _, _, vt = np.linalg.svd(train, full_matrices=False)
                report["pca_reference"].append({"dataset": name, "seed": seed,
                                                **quality(train, test, vt[:args.components].T, args.zero_tolerance)})
                jobs = [("l0l2-" + args.native_engine, value) for value in args.deltas] + [("sklearn", value) for value in args.alphas]
                # Change ordering between repeats, keeping deterministic seeds and fresh solvers.
                for repeat in range(-args.warmups, args.repeats):
                    order = np.random.default_rng(seed + repeat + args.warmups).permutation(len(jobs))
                    for index in order:
                        method, value = jobs[index]
                        row = {"dataset": name, "seed": seed, "repeat": repeat, "method": method,
                               "parameter": value, "train_shape": list(train.shape), "test_shape": list(test.shape)}
                        try:
                            b, elapsed, diagnostics = (fit_l0l2(lm, train, value, args) if method.startswith("l0l2-") else
                                                       fit_sklearn(train, value, seed, args))
                            row.update(diagnostics)
                            row.update(quality(train, test, b, args.zero_tolerance))
                            row["fit_seconds"] = elapsed
                        except Exception as error:
                            row.update(status="exception", usable=False, error=f"{type(error).__name__}: {error}")
                        if repeat >= 0:
                            report["runs"].append(row)
                            failures += not row["usable"]
                            report["summary"] = summarize(report["runs"])
                            report["sparsity_pairs"] = match_sparsity(report["summary"], args.match_tolerance)
                            write_report(report, args.output)
                        else:
                            report["warmups"].append(row)
                        print(f'{name} seed={seed} repeat={repeat} {method}={value:g}: {row["status"]}', flush=True)
                report["summary"] = summarize(report["runs"])
                report["sparsity_pairs"] = match_sparsity(report["summary"], args.match_tolerance)
                write_report(report, args.output)
    report["complete"] = True
    write_report(report, args.output)
    print(f'Reports: {args.output.resolve()} ({failures} unusable measured fits)', flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
