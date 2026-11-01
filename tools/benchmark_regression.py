"""Compare native BCR/WBCR/OTR regression with sklearn Lasso and ElasticNet.

Writes separate free-grid and sample-count-linked reports. Native measurements
are shared between protocols only within this run, for identical inputs/controls.
"""
import argparse
import collections
import copy
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import numpy as np
import benchmark_spca as geometry
import regression_reference as reference


def reference_jobs(args, protocol, samples):
    if protocol == "linked":
        jobs = []
        for delta in args.deltas:
            la, ea, ratio = reference.linked_parameters(args.beta, delta, samples)
            jobs += [("lasso", delta, la, 1.), ("elasticnet", delta, ea, ratio)]
        return jobs
    return ([("lasso", None, alpha, 1.) for alpha in args.alphas] +
            [("elasticnet", None, alpha, ratio) for alpha in args.alphas for ratio in args.l1_ratios])


def metrics(a, b, test, targets, x, args, delta):
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite regression point")
    rss, squared, exact = float(np.sum((a @ x - b) ** 2)), float(x @ x), int(np.count_nonzero(x))
    nnz = int(np.count_nonzero(np.abs(x) > args.zero_tolerance))
    record = dict(rss=rss, l2_squared=squared, exact_nnz=exact, nnz=nnz, density=nnz / len(x),
                  train_mse=rss / len(b), test_mse=float(np.mean((test @ x - targets) ** 2)), coefficients=x.tolist())
    if delta is not None:
        record["original_sparse_objective"] = rss + args.beta * squared + args.beta * delta ** 2 * exact
    return record


def summarize(rows):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in ("dataset", "seed", "method", "delta", "alpha", "l1_ratio"))].append(row)
    result = []
    for key, group in groups.items():
        row = dict(zip(("dataset", "seed", "method", "delta", "alpha", "l1_ratio"), key))
        good = [item for item in group if item["usable"]]
        row.update(statuses=sorted({item["status"] for item in group}), runs=len(group), usable_runs=len(good),
                   timing_shared=all(item["timing_shared"] for item in group))
        if good:
            for name in ("fit_seconds", "test_mse", "train_mse", "nnz", "density", "rss", "l2_squared", "exact_nnz", "kkt"):
                row[name] = float(np.median([item[name] for item in good]))
        result.append(row)
    return result


def comparisons(summary, protocol, beta):
    result = []
    for native in summary:
        if native["method"] not in ("bcr", "wbcr", "otr") or native["usable_runs"] != native["runs"]:
            continue
        for family in ("lasso", "elasticnet"):
            choices = [row for row in summary if row["method"] == family and row["dataset"] == native["dataset"] and
                       row["seed"] == native["seed"] and row["usable_runs"] == row["runs"] and
                       (protocol == "free" or row["delta"] == native["delta"])]
            if not choices:
                continue
            other = min(choices, key=lambda row: (abs(row["density"] - native["density"]), row["alpha"], row["l1_ratio"]))
            objective = lambda row: row["rss"] + beta * row["l2_squared"] + beta * native["delta"] ** 2 * row["exact_nnz"]
            result.append(dict(dataset=native["dataset"], seed=native["seed"], native=native["method"], delta=native["delta"],
                               reference=family, alpha=other["alpha"], l1_ratio=other["l1_ratio"],
                               selection="parameter-link" if protocol == "linked" else "nearest-density",
                               density_gap=abs(native["density"] - other["density"]),
                               test_mse_difference_native_minus_reference=native["test_mse"] - other["test_mse"],
                               original_objective_difference_native_minus_reference=objective(native) - objective(other)))
    return result


def save(report, directory, beta):
    report["summary"] = summarize(report["runs"])
    report["comparisons"] = comparisons(report["summary"], report["protocol"], beta)
    report["fresh_measured_count"] = sum(not row["timing_shared"] for row in report["runs"])
    report["shared_native_count"] = sum(row["timing_shared"] for row in report["runs"])
    (directory / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    fields = sorted(set().union(*(row.keys() for row in report["runs"])))
    with (directory / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in report["runs"]:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()})
    lines = ["# Regression benchmark", "", f'Protocol: {report["protocol"]}; complete: {report["complete"]}.',
             "m is training samples. Native squared loss uses standardized raw A and centered b, without division by m.",
             "Original-objective differences compare feasible points; they are not certified optimality gaps.",
             "Shared native timings are the same measurement, not additional independent samples.", "",
             "| Dataset | Method | delta | alpha | l1 ratio | Seconds | nnz | Test MSE | Status | Shared |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for row in report["summary"]:
        values = [row["dataset"], row["method"]]
        values += ["" if row[key] is None else f'{row[key]:.6g}' for key in ("delta", "alpha", "l1_ratio")]
        values += [f'{row[key]:.6g}' if key in row else "unresolved" for key in ("fit_seconds", "nnz", "test_mse")]
        values += [", ".join(row["statuses"]), str(row["timing_shared"])]
        lines.append("| " + " | ".join(values) + " |")
    lines += ["", f'Fresh measured fits: {report["fresh_measured_count"]}; shared native records: {report["shared_native_count"]}.',
              "JSON contains all warnings, KKT/Fenchel/scoped gaps, pairings and original-objective differences."]
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("build-regression-benchmark"))
    parser.add_argument("--protocol", choices=["free", "linked", "both"], default="both")
    parser.add_argument("--datasets", nargs="+", choices=["tall", "wide", "singular", "diabetes"], default=["tall", "wide", "singular", "diabetes"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--deltas", nargs="+", type=float, default=[1., 10.])
    parser.add_argument("--alphas", nargs="+", type=float, default=[.0001, .001, .01])
    parser.add_argument("--l1-ratios", nargs="+", type=float, default=[.5, .9])
    parser.add_argument("--beta", type=float, default=.01)
    parser.add_argument("--max-sweeps", type=int, default=10000)
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--otr-policy", choices=["optimized", "radial"], default="optimized")
    parser.add_argument("--otr-iterations", type=int, default=100)
    parser.add_argument("--otr-gap", type=float, default=1e-6)
    parser.add_argument("--zeta", type=float, default=.01)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--zero-tolerance", type=float, default=1e-8)
    args = parser.parse_args(argv)
    if any(getattr(args, key) < 1 for key in ("max_sweeps", "otr_iterations", "threads", "repeats")) or args.warmups < 0:
        parser.error("Counts must be positive; warmups may be zero")
    if any(not np.isfinite(value) or value <= 0 for value in (args.beta, args.tol, args.otr_gap)) or not 0 < args.zeta < 1:
        parser.error("Require positive finite beta/tolerances and 0<zeta<1")
    if any(not np.isfinite(value) or value < 0 for value in args.deltas + args.alphas + [args.zero_tolerance]) or any(seed < 0 for seed in args.seeds):
        parser.error("Penalties/tolerance must be finite nonnegative, and seeds nonnegative")
    if any(not np.isfinite(value) or not 0 <= value <= 1 for value in args.l1_ratios):
        parser.error("l1 ratios must lie in [0,1]")
    if args.module_dir:
        sys.path.insert(0, str(args.module_dir.resolve()))
    import l0l2
    from l0l2 import linearmodel as lm
    import scipy
    import sklearn
    from threadpoolctl import threadpool_info, threadpool_limits
    args.output.mkdir(parents=True, exist_ok=True)
    sources = {}
    for path in (Path(__file__), Path(reference.__file__), Path(geometry.__file__)):
        data = path.read_bytes()
        sources[path.name] = hashlib.sha256(data).hexdigest()
        (args.output / path.name).write_bytes(data)
    env = dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
               source_sha256=sources, extension=l0l2.__file__, extension_sha256=hashlib.sha256(Path(l0l2.__file__).read_bytes()).hexdigest())
    env["revision"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=geometry.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    env["working_tree_changes"] = subprocess.run(["git", "status", "--porcelain"], cwd=geometry.ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    protocols = ["free", "linked"] if args.protocol == "both" else [args.protocol]
    reports = {}
    for protocol in protocols:
        (args.output / protocol).mkdir(exist_ok=True)
        reports[protocol] = dict(complete=False, protocol=protocol, configuration={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                                 environment=env, datasets=[], runs=[], warmups=[])
    failures = 0
    with threadpool_limits(limits=args.threads):
        env["threadpools"] = threadpool_info()
        for name in args.datasets:
            for seed in args.seeds:
                a, b, test, targets, prep = reference.prepare(*reference.dataset(name, seed), seed)
                for report in reports.values():
                    report["datasets"].append(dict(dataset=name, seed=seed, training_samples=len(b), preprocessing=prep))
                for repeat in range(-args.warmups, args.repeats):
                    jobs = [("native", method, delta, None, None) for delta in args.deltas for method in ("bcr", "wbcr", "otr")]
                    jobs += [(protocol, *job) for protocol in protocols for job in reference_jobs(args, protocol, len(b))]
                    for index in np.random.default_rng(seed + repeat + args.warmups).permutation(len(jobs)):
                        protocol, method, delta, alpha, ratio = jobs[index]
                        row = dict(dataset=name, seed=seed, repeat=repeat, training_samples=len(b), features=a.shape[1],
                                   method=method, delta=delta, alpha=alpha, l1_ratio=ratio, timing_shared=False)
                        try:
                            x, elapsed, diagnostic = (reference.fit_native(lm, a, b, method, delta, args) if protocol == "native" else
                                                       reference.fit_sklearn(a, b, alpha, ratio, args))
                            row.update(diagnostic)
                            row["fit_seconds"] = elapsed
                            row["has_candidate"] = x is not None
                            if x is not None:
                                row.update(metrics(a, b, test, targets, x, args, delta))
                        except Exception as error:
                            row.update(status="exception", usable=False, error=f"{type(error).__name__}: {error}")
                        if repeat >= 0:
                            failures += not row["usable"]
                        for position, destination in enumerate(protocols if protocol == "native" else [protocol]):
                            stored = copy.deepcopy(row)
                            stored["timing_shared"] = protocol == "native" and position > 0
                            (reports[destination]["runs"] if repeat >= 0 else reports[destination]["warmups"]).append(stored)
                            if reports[destination]["runs"]:
                                save(reports[destination], args.output / destination, args.beta)
                        print(f'{name} repeat={repeat} {protocol} {method} delta={delta} alpha={alpha} ratio={ratio}: {row["status"]}', flush=True)
    for protocol, report in reports.items():
        report["complete"] = True
        save(report, args.output / protocol, args.beta)
    print(f'Reports: {args.output.resolve()}; {failures} unresolved fresh measured fits', flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
