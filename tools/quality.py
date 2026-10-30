"""Run optional native analysis/coverage with explicit failures and retained reports."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET


def cppcheck(root: Path, build: Path, args: argparse.Namespace) -> int:
    """Analyze actual translation units; retain all diagnostics and gate chosen severities."""
    database = build / "compile_commands.json"
    if not database.is_file():
        raise ValueError("No compile_commands.json; configure a Ninja/Makefiles analysis build")
    entries = json.loads(database.read_text(encoding="utf-8"))
    if not entries:
        raise ValueError("Empty compilation database; enable tests, examples or Python bindings")
    report = build / "cppcheck"
    if not report.resolve().is_relative_to(build):
        raise ValueError("Analyzer report directory escapes the build directory")
    report.mkdir(parents=True, exist_ok=True)
    cache = report / "cache"
    if not cache.resolve().is_relative_to(build):
        raise ValueError("Analyzer cache directory escapes the build directory")
    cache.mkdir(exist_ok=True)
    command = [args.tool, f"--project={database}", f"--std={args.standard}",
               "--enable=warning,performance,portability", "--inline-suppr",
               "--xml", "--xml-version=2", "--error-exitcode=2",
               f"--cppcheck-build-dir={cache}", f"-j{args.jobs}",
               f"--suppressions-list={root / 'tools/cppcheck-suppressions.txt'}"]
    if args.library:
        command.append(f"--library={args.library}")
    version = subprocess.run([args.tool, "--version"], text=True, capture_output=True, check=True)
    (report / "version.txt").write_text(version.stdout, encoding="utf-8")
    completed = subprocess.run(command, cwd=root, text=True, capture_output=True)
    (report / "progress.txt").write_text(completed.stdout, encoding="utf-8")
    (report / "cppcheck.xml").write_text(completed.stderr, encoding="utf-8")
    # Command/configuration failures must not be mistaken for an empty clean report.
    try:
        document = ET.fromstring(completed.stderr)
    except ET.ParseError as error:
        raise ValueError(f"Cppcheck did not emit valid XML: {(completed.stdout + completed.stderr).strip()[:1500]}; inspect {report}") from error
    if document.tag != "results" or completed.returncode not in (0, 2):
        raise ValueError(f"Cppcheck failed with exit {completed.returncode}; inspect {report}")
    severities = set(args.fail_on.split(","))
    allowed = {"error", "warning", "performance", "portability", "style", "information"}
    if not severities <= allowed:
        raise ValueError(f"Unknown severity gate: {severities - allowed}")
    lines, failures = [], 0
    for diagnostic in document.findall("./errors/error"):
        severity = diagnostic.get("severity", "error")
        location = diagnostic.find("location")
        where = ""
        if location is not None:
            where = f"{location.get('file', '')}:{location.get('line', '')}: "
        lines.append(f"{where}{severity}: [{diagnostic.get('id')}] {diagnostic.get('msg', '')}")
        failures += severity in severities
    if completed.returncode == 2 and not lines:
        raise ValueError("Cppcheck returned a nonzero check status without any diagnostics")
    text = "\n".join(lines) + ("\n" if lines else "No enabled diagnostics.\n")
    (report / "cppcheck.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Cppcheck: {len(lines)} diagnostics, {failures} failing the {args.fail_on} gate; reports: {report}")
    return 1 if failures else 0


def reset_counters(build: Path) -> None:
    """Remove only native execution counters within the explicit build, preserving notes/binaries."""
    for path in build.rglob("*.gcda"):
        resolved = path.resolve()
        if not resolved.is_relative_to(build):
            raise ValueError(f"Coverage counter escapes the build directory: {path}")
        path.unlink()


def coverage(root: Path, build: Path, args: argparse.Namespace) -> int:
    """Run tests and produce native HTML, Cobertura, JSON and text reports, even on test failure."""
    if not (0 <= args.minimum_line <= 100 and 0 <= args.minimum_branch <= 100):
        raise ValueError("Coverage minimums must be percentages in [0, 100]")
    subprocess.run([sys.executable, "-m", "gcovr", "--version"], check=True)
    report = build / "coverage"
    if not report.resolve().is_relative_to(build):
        raise ValueError("Coverage report directory escapes the build directory")
    report.mkdir(parents=True, exist_ok=True)
    # A failed new report must not leave an old successful summary/entry point.
    for name in ("summary.json", "summary.txt", "coverage.xml", "index.html"):
        output = report / name
        if output.exists():
            if not output.resolve().is_relative_to(build):
                raise ValueError(f"Coverage output escapes the build directory: {output}")
            output.unlink()
    reset_counters(build)
    test_command = [args.ctest, "--test-dir", str(build), "--output-on-failure"]
    if args.config:
        test_command += ["-C", args.config]
    tests = subprocess.run(test_command, cwd=root, text=True, capture_output=True)
    (report / "ctest.log").write_text(tests.stdout + tests.stderr, encoding="utf-8")
    print(tests.stdout, end="")
    print(tests.stderr, end="", file=sys.stderr)
    command = [sys.executable, "-m", "gcovr", "--root", str(root),
               "--object-directory", str(build), "--gcov-executable", shlex.quote(args.gcov.replace("\\", "/")),
               "--filter", "l0l2/", "--filter", "python/",
               "--exclude-unreachable-branches", "--exclude-throw-branches",
               "--html-details", str(report / "index.html"),
               "--cobertura-pretty", "--cobertura", str(report / "coverage.xml"),
               "--json-summary", str(report / "summary.json"),
               "--txt", str(report / "summary.txt"), "--print-summary",
               "--fail-under-line", str(args.minimum_line),
               "--fail-under-branch", str(args.minimum_branch), str(build)]
    generated = subprocess.run(command, cwd=root, text=True, capture_output=True)
    (report / "gcovr.log").write_text(generated.stdout + generated.stderr, encoding="utf-8")
    print(generated.stdout, end="")
    print(generated.stderr, end="", file=sys.stderr)
    summary_file = report / "summary.json"
    if not summary_file.is_file():
        return generated.returncode or 1
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    if summary.get("line_total", 0) == 0:
        raise ValueError("No project coverage data; build and run instrumented tests in this build directory")
    table = ("### Native C++ coverage\n\n| Metric | Covered | Total | Percent |\n|---|---:|---:|---:|\n"
             + "".join(f"| {kind.title()} | {summary.get(kind + '_covered', 0)} | "
                       f"{summary.get(kind + '_total', 0)} | {summary.get(kind + '_percent', 0)}% |\n"
                       for kind in ("line", "branch", "function")))
    print(table)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as output:
            output.write(table)
    return tests.returncode or generated.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    for operation in ("cppcheck", "coverage"):
        child = subparsers.add_parser(operation)
        child.add_argument("--root", type=Path, required=True)
        child.add_argument("--build", type=Path, required=True)
        if operation == "cppcheck":
            child.add_argument("--tool", default="cppcheck")
            child.add_argument("--jobs", type=int, default=2)
            child.add_argument("--fail-on", default="error")
            child.add_argument("--standard", default="c++20")
            child.add_argument("--library", type=Path)
        else:
            child.add_argument("--ctest", default="ctest")
            child.add_argument("--config", default="")
            child.add_argument("--gcov", default="gcov")
            child.add_argument("--minimum-line", type=float, default=0)
            child.add_argument("--minimum-branch", type=float, default=0)
    args = parser.parse_args()
    root, build = args.root.resolve(), args.build.resolve()
    if root == build or not build.is_dir():
        parser.error("Use an existing dedicated out-of-source build directory")
    if args.operation == "cppcheck" and args.jobs < 1:
        parser.error("Cppcheck requires positive jobs")
    try:
        return cppcheck(root, build, args) if args.operation == "cppcheck" else coverage(root, build, args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Quality check failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
