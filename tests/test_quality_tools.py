"""Regression tests for quality-gate semantics, failed tests, and counter cleanup."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("l0l2_quality", Path(__file__).resolve().parents[1] / "tools/quality.py")
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.build = self.root / "build"
        self.build.mkdir()
        (self.build / "compile_commands.json").write_text('[{"file":"test.cpp"}]')

    def analyze(self, severity, gate="error", returncode=2):
        diagnostic = f'<results><errors><error id="example" severity="{severity}" msg="fixture"/></errors></results>'
        args = argparse.Namespace(tool="cppcheck", jobs=1, fail_on=gate, standard="c++20", library=None)
        with patch.object(quality.subprocess, "run", side_effect=[
            subprocess.CompletedProcess([], 0, "Cppcheck fixture", ""),
            subprocess.CompletedProcess([], returncode, "", diagnostic),
        ]):
            result = quality.cppcheck(self.root, self.build, args)
        self.assertIn(severity, (self.build / "cppcheck/cppcheck.txt").read_text())
        return result

    def test_warnings_are_reported_and_gate_is_configurable(self):
        self.assertEqual(self.analyze("warning"), 0)
        self.assertEqual(self.analyze("warning", "error,warning"), 1)

    def test_error_diagnostic_fails_even_if_analyzer_returned_zero(self):
        self.assertEqual(self.analyze("error", returncode=0), 1)

    def test_invalid_analyzer_output_is_not_a_clean_result(self):
        args = argparse.Namespace(tool="cppcheck", jobs=1, fail_on="error", standard="c++20", library=None)
        with patch.object(quality.subprocess, "run", side_effect=[
            subprocess.CompletedProcess([], 0, "version", ""),
            subprocess.CompletedProcess([], 1, "", "configuration failed"),
        ]):
            with self.assertRaises(ValueError):
                quality.cppcheck(self.root, self.build, args)

    def test_reset_removes_only_execution_counters(self):
        for name in ("fixture.gcda", "fixture.gcno", "keep.txt"):
            (self.build / name).write_text("fixture")
        quality.reset_counters(self.build)
        self.assertFalse((self.build / "fixture.gcda").exists())
        self.assertTrue((self.build / "fixture.gcno").exists())
        self.assertTrue((self.build / "keep.txt").exists())

    def test_counter_symlink_cannot_delete_outside_build(self):
        outside = self.root / "outside.gcda"
        outside.write_text("keep")
        link = self.build / "escape.gcda"
        try:
            link.symlink_to(outside)
        except OSError:
            self.skipTest("Creating symlinks requires privileges on this Windows host")
        with self.assertRaises(ValueError):
            quality.reset_counters(self.build)
        self.assertEqual(outside.read_text(), "keep")

    def run_coverage(self, tests_status=0, report_status=0, line_total=10):
        args = argparse.Namespace(ctest="ctest", config="Debug", gcov="gcov", minimum_line=0, minimum_branch=0)
        def run(command, **kwargs):
            if "--version" in command:
                return subprocess.CompletedProcess(command, 0)
            if command[0] == "ctest":
                return subprocess.CompletedProcess(command, tests_status, "test output", "test errors" if tests_status else "")
            if report_status == 0:
                (self.build / "coverage/summary.json").write_text(json.dumps({
                    "line_total": line_total, "line_covered": line_total, "line_percent": 100,
                    "branch_total": 4, "branch_covered": 2, "branch_percent": 50,
                }))
            return subprocess.CompletedProcess(command, report_status, "coverage output", "")
        with patch.object(quality.subprocess, "run", side_effect=run), patch.dict(quality.os.environ, {}, clear=True):
            return quality.coverage(self.root, self.build, args)

    def test_failed_tests_fail_even_when_report_succeeds(self):
        self.assertEqual(self.run_coverage(tests_status=8), 8)
        self.assertTrue((self.build / "coverage/ctest.log").is_file())

    def test_failed_report_fails_even_when_tests_pass(self):
        self.assertEqual(self.run_coverage(report_status=2), 2)

    def test_failed_report_cannot_reuse_a_stale_success(self):
        report = self.build / "coverage"
        report.mkdir()
        (report / "summary.json").write_text('{"line_total": 100, "line_percent": 100}')
        (report / "index.html").write_text("old report")
        self.assertEqual(self.run_coverage(report_status=2), 2)
        self.assertFalse((report / "summary.json").exists())
        self.assertFalse((report / "index.html").exists())

    def test_empty_native_coverage_is_not_a_success(self):
        with self.assertRaises(ValueError):
            self.run_coverage(line_total=0)


if __name__ == "__main__":
    unittest.main()
