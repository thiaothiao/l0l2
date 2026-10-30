"""Exercise formatting enforcement with a real formatter in isolated Git repositories."""
import argparse
from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import subprocess
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('check_format', Path(__file__).resolve().parents[1] / 'tools/check_format.py')
formatter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(formatter)


class FormattingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'l0l2').mkdir()
        (self.root / '.clang-format').write_text('BasedOnStyle: LLVM\n')
        (self.root / 'l0l2/legacy.hpp').write_text('int legacy(){return 0;}\n')
        self.git('init', '-q')
        self.commit()

    def git(self, *args):
        subprocess.run(['git', *args], cwd=self.root, check=True, capture_output=True)

    def commit(self):
        self.git('add', '.')
        self.git('-c', 'user.name=Format Tests', '-c', 'user.email=format@example.invalid', 'commit', '-qm', 'fixture')

    def check(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return formatter.check(self.root, TOOL, **kwargs)

    def test_unchanged_legacy_is_only_checked_in_full_audit(self):
        self.assertEqual(self.check(), 0)
        self.assertEqual(self.check(all_files=True), 1)

    def test_new_file_is_checked_without_modification(self):
        source = self.root / 'l0l2/new.hpp'
        source.write_text('int answer(){return 42;}\n')
        original = source.read_bytes()
        self.assertEqual(self.check(), 1)
        self.assertEqual(source.read_bytes(), original)
        source.write_text('int answer() { return 42; }\n')
        self.assertEqual(self.check(), 0)

    def test_tracked_changed_lines_are_checked(self):
        source = self.root / 'l0l2/new.hpp'
        source.write_text('int answer() { return 42; }\n')
        self.commit()
        source.write_text('int answer(){return 43;}\n')
        self.assertEqual(self.check(), 1)
        self.git('add', '.')
        self.assertEqual(self.check(), 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tool', default='clang-format')
    TOOL = parser.parse_args().tool
    unittest.main(argv=['test_format.py'])
