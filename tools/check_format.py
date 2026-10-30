"""Check changed C++ lines with clang-format 18, without modifying source files."""
import argparse
import difflib
from pathlib import Path
import re
import subprocess
import sys


def check(root, binary, base="HEAD", all_files=False):
    """Return nonzero for formatting drift or tool errors; preserve input files."""
    root = Path(root).resolve()
    if not (root / '.clang-format').is_file():
        raise ValueError('Missing .clang-format in the source root')
    version = subprocess.run([binary, '--version'], capture_output=True, text=True, check=True)
    if not re.search(r'clang-format version 18\.', version.stdout):
        raise ValueError('Use clang-format 18 (CI pins 18.1.8): ' + version.stdout.strip())

    def git(*args):
        return subprocess.run(['git', *args], cwd=root, capture_output=True, check=True).stdout

    # Include local untracked sources so a new solver is checked before staging.
    paths = git('ls-files', '-z', '--cached', '--others', '--exclude-standard').decode().split('\0')
    if not all_files:
        git('rev-parse', '--verify', base)
    tracked = set(git('ls-files', '-z', '--cached').decode().split('\0'))
    failures, checked = 0, 0
    for name in sorted(set(paths)):
        path = Path(name)
        if (not path.parts or path.parts[0] not in ('l0l2', 'python', 'tests', 'examples')
                or path.suffix not in ('.h', '.hpp', '.cpp', '.cc', '.cxx')):
            continue
        source = root / path
        if not source.is_file():
            continue
        if not source.resolve().is_relative_to(root):
            raise ValueError('Source path escapes repository: ' + name)
        ranges = []
        if not all_files and name in tracked:
            diff = git('diff', '--no-ext-diff', '--no-color', '--unified=0', base, '--', name).decode()
            for match in re.finditer(r'^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@', diff, re.MULTILINE):
                start, count = int(match[1]), int(match[2] or 1)
                if count:
                    ranges.append(f'--lines={start}:{start + count - 1}')
            if not ranges:
                continue
        original = source.read_bytes()
        result = subprocess.run([binary, '--style=file', f'--assume-filename={source}', *ranges],
                                cwd=root, input=original, capture_output=True, check=True)
        before = original.decode('utf-8').replace('\r\n', '\n')
        after = result.stdout.decode('utf-8').replace('\r\n', '\n')
        checked += 1
        if before != after:
            failures += 1
            sys.stdout.writelines(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                                     fromfile=name, tofile=name + ' (formatted)'))
    print(f'Formatting: {checked} files checked, {failures} need formatting.')
    return int(failures != 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--tool', default='clang-format')
    parser.add_argument('--base', default='HEAD', help='Compare committed and local changes against this revision')
    parser.add_argument('--all', action='store_true', help='Check every project C++ source, including legacy formatting')
    args = parser.parse_args()
    try:
        raise SystemExit(check(args.root, args.tool, args.base, args.all))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f'Formatting check failed: {error}', file=sys.stderr)
        raise SystemExit(2)
