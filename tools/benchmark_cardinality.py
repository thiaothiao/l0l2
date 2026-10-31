"""Prepare an observation-call-free reference header or compare paired benchmark runs."""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TOKEN = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[()]', re.S)


def prepare(destination):
    """Remove observation call expressions only in an isolated generated header."""
    destination = Path(destination).resolve()
    source = ROOT / 'l0l2/leastsquares/cardinality/solver.hpp'
    target = destination / 'l0l2/leastsquares/cardinality/solver.hpp'
    if target == source.resolve() or destination == ROOT:
        raise ValueError('Baseline must be generated outside the source tree files')
    text = source.read_text()
    replacements = []
    for match in re.finditer(r'\bemit\s*\(', text):
        if re.search(r'\bvoid\s*$', text[max(0, match.start()-20):match.start()]):
            continue
        depth = 1
        for token in TOKEN.finditer(text, match.end()):
            if token.group() == '(':
                depth += 1
            elif token.group() == ')':
                depth -= 1
                if depth == 0:
                    replacements.append((match.start(), token.end()))
                    break
        else:
            raise ValueError('Unbalanced observation call')
    for start, end in reversed(replacements):
        text = text[:start] + '(void)0' + text[end:]
    if len(replacements) < 10:
        raise ValueError('Expected all coordinator observation call sites')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('// Generated benchmark reference: observation call sites removed.\n' + text)
    print(f'Generated baseline with {len(replacements)} observation calls removed')


def compare(executables, repeats, iterations, workers):
    """Interleave runs; compare decisions and allocations separately from noisy timings."""
    outputs = [[], []]
    for trial in range(repeats):
        for index in ((0, 1) if trial % 2 == 0 else (1, 0)):
            process = subprocess.run([str(Path(executables[index]).resolve()), str(iterations), str(workers)], check=True, text=True, capture_output=True)
            outputs[index].append(json.loads(process.stdout))
    reference = outputs[0][0]
    for group in outputs:
        for sample in group:
            assert sample['value_digest'] == reference['value_digest'], 'Certified value envelopes differ'
            if workers == 1:
                assert sample['nodes'] == reference['nodes'], 'Deterministic search decisions differ'
                assert sample['global_new_calls'] == reference['global_new_calls'], 'Disabled hooks allocate'
    report = {'workers': workers, 'iterations': iterations, 'samples': outputs,
              'median_ms': [statistics.median(s['milliseconds'] for s in group) for group in outputs],
              'allocation_scope': 'global C++ new only; direct malloc/aligned allocation not instrumented'}
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare')
    parser.add_argument('--compare', nargs=2, metavar=('DISABLED', 'BASELINE'))
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path, help='Write a UTF-8 JSON report in addition to stdout')
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    elif args.compare:
        if min(args.repeats, args.iterations, args.workers) < 1:
            parser.error('Counts must be positive')
        report = compare(args.compare, args.repeats, args.iterations, args.workers)
        if args.output:
            args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    else:
        parser.error('Choose --prepare or --compare')
