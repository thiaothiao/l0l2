"""Generate isolated profiling headers and compare deterministic full paths."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import statistics
import subprocess


def prepare(destination):
    source = Path(__file__).resolve().parents[1] / 'l0l2/leastsquares/linear/bcrnew.hpp'
    text = source.read_text(encoding='utf-8')
    replacements = {
        '(S * inverse - Matrix<Scalar>::Identity(n, n)).norm()':
            'bcrnew_benchmark::measure(bcrnew_benchmark::Inverse, [&] { '
            'return (S * inverse - Matrix<Scalar>::Identity(n, n)).norm(); })',
        'const Vector<Scalar> gradient = a.transpose() * (a * value - b);':
            'const Vector<Scalar> gradient = bcrnew_benchmark::measure('
            'bcrnew_benchmark::Validation, [&]() -> Vector<Scalar> { '
            'return a.transpose() * (a * value - b); });',
        'lu = linearAlgebra.factor(S, rankTolerance);':
            'lu = bcrnew_benchmark::measure(bcrnew_benchmark::Factorization, [&] { '
            'return linearAlgebra.factor(S, rankTolerance); });',
    }
    for old, new in replacements.items():
        if text.count(old) != 1:
            raise RuntimeError('Profiling hook changed or missing: ' + old)
        text = text.replace(old, new)
    path = Path(destination) / 'l0l2/leastsquares/linear/bcrnew.hpp'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('#include "profile.hpp"\n' + text, encoding='utf-8')


def run(executable, repeats, cases):
    result = subprocess.run([str(Path(executable).resolve()), str(repeats)],
                            check=True, capture_output=True, text=True)
    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    if len(rows) != cases * repeats:
        raise RuntimeError('Benchmark returned incomplete data')
    return rows


def compare(baseline, optimized, repeats, cases):
    before, after = run(baseline, repeats, cases), run(optimized, repeats, cases)
    for left, right in zip(before, after):
        for field in ('rows', 'columns', 'repeat'):
            if left[field] != right[field]:
                raise RuntimeError('Benchmark cases differ')
        if not math.isclose(float(left['checksum']), float(right['checksum']),
                            rel_tol=1e-8, abs_tol=1e-8):
            raise RuntimeError('Benchmark solution checksum changed')
    summary = []
    for rows, columns in dict.fromkeys((r['rows'], r['columns']) for r in before):
        a = [r for r in before if (r['rows'], r['columns']) == (rows, columns)]
        b = [r for r in after if (r['rows'], r['columns']) == (rows, columns)]
        item = {'rows': int(rows), 'columns': int(columns)}
        for key, data in [('baseline', a), ('optimized', b)]:
            item[key] = {field: statistics.median(float(r[field]) for r in data)
                         for field in data[0] if field not in ('rows', 'columns', 'repeat')}
        item['speedup'] = item['baseline']['total_ms'] / item['optimized']['total_ms']
        summary.append(item)
    return {'baseline': str(baseline), 'optimized': str(optimized),
            'repeats': repeats, 'summary': summary, 'before': before, 'after': after}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--compare', nargs=2)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--cases', type=int, default=3)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    elif args.compare and args.output and args.repeats > 0 and args.cases > 0:
        report = compare(*args.compare, args.repeats, args.cases)
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(report['summary'], indent=2))
    else:
        parser.error('use --prepare DIR or --compare BASE OPT --output JSON')
