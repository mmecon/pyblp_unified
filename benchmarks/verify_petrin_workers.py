"""Audit the worker challenge summaries. Optional directories recheck the underlying files."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
from statistics import median

import numpy as np
from petrin_workers import checks, ENGINES
from petrin_worker_profile import profile


def validate(ok, message):
    if not ok:
        raise ValueError(message)


def table(file):
    with file.open(newline='') as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    saved = Path(__file__).with_name('petrin-workers')
    parser.add_argument('--pairs', type=Path, help='Directory of raw full fits')
    parser.add_argument('--points', type=Path, help='Directory of raw profile output')
    args = parser.parse_args()
    pairs = table((args.pairs or saved) / 'pairs.csv')
    points = table((args.points or saved) / 'profile.csv')
    validate(len(pairs) == 28 and len(points) == 98, 'Missing data')
    fields = [k for k in pairs[0] if k.endswith('_sha256')]
    ref = [pairs[0][k] for k in fields]
    validate(len(ref) == 5 and all(re.fullmatch('[a-f0-9]{64}', h) for h in ref), 'Invalid reference')
    elapsed = {key: [] for key in ENGINES}
    for i, row in enumerate(pairs):
        series, pair, pos = i // 14 + 1, (i // 2) % 7 + 1, i % 2 + 1
        key = ENGINES[(pair + pos) % 2]
        validate([row[k] for k in ('series', 'pair', 'position', 'engine', 'workers')] ==
                 [str(series), str(pair), str(pos), key, '7'], 'Invalid trial order')
        t = float(row['solve_seconds'])
        validate(0 < t < np.inf and int(row['under_three']) == int(t < 3), 'Invalid timing')
        validate(ref == [row[k] for k in fields], 'Inconsistent model results')
        if args.pairs:
            if i % 14 == 0:
                validate(checks(args.pairs / f'serial-{series}') == ref, 'Inconsistent serial results')
            prefix = args.pairs / f'{series}-{pair}-{key}'
            validate(checks(prefix) == ref, 'Raw result mismatch')
            logged = re.findall(r'\bsolve_seconds=([0-9.]+)', prefix.with_suffix('.log').read_text())
            validate(len(logged) == 1 and t == float(logged[0]), 'Raw timing mismatch')
        elapsed[key].append(t)
    hashes, counts = {}, {}
    components = {key: [] for key in ENGINES}
    for i, row in enumerate(points):
        pair, pos, point = i // 14 + 1, (i // 7) % 2 + 1, i % 7
        key = ENGINES[(pair + pos) % 2]
        validate([row[k] for k in ('pair', 'position', 'engine', 'point')] ==
                 [str(pair), str(pos), key, str(point)], 'Invalid point order')
        h, n = row['result_sha256'], int(row['share_evaluations'])
        validate(hashes.setdefault(point, h) == h and counts.setdefault(point, n) == n and n > 0 and
                 re.fullmatch('[a-f0-9]{64}', h), 'Common-point disagreement')
        validate(0 <= float(row['gradient_gap_archive']) <= 5e-5 and
                 0 <= float(row['gradient_gap_forward']) <= 1e-7, 'Gradient checks failed')
        times = [float(row[k + '_ms']) for k in ('setup', 'inversion', 'probabilities', 'pricing', 'reverse')]
        validate(all(0 < v < np.inf for v in times), 'Invalid component timing')
        if args.points:
            stem = args.points / f'{pair}-{key}'
            if point == 0:
                log = stem.with_suffix('.log').read_text()
                data = np.loadtxt(stem.with_suffix('.csv'), delimiter=',')
            measured, calls = profile(log, point)
            validate(np.array_equal(times, measured) and calls == n, 'Invalid recorded profile')
            validate(sha256(data[point, 2:].tobytes()).hexdigest() == h, 'Incorrect point digest')
        components[key].append(times)
    for key in ENGINES:
        t = elapsed[key]
        print(key, 'series', median(t[:7]), median(t[7:]), 'overall', median(t),
              'range', min(t), max(t), 'under 3', sum(x < 3 for x in t))
        print('Summed market work in milliseconds', np.median(components[key], axis=0))
    print('Unified wins', sum(y < x for x, y in zip(*(elapsed[k] for k in ENGINES))))


if __name__ == '__main__':
    main()
