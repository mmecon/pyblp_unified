"""Verify the paired fits, numerical traces and comparison to the PyBLP SQUAREM solver."""
import argparse
import csv
from pathlib import Path
import re
from statistics import median

import numpy as np
from petrin_broyden import HERE, PREVIOUS, digest, read_upstream
from petrin_compare import read, compare


def records(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_raw(raw, r, gaps, previous):
    pair = int(r['pair'])
    if r['engine'] == 'victor':
        rows = read_upstream(raw / f'victor-{pair}-')
        log = (raw / f'victor-{pair}.log').read_text()
        elapsed = float(re.search(r'solve_seconds=([0-9.]+)', log)[1])
    else:
        saved = read(raw / f'persistent-{pair}.npz')
        rows = {k: v for k, v in saved.items() if k.startswith(('0_', '1_', '2_'))}
        elapsed = float(saved['elapsed'])
        require(float(saved['wall']) == float(r['python_call_seconds']), 'Python time mismatch')
        for (k, same, gap, peak, ratio), entry in zip(compare(previous, saved), gaps, strict=True):
            require(k == entry['field'] and str(same) == entry['byte_identical'], f'Field mismatch {k}')
            require((gap, peak, ratio) == tuple(float(entry[n]) for n in
                    ('max_absolute_difference', 'reference_max', 'relative_to_max')), f'Mismatched errors {k}')
            if k.split('_', 1)[1] in ('parameters', 'se', 'objective', 'micro_values'):
                np.testing.assert_allclose(saved[k], previous[k], rtol=1e-5, atol=1e-8, err_msg=k)
    require(elapsed == float(r['solve_seconds']), 'Solve time mismatch')
    require(len(rows) == 73 and digest(rows) == r['result_sha256'], f'Output mismatch in {r["engine"]} {pair}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits', type=Path, default=HERE / 'petrin-broyden')
    parser.add_argument('--audit', type=Path, default=HERE / 'petrin-broyden')
    parser.add_argument('--raw', type=Path, help='Also check all five original and five persistent fits.')
    args = parser.parse_args()
    times = records(args.fits / 'timings.csv')
    gaps = records(args.fits / 'versus-unified7.csv')
    previous = read(PREVIOUS)
    require(len(gaps) == 56 and [g['field'] for g in gaps] == [r[0] for r in compare(previous, previous)],
            'Incomplete comparison')
    require(len(times) == 10 and len({r['result_sha256'] for r in times}) == 1, 'Expected five identical pairs')
    samples = {'victor': [], 'persistent': [], 'python_call': []}
    for i, r in enumerate(times):
        pair, pos = i // 2 + 1, i % 2 + 1
        engine = 'victor' if pair % 2 == pos % 2 else 'persistent'
        require((int(r['pair']), int(r['position']), r['engine']) == (pair, pos, engine), 'Incorrect order')
        require(r['workers'] == '6' and r['matching_rows'] == '73' and
                re.fullmatch('[a-f0-9]{64}', r['result_sha256']), 'Invalid trial')
        elapsed = float(r['solve_seconds'])
        require(0 < elapsed < np.inf, 'Invalid solve time')
        samples[engine].append(elapsed)
        if engine == 'persistent':
            wall = float(r['python_call_seconds'])
            require(elapsed <= wall < np.inf, 'Invalid API time')
            samples['python_call'].append(wall)
        if args.raw:
            check_raw(args.raw, r, gaps, previous)
    for name, count in (('calls', 136), ('common', 7)):
        trace = records(args.audit / f'{name}.csv')
        require(len(trace) == count, 'Incomplete trace')
        for i, row in enumerate(trace, 1):
            require(int(row['call']) == i and row['original_sha256'] == row['persistent_sha256'] and
                    re.fullmatch('[a-f0-9]{64}', row['original_sha256']) and
                    np.isfinite([float(row[k]) for k in ('objective', 'max_abs_gradient')]).all(), 'Bad trace')
    errors = np.loadtxt(args.audit / 'seven.csv', delimiter=',', skiprows=1)
    require(errors.shape == (7, 3) and (errors >= 0).all() and
            (errors <= [1e-8, 5e-5, 1e-7]).all(), 'Seven-point check failed')
    print('Five paired fits, 73 result groups, 136 score calls and seven common points verified.')
    print('Byte-identical fields against SQUAREM', sum(g['byte_identical'] == 'True' for g in gaps), '/ 56')
    for key, values in samples.items():
        print(key, f'median {median(values):.6f} seconds')


if __name__ == '__main__':
    main()
