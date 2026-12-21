"""Verify the stored timings, byte comparisons and the two pairs of Petrin optimizer traces."""
import argparse
import csv
from pathlib import Path
from statistics import median

import numpy as np
from petrin_compare import compare, fingerprint, read


HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, help='Also compare every saved NPZ file in the raw measurement directory.')
    args = parser.parse_args()
    folder = HERE/'petrin-parallel'
    reference = {
        'adjoint': read(HERE/'petrin-959/adjoint-1.npz'),
        'forward': read(HERE/'petrin-959/unified-1.npz'),
    }
    methods = ('previous-adjoint', 'previous-forward', 'parallel-adjoint', 'parallel-forward')
    times = {key: [] for key in methods}
    with (folder/'timings.csv').open(newline='') as f:
        for record in csv.DictReader(f):
            label = record['method']
            method = label.split('-')[1]
            trial = int(record['trial'])
            require(trial == len(times[label])+1, f'Unexpected trial number for {label}.')
            baseline = reference[method]
            require(int(record['exact_fields']) == 56 and record['outputs_sha256'] == fingerprint(baseline),
                    f'Digest mismatch for {label} trial {trial}.')
            require(int(record['workers']) == (1 if label == 'previous-adjoint' else 6), 'Wrong pool size.')
            require(record['version'] == ('1.3.0+unified.5' if label.startswith('previous') else '1.3.0+unified.6'),
                    'Unexpected package version.')
            seconds = float(record['seconds'])
            require(0 < seconds < np.inf, f'Invalid time for {label}.')
            times[label].append(seconds)
            if args.raw:
                data = read(args.raw/f'{label}-{trial}.npz')
                require(float(data['elapsed']) == seconds and str(data['version']) == record['version']
                        and int(data['workers']) == int(record['workers'])
                        and bool(data['adjoint']) == (method == 'adjoint')
                        and bool(data['persistent']) == label.startswith('parallel'), 'Run metadata mismatch.')
                require(all(same for _, same, *_ in compare(baseline, data)), f'Output mismatch for {label}.')
    require([len(times[label]) for label in methods] == [1, 5, 5, 5], 'Incomplete timing series.')
    for label, series in times.items():
        print(f'{label} median {median(series):.5f} s, range {min(series):.5f} to {max(series):.5f} s')
    for origin in ('previous-adjoint', 'previous-forward', 'parallel-forward'):
        ratio = median(times[origin])/median(times['parallel-adjoint'])
        print(f'Parallel adjoint speedup over {origin} {ratio:.4f}x')
    for previous, current, mode in [('serial-adjoint', 'parallel-adjoint', True), ('forward', 'parallel-forward', False)]:
        path = folder / f'{current}.csv'
        require(path.read_bytes() == (folder/f'{previous}.csv').read_bytes(), f'Different {previous} trace.')
        with path.open(newline='') as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == 139 and sum(r['type'] == 'report' for r in rows) == 3, 'Incomplete trace.')
        for i, row in enumerate(rows, start=1):
            require(int(row['call']) == i and int(row['adjoint']) == int(mode and row['type'] == 'scalar'),
                    'Unexpected trace ordering or derivative mode.')
        print(f'{current} matches all {len(rows)} calls in {previous}.')


if __name__ == '__main__':
    main()
