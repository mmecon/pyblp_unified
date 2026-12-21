"""Verify the stored Petrin comparison, optionally against raw runs and the original Mac fit."""
import argparse
import csv
from itertools import permutations
import math
from pathlib import Path
from statistics import median

from petrin_compare import compare, fingerprint, read
from petrin_rust import check_fit, FIELDS, HERE, METHODS, REFERENCE


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, help='Recheck the corresponding raw NPZ files.')
    parser.add_argument('--original', type=Path, help='Also compare the original 9.33-second NPZ.')
    args = parser.parse_args()
    folder = HERE / 'petrin-rust'
    reference = read(REFERENCE)
    digest = fingerprint(reference)
    with (HERE / 'petrin-parallel/timings.csv').open(newline='') as f:
        historical = [r for r in csv.DictReader(f) if r['method'] == 'parallel-adjoint']
    require(len(historical) == 5 and all(r['outputs_sha256'] == digest for r in historical), 'Old digest changed.')
    original = median(float(r['seconds']) for r in historical)
    if args.original:
        old = read(args.original)
        require(float(old['elapsed']) == original and int(old['workers']) == 6 and old['adjoint']
                and all(same for _, same, *_ in compare(reference, old)), 'Original fit differs.')
    with (folder / 'timings.csv').open(newline='') as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == FIELDS, 'Unexpected timing columns.')
        rows = list(reader)
    expected = [(i, m) for i, order in enumerate(permutations(METHODS), 1) for m in order]
    require([(int(r['trial']), r['method']) for r in rows] == expected, 'Missing or out-of-order trials.')
    times = {key: [] for key in METHODS}
    for r in rows:
        method, trial = r['method'], int(r['trial'])
        require(r['version'] == ('1.3.0+unified.6' if method == 'unified.6' else '1.3.0+unified.7'),
                'Unexpected package version.')
        require((int(r['processes']), int(r['threads'])) == ((1, 6) if method == 'rust-threads' else (6, 1)),
                'Worker count changed.')
        seconds = float(r['seconds'])
        require(0 < seconds < math.inf and r['exact_fields'] == '56' and r['outputs_sha256'] == digest,
                f'Invalid result for {method} trial {trial}.')
        if args.raw:
            actual = check_fit(args.raw / f'{method}-{trial}.npz', method, trial, reference)
            require(list(map(str, actual)) == [r[k] for k in FIELDS], f'Raw timing mismatch for {method} {trial}.')
        times[method].append(seconds)
    for name, series in times.items():
        seconds = median(series)
        print(f'{name} median {seconds:.6f}s, range {min(series):.4f} to {max(series):.4f}s')
        print(f'{original/seconds:.4f}x vs original, {median(times["unified.6"])/seconds:.4f}x vs fresh baseline')
    trace = HERE / 'petrin-parallel/parallel-adjoint.csv'
    with trace.open(newline='') as f:
        records = list(csv.DictReader(f))
    require(len(records) == 139 and sum(int(r['adjoint']) for r in records) == 136, 'Incomplete trace.')
    for path in ('threads.csv', 'processes.csv'):
        require((folder / path).read_bytes() == trace.read_bytes(), f'Mismatched {path}.')
    print(f'18 timings, 56 identical output fields per fit and two complete 139-call traces verified. {digest}')


if __name__ == '__main__':
    main()
