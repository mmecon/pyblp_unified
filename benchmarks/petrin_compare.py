"""Compare complete Petrin fits and summarize independent trials, including strict byte checks."""
import argparse
import csv
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re
from statistics import median

import numpy as np


def outputs(fit):
    return sorted(k for k in fit if k.startswith(('step1_', 'step2_')))


def fingerprint(fit):
    """Hash only model outputs. Exclude elapsed time, backend, version and worker count."""
    h = sha256()
    for name in outputs(fit):
        a = fit[name]
        h.update(repr((name, a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def read(path):
    with np.load(path, allow_pickle=False) as archive:
        fit = dict(archive)
    if len(outputs(fit)) != 56 or not all(np.isfinite(fit[k]).all() for k in outputs(fit)):
        raise ValueError(f'{path.name}: incomplete or nonfinite fit')
    for s in (1, 2):
        prefix = f'step{s}_'
        if not (fit[prefix+'converged'] and fit[prefix+'fp_ok']):
            raise ValueError(f'{path.name}: step {s} failed to converge')
        if np.max(abs(fit[prefix+'gradient'])) > 1e-4:
            raise ValueError(f'{path.name}: step {s} gradient exceeds optimizer tolerance')
    return fit


def compare(left, right):
    if outputs(left) != outputs(right):
        raise ValueError('Different fields')
    for key in outputs(left):
        a, b = left[key], right[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f'Different shape or type for {key}')
        gap = np.max(abs(a.astype(float) - b.astype(float)))
        scale = np.max(abs(a.astype(float)))
        yield key, a.tobytes() == b.tobytes(), gap, scale, gap/scale if scale else (np.inf if gap else 0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=Path(__file__).with_name('petrin-959'))
    parser.add_argument('--write', type=Path, help='Save new timings.csv and differences.csv here.')
    parser.add_argument('--strict', action='store_true', help='Fail if any of the three methods differ in bytes.')
    args = parser.parse_args()
    directory = args.directory
    methods = ('stock', 'unified', 'adjoint')
    fits = {m: read(directory/f'{m}-1.npz') for m in methods}
    rows = []
    for path in sorted(directory.glob('*.npz')):
        match = re.fullmatch(r'(stock|unified|adjoint)(-six)?-(\d+)', path.stem)
        if not match:
            continue
        m, six, trial = match.groups()
        data = read(path)
        if int(data['workers']) != (6 if six else 1) or bool(data['adjoint']) != (m == 'adjoint'):
            raise ValueError(f'Unexpected configuration in {path.name}')
        digest = fingerprint(data)
        rows.append([m, str(data['version']), int(data['workers']), int(trial), float(data['elapsed']), digest])
    if (directory/'timings.csv').exists():
        with (directory/'timings.csv').open(newline='') as f:
            saved = list(csv.reader(f))[1:]
        if not all(list(map(str, r)) in saved for r in rows):
            raise ValueError('Saved fit and timing record disagree')
        rows = [[m, v, int(n), int(i), float(t), h] for m, v, n, i, t, h in saved]
    times = {}
    for m, version, workers, trial, elapsed, digest in rows:
        if digest != fingerprint(fits[m]) or version != str(fits[m]['version']) or not 0 < elapsed < np.inf:
            raise ValueError(f'Inconsistent trial for {m}, workers={workers}, trial={trial}')
        times.setdefault((workers, m), []).append(elapsed)
    for (workers, m), trials in sorted(times.items()):
        sec = median(trials)
        ratio = ''
        if (workers, 'adjoint') in times:
            ratio = f', {sec/median(times[workers, "adjoint"]):.4f}x adjoint time'
        print(f'{workers} worker(s), {m}, {len(trials)} trial(s), median {sec:.5f} s{ratio}')
    differences = []
    for a, b in combinations(methods, 2):
        checks = list(compare(fits[a], fits[b]))
        differences.extend([[a, b, *c] for c in checks])
        print(a, b, 'byte-identical fields', sum(c[1] for c in checks), '/', len(checks))
        for name, identical, gap, scale, relative in checks:
            if name in ('step2_parameters', 'step2_se', 'step2_objective', 'step2_micro', 'step2_gradient'):
                print(f'  {name} max absolute gap {gap:.9g}')
    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
        for file, headers, records in [
                ('timings', 'model version workers trial seconds outputs_sha256', rows),
                ('differences', 'reference candidate field identical max_abs reference_peak max_abs_over_peak', differences)]:
            with (args.write/f'{file}.csv').open('x', newline='') as f:
                out = csv.writer(f, lineterminator='\n')
                out.writerow(headers.split())
                out.writerows(records)
    if args.strict and not all(row[3] for row in differences):
        raise SystemExit('Not byte-identical across methods.')


if __name__ == '__main__':
    main()
