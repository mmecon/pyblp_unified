"""Time complete Petrin solves in fresh interpreters. Reject any change in the corresponding reference outputs."""
import argparse
import csv
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from petrin_compare import compare, fingerprint, read


HERE = Path(__file__).resolve().parent
REFERENCE = HERE/'petrin-959'
LABELS = ('previous-forward', 'parallel-adjoint', 'parallel-forward')
THREADS = ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')


def run(args, label, trial):
    prior = label.startswith('previous')
    adjoint = label.endswith('adjoint')
    workers = 1 if label == 'previous-adjoint' else args.workers
    output = args.output/f'{label}-{trial}.npz'
    package = args.previous if prior else args.current
    env = dict(os.environ, PYBLP_PATH=str(package.resolve()), PYTHONDONTWRITEBYTECODE='1')
    env.update(dict.fromkeys(THREADS, '1'))
    command = [sys.executable, str(HERE/'petrin_fit.py'), str(output), '--processes', str(workers)]
    if adjoint:
        command.append('--adjoint')
    elif not prior:
        command.append('--persistent')
    subprocess.run(command, env=env, check=True)
    data = read(output)
    reference = read(REFERENCE/('adjoint-1.npz' if adjoint else 'unified-1.npz'))
    if bool(data['adjoint']) != adjoint or int(data['workers']) != workers or bool(data['persistent']) != (not prior):
        raise ValueError(f'Unexpected mode for {label}.')
    fields = list(compare(reference, data))
    differences = [(k, gap) for k, same, gap, _, _ in fields if not same]
    if differences:
        raise ValueError(f'{label} differs from its reference: {differences}')
    return [label, str(data['version']), workers, trial, float(data['elapsed']), len(fields), fingerprint(data)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Create a new directory for all raw fit records.')
    parser.add_argument('--previous', type=Path, required=True, help='Directory containing the unified.5 pyblp package.')
    parser.add_argument('--current', type=Path, default=HERE.parent)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--runs', type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1 or args.workers < 2:
        parser.error('Choose at least one trial and at least two workers.')
    for folder in (args.previous, args.current):
        if not (folder/'pyblp/__init__.py').is_file():
            parser.error(f'Missing pyblp in {folder}.')
    args.output.mkdir()
    stats = {label: [] for label in ('previous-adjoint', *LABELS)}
    with (args.output/'timings.csv').open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['method', 'version', 'workers', 'trial', 'seconds', 'exact_fields', 'outputs_sha256'])
        # One fresh serial reference. Rotate the first six-worker method to vary the comparison order.
        schedule = [('previous-adjoint', 1)]
        for trial in range(1, args.runs+1):
            offset = (trial-1) % len(LABELS)
            schedule.extend((label, trial) for label in LABELS[offset:] + LABELS[:offset])
        for label, trial in schedule:
            row = run(args, label, trial)
            writer.writerow(row)
            f.flush()
            stats[label].append(row[4])
            print(f'{label} {trial} {row[4]:.4f} s, {row[5]} exact fields', flush=True)
    for label, values in stats.items():
        seconds = median(values)
        print(f'{label} median {seconds:.4f} s, {median(stats["previous-forward"])/seconds:.4f}x vs previous forward')


if __name__ == '__main__':
    main()
