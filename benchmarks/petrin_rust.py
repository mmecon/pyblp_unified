"""Time full fits in fresh interpreters. Run all six orders of the three implementations."""
import argparse
import csv
from itertools import permutations
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from petrin_compare import compare, fingerprint, read

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / 'petrin-959' / 'adjoint-1.npz'
METHODS = {
    'unified.6': ['--adjoint', '--processes', '6'],
    'rust-processes': ['--rust', '--processes', '6'],
    'rust-threads': ['--rust', '--threads', '6'],
}
LIMITS = ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
FIELDS = ['method', 'version', 'trial', 'processes', 'threads', 'seconds', 'exact_fields', 'outputs_sha256']


def check_fit(output, method, trial, reference):
    data = read(output)
    threads = method == 'rust-threads'
    rust = method != 'unified.6'
    version = '1.3.0+unified.7' if rust else '1.3.0+unified.6'
    if (str(data['version']) != version or bool(data['rust']) != rust or int(data['workers']) != 6
            or int(data['processes']) != (1 if threads else 6) or int(data['threads']) != (6 if threads else 1)
            or not data['adjoint'] or bool(data['persistent']) == threads):
        raise ValueError(f'Unexpected configuration in {output.name}.')
    fields = list(compare(reference, data))
    differences = [(k, gap) for k, same, gap, _, _ in fields if not same]
    if differences:
        raise ValueError(f'{output.name} differs from the original adjoint fit by {differences}')
    return [method, version, trial, int(data['processes']), int(data['threads']), float(data['elapsed']),
            len(fields), fingerprint(data)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Fresh directory for raw fits and the timing table.')
    parser.add_argument('--previous', type=Path, required=True, help='Directory containing unified.6 pyblp.')
    parser.add_argument('--current', type=Path, default=HERE.parent)
    args = parser.parse_args()
    for folder in (args.previous, args.current):
        if not (folder / 'pyblp' / '__init__.py').is_file():
            parser.error(f'Missing pyblp in {folder}.')
    reference = read(REFERENCE)
    args.output.mkdir()
    stats = {label: [] for label in METHODS}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env.update(dict.fromkeys(LIMITS, '1'))
    with (args.output / 'timings.csv').open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(FIELDS)
        for trial, order in enumerate(permutations(METHODS), 1):
            for method in order:
                path = args.output / f'{method}-{trial}.npz'
                package = args.previous if method == 'unified.6' else args.current
                env['PYBLP_PATH'] = str(package.resolve())
                subprocess.run([sys.executable, str(HERE / 'petrin_fit.py'), str(path), *METHODS[method]],
                               env=env, check=True)
                row = check_fit(path, method, trial, reference)
                writer.writerow(row)
                f.flush()
                stats[method].append(row[5])
    for method, values in stats.items():
        print(f'{method} median {median(values):.6f}s, {len(values)} trials, 56 identical outputs per fit.')


if __name__ == '__main__':
    main()
