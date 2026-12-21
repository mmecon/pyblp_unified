"""Reproduce the six-worker Broyden comparison on Apple Silicon. Each fit gets a new Rust process."""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get('PYBLP_PATH', str(HERE.parent)))
from pyblp import petrin, petrin_native as native
from petrin_compare import compare, read

PREVIOUS = HERE / 'petrin-959' / 'adjoint-1.npz'
ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
for key in ('AUDIT_POINT', 'CHECK_DESIGN', 'FULL_FORWARD'):
    ENV.pop(key, None)


def digest(rows):
    h = sha256()
    for key in sorted(rows):
        value = rows[key]
        h.update(repr((key, value.shape, value.dtype.str)).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def read_upstream(prefix):
    """Use all named rows, excluding elapsed time from each stats vector."""
    rows = {}
    for step in (0, 1, 2):
        with Path(f'{prefix}{step}.csv').open() as f:
            for line in f:
                name, value = line.split(',', 1)
                a = np.fromstring(value, sep=',')
                if not np.isfinite(a).all() or a.size != np.prod(native._SHAPES[name]):
                    raise ValueError(f'Bad reference value for {name}.')
                rows[f'{step}_{name}'] = a[1:] if name == 'stats' else a
    if len(rows) != 73:
        raise ValueError('Missing reference fields.')
    return rows


def native_rows(result):
    rows = {}
    for step in (result.pilot, result.first, result.final):
        for name in native._SHAPES:
            if name == 'stats':
                a = np.array([step.optimization_iterations, step.objective_evaluations, step.rejected_trials], float)
            else:
                a = getattr(step, name)
            if a is not None:
                rows[f'{step.step}_{name}'] = a.ravel()
    return rows


def unified_fields(result, previous):
    """Collect all 56 fields of the standard two-step benchmark in PyBLP shapes."""
    out = {}
    for step in (result.first, result.final):
        prefix = f'step{step.step}_'
        for key in previous:
            if key.startswith(prefix):
                out[key] = np.asarray(getattr(step, key[len(prefix):]))
    return out


def differences(previous, fit, filename):
    records = list(compare(previous, fit))
    if len(records) != 56:
        raise ValueError('Missing PyBLP comparisons.')
    with filename.open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['field', 'byte_identical', 'max_absolute_difference', 'reference_max', 'relative_to_max'])
        writer.writerows(records)
    for step in (1, 2):
        for name in ('parameters', 'se', 'objective', 'micro_values'):
            k = f'step{step}_{name}'
            np.testing.assert_allclose(fit[k], previous[k], rtol=1e-5, atol=1e-8, err_msg=k)
    print(sum(int(row[1]) for row in records), 'of 56 saved fields match the old SQUAREM solver byte for byte.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Fresh directory for raw files.')
    parser.add_argument('--victor', type=Path, required=True, help='Original MathEconLib #959 executable.')
    parser.add_argument('--executable', type=Path, help='Built persistent worker executable.')
    args = parser.parse_args()
    args.output.mkdir()
    data = native._data_directory()
    previous = read(PREVIOUS)
    reference = None
    samples = {'victor': [], 'persistent': [], 'python_call': []}
    with (args.output / 'timings.csv').open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['pair', 'position', 'engine', 'workers', 'solve_seconds', 'python_call_seconds',
                         'matching_rows', 'result_sha256'])
        for pair in range(1, 6):
            order = ('victor', 'persistent') if pair % 2 else ('persistent', 'victor')
            for pos, engine in enumerate(order, 1):
                wall = ''
                if engine == 'victor':
                    prefix = args.output / f'victor-{pair}-'
                    proc = subprocess.run([str(args.victor.resolve()), str(data), str(prefix), '6'],
                                          capture_output=True, check=True, env=ENV)
                    (args.output / f'victor-{pair}.log').write_bytes(proc.stderr + proc.stdout)
                    elapsed = float(re.search(rb'solve_seconds=([0-9.]+)', proc.stdout)[1])
                    rows = read_upstream(prefix)
                    if reference is None:
                        reference = rows
                else:
                    start = time.perf_counter()
                    result = petrin.fit_broyden(workers=6, executable=args.executable)
                    wall = time.perf_counter() - start
                    samples['python_call'].append(wall)
                    elapsed = result.elapsed
                    rows = native_rows(result)
                    fields = unified_fields(result, previous)
                    if pair == 1:
                        differences(previous, fields, args.output / 'versus-unified7.csv')
                    np.savez_compressed(args.output / f'persistent-{pair}.npz', **rows, **fields,
                                        elapsed=elapsed, wall=wall)
                if digest(rows) != digest(reference):
                    gaps = [k for k in reference if k not in rows or reference[k].tobytes() != rows[k].tobytes()]
                    raise ValueError(f'Broyden results changed in {engine} trial {pair}, fields {gaps}.')
                samples[engine].append(elapsed)
                writer.writerow([pair, pos, engine, 6, elapsed, wall, len(rows), digest(rows)])
                f.flush()
                print(pair, engine, elapsed, wall, flush=True)
    for mode, times in samples.items():
        print(f'{mode} median {median(times):.6f}s, range {min(times):.6f} to {max(times):.6f}s.')


if __name__ == '__main__':
    main()
