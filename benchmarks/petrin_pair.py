"""Measure both complete two-step Petrin fits and compare all saved arrays byte for byte."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, default=Path(sys.prefix) / 'previous/unified.2/site-packages')
    parser.add_argument('--current', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--driver', type=Path, default=Path(__file__).with_name('petrin.py'))
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--processes', type=int, default=1)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    folder = args.out or Path(tempfile.mkdtemp(prefix='pyblp-petrin-'))
    if args.out:
        folder.mkdir(parents=True)
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env[key] = '1'
    print('Output directory', folder, flush=True)
    versions = [('previous', args.previous), ('updated', args.current)]
    times = {key: [] for key, _ in versions}
    reference = {}
    for trial in range(args.runs):
        for name, source in versions[::(-1 if trial % 2 else 1)]:
            if not (source / 'pyblp').is_dir():
                raise FileNotFoundError(source)
            target = folder / f'{name}-{trial}.npz'
            with target.with_suffix('.log').open('x') as out:
                subprocess.run([sys.executable, '-B', str(args.driver), 'estimate', str(args.processes), str(target)],
                               env=dict(env, PYBLP_PATH=str(source.resolve())), stdout=out,
                               stderr=subprocess.STDOUT, check=True)
            with np.load(target) as arrays:
                assert arrays['converged'].item() and arrays['micro'].size == 10
                times[name].append(float(arrays['elapsed']))
                print(name, trial+1, times[name][-1], 'seconds, objective', arrays['objective'].item(), flush=True)
                for key in arrays.files:
                    if key == 'elapsed':
                        continue
                    a = arrays[key]
                    if not np.all(np.isfinite(a)):
                        raise ValueError(f'Nonfinite {key}')
                    ref = reference.setdefault(key, a)
                    np.testing.assert_array_equal(a, ref, err_msg=key)
                    if a.dtype != ref.dtype or a.tobytes() != ref.tobytes():
                        raise AssertionError(f'Byte mismatch in {key}.')
    before, after = (np.median(times[name]) for name, _ in versions)
    print(f'Medians {before:.5f}s -> {after:.5f}s, {before/after:.3f}x')
    print('Identical arrays', list(reference))
    print('Largest absolute difference 0')


if __name__ == '__main__':
    main()
