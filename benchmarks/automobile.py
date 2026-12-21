"""Time the published automobile specification with two PyBLP installations and the standalone Rust fit.

The defaults use the pinned Python reference and the native executable in this project environment.
Alternatively supply the upstream docs/automobile-blp directory and compiled fit executable.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark', nargs='?', type=Path, default=Path(__file__).with_name('automobile-reference'))
    parser.add_argument('executable', nargs='?', type=Path, default=Path(sys.prefix) / 'share/pyblp/automobile-1.3.0+unified.3/fit')
    parser.add_argument('--previous', type=Path, default=Path(sys.prefix) / 'previous/unified.2/site-packages')
    parser.add_argument('--current', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    folder = args.out or Path(tempfile.mkdtemp(prefix='pyblp-auto-'))
    if args.out:
        folder.mkdir(parents=True)
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env[key] = '1'
    print('Output directory', folder, flush=True)
    versions = [('previous', args.previous), ('updated', args.current)]
    for _, source in versions:
        for name, digest in [('products', 'd203985e5caf6fbcf518ef4ca81748b06f749a3822277dddf8e77bc004859a01'),
                             ('agents', '40d0c6c0fcdaf6ae2b238f89d4ae7674f9419c81191908bd5c0cf86605a05cc8')]:
            path = source / f'pyblp/data/blp_{name}.csv'
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    data = args.current / 'pyblp/data'
    times = {key: [] for key in ('previous', 'updated', 'rust1', 'rust4', 'rust7')}
    reference = {}
    trial_trace = None
    for trial in range(args.runs):
        for name, source in versions[::(-1 if trial % 2 else 1)]:
            target = folder / f'{name}-{trial}'
            with target.with_suffix('.log').open('x') as out:
                subprocess.run([sys.executable, '-B', str(args.benchmark/'reference/refit_reference.py'),
                                str(data/'blp_agents.csv'), str(target)], env=dict(env, PYTHONPATH=str(source.resolve())),
                               stdout=out, stderr=subprocess.STDOUT, check=True)
            result = json.loads((target/'timing.json').read_text())
            assert all(stage['success'] for stage in result['stages'])
            times[name].append(result['seconds'])
            print(result['pyblp'], trial+1, result['seconds'], 'seconds', flush=True)
            trace = (target/'trace.csv').read_bytes()
            if trial_trace is None:
                trial_trace = trace
            assert trial_trace == trace
            for stage in range(3):
                with np.load(target / f'step{stage}.npz') as arrays:
                    for key in arrays.files:
                        label = f'{stage}/{key}'
                        a = arrays[key]
                        ref = reference.setdefault(label, a)
                        np.testing.assert_array_equal(a, ref, err_msg=label)
                        if a.dtype != ref.dtype or a.tobytes() != ref.tobytes():
                            raise AssertionError(f'Byte mismatch in {label}.')
    print(len(reference), 'arrays identical, complete PyBLP trial paths identical.', flush=True)
    # Rust validation uses this machine's actual estimates at all three stages.
    for stage in range(3):
        path = folder / 'reference' / str(stage)
        path.mkdir(parents=True)
        with np.load(folder / f'updated-0/step{stage}.npz') as arrays:
            for key in arrays.files:
                np.save(path / f'{key}.npy', arrays[key])
    with (folder/'verification.log').open('x') as out:
        subprocess.run([str(args.executable), str(data), str(folder/'verified'), '7', 'carry',
                        str(folder/'reference')], env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
    with (folder/'verified/accuracy.csv').open() as f:
        checks = list(csv.DictReader(f))
    assert all(c['pass'] == 'true' for c in checks)
    print(len(checks), 'Rust checks passed. Gaps versus the local PyBLP fit', flush=True)
    for check in checks:
        if check['mode'] == 'independent' and check['stage'] == '2':
            print(check['quantity'], check['max_abs_gap'], flush=True)
    for trial in range(5):
        for n in ((1, 4, 7), (4, 7, 1), (7, 1, 4))[trial % 3]:
            target = folder / f'rust{n}-{trial}'
            raw = subprocess.check_output([str(args.executable), str(data), str(target), str(n), 'carry'], env=env)
            target.with_suffix('.log').write_bytes(raw)
            for path in (folder/'verified').glob('stage*/*.bin'):
                assert path.read_bytes() == (target/path.parent.name/path.name).read_bytes()
            assert (target/'trials.csv').read_bytes() == (folder/'verified/trials.csv').read_bytes()
            elapsed = float(re.search(rb'elapsed=([0-9.]+)', raw).group(1))
            times[f'rust{n}'].append(elapsed)
            print('Rust', n, trial+1, elapsed, flush=True)
    (folder/'times.json').write_text(json.dumps(times, indent=2))
    for name in times:
        seconds = np.median(times[name])
        print(f'{name} {seconds:.6f}s, {np.median(times["previous"])/seconds:.2f}x vs unified.2, '
              f'{np.median(times["updated"])/seconds:.2f}x vs unified.3')


if __name__ == '__main__':
    main()
