"""Instrument fresh copies of the original and persistent Petrin Rust engines. No instrumented fits are timed."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

import numpy as np
from petrin_broyden import HERE, ENV, native

FLAGS = ['--edition=2021', '-C', 'target-cpu=native', '-C', 'codegen-units=1', '-O', '-Dwarnings']
HOOK = '''
        // Audit copy only. Serialize actual quantities after the combined score.
        {
            use std::io::Write;
            let file = std::fs::OpenOptions::new().create(true).append(true)
                .open(std::env::var("PETRIN_TRACE").unwrap()).unwrap();
            let mut out = std::io::BufWriter::new(file);
            for row in [x.as_slice(), &[obj], &grad, &ys[0].x, &ys[1].x, &extra.x, &wg.x] {
                for val in row { out.write_all(&val.to_le_bytes()).unwrap(); }
            }
            out.flush().unwrap();
        }
'''


def instrument(source, folder, root, inputs):
    shutil.copytree(source, folder / 'src')
    path = folder / 'src' / 'petrin.rs'
    code = path.read_text()
    anchor = '        let [d, _] = ys;'
    if code.count(anchor) != 1:
        raise ValueError('Use the pinned MathEconLib revision.')
    path.write_text(code.replace(anchor, HOOK + anchor))
    for main in ('main', 'seven'):
        subprocess.run(['rustc', *FLAGS, str(folder / 'src' / f'{main}.rs'), '-o', str(folder / main)], check=True)
    env = dict(ENV, PETRIN_TRACE=str(folder / 'calls.bin'))
    with (folder / 'fit.log').open('xb') as log:
        subprocess.run([str(folder / 'main'), str(root), str(folder / 'fit'), '6'], env=env, check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    env['PETRIN_TRACE'] = str(folder / 'common.bin')
    with (folder / 'common.log').open('xb') as log:
        subprocess.run([str(folder / 'seven'), str(root), str(inputs), str(folder / 'common.csv'), '6'],
                       env=env, check=True, stdout=log, stderr=subprocess.STDOUT)


def audit(folder):
    left, right = folder / 'original', folder / 'persistent'
    for name, count in [('calls', 136), ('common', 7)]:
        a, b = [np.fromfile(d / f'{name}.bin', dtype='<f8').reshape(count, 13 + 1 + 13 + 2407*2 + 10 + 73)
                for d in (left, right)]
        if not np.isfinite(a).all() or a.tobytes() != b.tobytes():
            raise ValueError(f'Native {name} traces differ.')
        with (folder / f'{name}.csv').open('x', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['call', 'objective', 'max_abs_gradient', 'original_sha256', 'persistent_sha256'])
            for i, (x, y) in enumerate(zip(a, b)):
                writer.writerow([i+1, x[13], np.max(abs(x[14:27])),
                                 sha256(x.tobytes()).hexdigest(), sha256(y.tobytes()).hexdigest()])
        print(count, name, 'records identical')
    # The independent forward evaluation includes all 73 x 13 derivatives, profiled IV and recovered costs.
    a, b = [np.loadtxt(d / 'common.csv', delimiter=',') for d in (left, right)]
    if (a.shape != (7, 7716) or not np.isfinite(b).all() or
            a[:, 2:].tobytes() != b[:, 2:].tobytes() or not np.array_equal(a[:, 0], np.arange(7))):
        raise ValueError('The seven-point calculations differ.')
    with np.load(HERE / 'petrin-959/work-gradient.npz') as data:
        gaps = np.column_stack([np.abs(b[:, 2] - data['adjoint_q']),
                                np.max(abs(b[:, 3:16] - data['adjoint_g']), axis=1),
                                np.max(abs(b[:, 3:16] - b[:, 17:30]), axis=1)])
    if not (gaps.max(axis=0) <= [1e-8, 5e-5, 1e-7]).all():
        raise ValueError('Common-point discrepancies exceeded the checks.')
    np.savetxt(folder / 'seven.csv', gaps, delimiter=',', comments='',
               header='objective_vs_archive,gradient_vs_archive,adjoint_vs_native_forward')
    print('Seven-point maximum discrepancies', gaps.max(axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--original', type=Path, required=True, help='MathEconLib docs/petrin/src at 3debf748.')
    args = parser.parse_args()
    args.output.mkdir()
    root = native._data_directory()
    inputs = args.output / 'inputs.txt'
    with np.load(HERE / 'petrin-959/work-gradient.npz') as data:
        np.savetxt(inputs, np.r_[data['points'].ravel(), data['W'].ravel()], fmt='%.17e')
    instrument(args.original, args.output / 'original', root, inputs)
    instrument(native._SOURCE, args.output / 'persistent', root, inputs)
    audit(args.output)


if __name__ == '__main__':
    main()
