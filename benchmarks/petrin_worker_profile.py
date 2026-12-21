"""Measure market work for the adjoint at the original seven common points. Use separate builds."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

import numpy as np

from petrin_broyden import HERE, ENV, native
from petrin_broyden_audit import FLAGS
from petrin_workers import ENGINES


def inject(src, anchor, hook):
    if src.count(anchor) != 1:
        raise ValueError(f'Unexpected revision at {anchor}')
    return src.replace(anchor, hook + '\n' + anchor)


def instrument(src, out):
    shutil.copytree(src, out / 'src')
    for file, insertions in {
        'market': [
            ('    if theta.iter().any', '    let tick0 = std::time::Instant::now();'),
            ('    let mut counts = Counts::default();', '    let tick1 = tick0.elapsed().as_nanos();'),
            ('    let mut p = table.f;', '    let tick2 = tick0.elapsed().as_nanos();'),
            ('    let slopes: Vec<f64> = m', '    let tick3 = tick0.elapsed().as_nanos();'),
            ('    Ok(State {', '''    let tick4 = tick0.elapsed().as_nanos();
    eprintln!("F {} {} {} {} {} {}", m.year, tick1, tick2-tick1, tick3-tick2, tick4-tick3, counts.evals);''')],
        'adjoint': [
            ('        let mut lambda =', '        let tick = std::time::Instant::now();'),
            ('        Ok(g)', '''        let nanos = tick.elapsed().as_nanos();
        eprintln!("R {} {}", m.year, nanos);''')],
        'seven': [
            ('        let start = Instant::now();', '        eprintln!("BEGIN {}", i);'),
            ('        let full = s.evaluate', '        eprintln!("END {}", i);')],
    }.items():
        path = out / 'src' / (file + '.rs')
        code = path.read_text()
        for anchor, hook in insertions:
            code = inject(code, anchor, hook)
        path.write_text(code)
    subprocess.run(['rustc', *FLAGS, str(out / 'src' / 'seven.rs'), '-o', str(out / 'seven')], check=True)


def profile(log, point):
    # Only the adjoint score lies between these markers. Exclude the full forward check.
    lines = log.split(f'BEGIN {point}\n')[1].split(f'END {point}\n')[0].splitlines()
    result = []
    for prefix, columns in [('F', 6), ('R', 2)]:
        records = sorted([list(map(int, line.split()[1:])) for line in lines if line.startswith(prefix + ' ')])
        a = np.array(records, dtype=np.int64)
        if a.shape != (13, columns) or not np.array_equal(a[:, 0], np.arange(1981, 1994)):
            raise ValueError('Missing or duplicated market timings')
        result.append(a[:, 1:].sum(axis=0))
    return np.r_[result[0][:4], result[1]] / 1e6, result[0][4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--original', type=Path, required=True, help='MathEconLib f969e686 docs/petrin/src')
    args = parser.parse_args()
    args.output.mkdir()
    data = native._data_directory()
    inputs = args.output / 'inputs.txt'
    with np.load(HERE / 'petrin-959/work-gradient.npz') as f:
        np.savetxt(inputs, np.r_[f['points'].ravel(), f['W'].ravel()], fmt='%.17e')
        archive = f['adjoint_g']
    for key, src in zip(ENGINES, [args.original, native._SOURCE]):
        instrument(src, args.output / key)
    rows = []
    reference = None
    for pair in range(1, 8):
        for pos, engine in enumerate(ENGINES if pair % 2 else ENGINES[::-1], 1):
            output = args.output / f'{pair}-{engine}.csv'
            run = subprocess.run([str((args.output / engine / 'seven').resolve()), str(data), str(inputs),
                                  str(output), '7'], env=dict(ENV, PETRIN_WORKERS='7'), check=True,
                                 stderr=subprocess.PIPE, text=True)
            (args.output / f'{pair}-{engine}.log').write_text(run.stderr)
            a = np.loadtxt(output, delimiter=',')
            if a.shape != (7, 7716) or not np.isfinite(a).all() or not np.array_equal(a[:, 0], np.arange(7)):
                raise ValueError('Unexpected seven-point output')
            if reference is None:
                reference = a[:, 2:].tobytes()
            if reference != a[:, 2:].tobytes():
                raise ValueError('Seven-point results differ')
            for i, record in enumerate(a):
                values, evaluations = profile(run.stderr, i)
                prev = np.max(abs(record[3:16] - archive[i]))
                forward = np.max(abs(record[3:16] - record[17:30]))
                if prev > 5e-5 or forward > 1e-7:
                    raise ValueError('Gradient check failed')
                rows.append([pair, pos, engine, i, *values, evaluations, prev, forward,
                             sha256(record[2:].tobytes()).hexdigest()])
    with (args.output / 'profile.csv').open('x', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['pair', 'position', 'engine', 'point', 'setup_ms', 'inversion_ms', 'probabilities_ms',
                    'pricing_ms', 'reverse_ms', 'share_evaluations', 'gradient_gap_archive',
                    'gradient_gap_forward', 'result_sha256'])
        w.writerows(rows)
    for engine in ENGINES:
        times = np.array([row[4:9] for row in rows if row[2] == engine])
        print(engine, 'median summed market milliseconds', np.median(times, axis=0))


if __name__ == '__main__':
    main()
