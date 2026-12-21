"""Reproduce the two seven-pair challenge on an M1 Pro. Use a fresh output directory."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
from statistics import median
import subprocess

from petrin_broyden import ENV, native

ENGINES = ('matheconlib', 'unified')
SUFFIXES = ('0.csv', '1.csv', '2.csv', '_price.f64', '_products.csv')


def checks(prefix):
    hashes = []
    for suffix in SUFFIXES:
        content = Path(str(prefix) + suffix).read_bytes()
        if not content:
            raise ValueError(f'Empty file {prefix}{suffix}')
        if suffix[0].isdigit():
            content, n = re.subn(rb'^stats,[^,\n]+,', b'stats,', content, flags=re.MULTILINE)
            if n != 1:
                raise ValueError('Expected exactly one elapsed time per stage.')
        hashes.append(sha256(content).hexdigest())
    return hashes


def run(root, data, executable, name, workers):
    prefix = root / name
    with (root / f'{name}.log').open('xb') as log:
        subprocess.run([str(executable.resolve()), str(data), str(prefix), str(workers)], check=True,
                       stdout=log, stderr=subprocess.STDOUT, env=ENV)
    times = re.findall(r'\bsolve_seconds=([0-9.]+)', (root / f'{name}.log').read_text())
    if len(times) != 1 or not 0 < float(times[0]) < float('inf'):
        raise ValueError(f'Invalid time for {name}')
    return float(times[0]), checks(prefix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--victor', type=Path, required=True, help='MathEconLib f969e686 fit binary.')
    parser.add_argument('--unified', type=Path, default=native._DEFAULT)
    args = parser.parse_args()
    args.output.mkdir()
    data = native._data_directory()
    engines = dict(zip(ENGINES, [args.victor, args.unified]))
    times = {key: [] for key in ENGINES}
    serial = None
    with (args.output / 'pairs.csv').open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['series', 'pair', 'position', 'engine', 'workers', 'solve_seconds',
                         'under_three', *[s + '_sha256' for s in SUFFIXES]])
        for series in (1, 2):
            _, ref = run(args.output, data, args.victor, f'serial-{series}', 1)
            if serial is not None and ref != serial:
                raise ValueError('Serial references differ.')
            serial = ref
            for pair in range(1, 8):
                order = ENGINES if pair % 2 else ENGINES[::-1]
                for pos, engine in enumerate(order, 1):
                    name = f'{series}-{pair}-{engine}'
                    elapsed, hashes = run(args.output, data, engines[engine], name, 7)
                    if hashes != ref:
                        raise ValueError(f'{name} differed from the serial fit.')
                    times[engine].append(elapsed)
                    writer.writerow([series, pair, pos, engine, 7, elapsed, int(elapsed < 3), *hashes])
                    f.flush()
                    print(name, elapsed, flush=True)
    for engine, t in times.items():
        print(engine, 'series', median(t[:7]), median(t[7:]), 'overall', median(t),
              'range', min(t), max(t), 'under 3', sum(x < 3 for x in t))
    print('Unified wins', sum(y < x for x, y in zip(*(times[k] for k in ENGINES))))


if __name__ == '__main__':
    main()
