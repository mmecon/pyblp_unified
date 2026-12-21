"""Verify the bundled numerical records, medians and speedups without rerunning the fits."""
import csv
import json
from pathlib import Path
import re
from statistics import median

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    directory = Path(__file__).with_name('unified-3')
    keys = ('previous', 'updated')
    cases = {}
    for model, count in (('petrin', 13), ('auto', 39), ('repurchase', 42)):
        with np.load(directory/f'{model}.npz', allow_pickle=False) as data:
            names = [{k.split('__', 1)[1] for k in data if k.startswith(tag+'__')} for tag in keys]
            require(names[0] == names[1] and len(names[0])*2 == len(data), f'{model} keys differ')
            checked = 0
            for key in names[0]:
                a, b = [data[t+'__'+key] for t in keys]
                require(np.isfinite(a).all() and np.isfinite(b).all(), f'Invalid {model} {key}')
                if key == 'elapsed':
                    continue
                if key.endswith('_seconds'):
                    cases[key[:-8]] = [a, b]
                    continue
                require(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(),
                        f'Mismatch in {model} {key}')
                checked += 1
            require(checked == count, f'Expected {count} {model} outputs')
            print(f'{model} matched {count} numerical outputs byte for byte')
    trace = [(directory/f'auto-trace-{tag}.csv').read_bytes() for tag in keys]
    require(trace[0] and trace[0] == trace[1], 'Automobile trial paths differ')
    native = json.loads((directory/'auto-times.json').read_text())
    cases['Static automobile BLP'] = [native[tag] for tag in keys]
    logs = (directory/'petrin.txt').read_text()
    cases['Petrin with ten micro-moments'] = [
        list(map(float, re.findall(rf'^{tag} [0-9]+ ([0-9.]+) seconds', logs, re.M))) for tag in keys
    ]
    with (directory/'summary.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len(cases) == 10 and {r['workload'] for r in rows} == set(cases), 'Workloads differ')
    for row in rows:
        label = row['workload']
        before, after = cases[label]
        require(len(before) == len(after) == int(row['runs_per_variant']) == 3, label)
        require(np.all(np.asarray([before, after]) > 0), label)
        a, b = median(before), median(after)
        metrics = ['unified2_median_seconds', 'unified3_median_seconds', 'speedup', 'percent_time_saved']
        np.testing.assert_allclose([float(row[k]) for k in metrics], [a, b, a/b, 100*(1-b/a)], rtol=1e-13)
        print(f'{label}  {a:.5f} s to {b:.5f} s  {a/b:.2f}x')
    with (directory/'auto-accuracy.csv').open(newline='') as stream:
        checks = list(csv.DictReader(stream))
    require(len(checks) == 51 and all(r['pass'] == 'true' and 0 <= float(r['max_abs_gap']) <= float(r['limit'])
                                      for r in checks), 'Rust reference check failed')
    print('All 51 separate Rust tolerance checks passed.')


if __name__ == '__main__':
    main()
