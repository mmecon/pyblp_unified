"""Check both parts of a fresh dynamic Petrin fit against the refined reference."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / 'results' / 'petrin_reference.json'


def fingerprint(folder, refined):
    """Include all stored numeric fields and trace rows, apart from clock readings."""
    out = {}
    for stem in ('pilot_search', 'pilot', 'W1', 'W2'):
        with np.load(folder / (stem + '.npz'), allow_pickle=False) as arrays:
            fields = {}
            for key in sorted(set(arrays.files) - {'seconds', 'inversion', 'stage_seconds'}):
                a = arrays[key]
                fields[key] = [a.dtype.str, list(a.shape), sha256(a.tobytes()).hexdigest()]
            out[stem] = fields
    clocks = {'calls.csv': {'seconds'},
              'derivatives.csv': {'seconds', 'ledger', 'paths', 'matrix', 'lu'}}
    for filename, omit in clocks.items():
        with (folder / filename).open(newline='') as f:
            rows = [{k: v for k, v in row.items() if k not in omit} for row in csv.DictReader(f)]
        out[filename] = [len(rows), sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()]
    extras = ['refinement.json'] if refined else ['W1_derivatives.json', 'W2_derivatives.json']
    for filename in extras:
        out[filename] = sha256((folder / filename).read_bytes()).hexdigest()
    stats = json.loads((folder / 'timing.json').read_text())
    for key in ('seconds', 'original_seconds', 'refinement_seconds', 'parent'):
        stats.pop(key, None)
    if stats['status'] != [True, True]:
        raise ValueError('Both stages must converge')
    out['counters_and_status'] = stats
    return out


def capture(root, tag):
    return {name: fingerprint(root / (tag + suffix), bool(suffix))
            for name, suffix in [('initial', ''), ('refined', '_final')]}


def verify(tag):
    if not re.fullmatch('[a-zA-Z0-9_]+', tag):
        raise ValueError('Invalid tag')
    root = HERE / 'petrin' / 'engine'
    actual = capture(root, tag)
    expected = json.loads(REFERENCE.read_text())
    if actual != expected:
        errors = []
        for stage, record in actual.items():
            for key, values in record.items():
                target = expected[stage].get(key)
                if values != target:
                    if isinstance(values, dict) and isinstance(target, dict):
                        errors += [f'{stage}/{key}/{k}' for k in set(values) | set(target)
                                   if values.get(k) != target.get(k)]
                    else:
                        errors.append(f'{stage}/{key}')
        raise ValueError(f'Exact reference check failed for {tag}: {errors}')
    timer = json.loads((root / (tag + '_final') / 'continuous.json').read_text())
    print(tag, 'matches all reference fields and trace rows, excluding clocks.',
          'Elapsed seconds', timer['uninterrupted_seconds'])


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python verify_fit.py TAG [TAG ...]')
    for arg in sys.argv[1:]:
        verify(arg)
