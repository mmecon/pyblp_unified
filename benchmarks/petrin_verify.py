"""Recheck the stored fit, gradient and optimizer-path evidence. See petrin_compare.py for strict identity."""
from pathlib import Path
import argparse

import numpy as np
from petrin_compare import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=Path(__file__).with_name('petrin-959'))
    args = parser.parse_args()
    folder = args.directory
    candidate = read(folder/'adjoint-1.npz')
    for name in ('stock', 'unified'):
        fit = read(folder/f'{name}-1.npz')
        for step in (1, 2):
            prefix = f'step{step}_'
            for key in ('parameters', 'se', 'objective', 'micro_values'):
                np.testing.assert_allclose(candidate[prefix+key], fit[prefix+key], rtol=1e-5, atol=1e-8, err_msg=key)
            for key in ('optimization_iterations', 'objective_evaluations'):
                np.testing.assert_array_equal(candidate[prefix+key], fit[prefix+key])
            gap = np.abs(candidate[prefix+'parameters'] - fit[prefix+'parameters']).ravel()
            print(name, step, 'largest coefficient change in reference standard errors', (gap/fit[prefix+'se']).max())
    audit = np.loadtxt(folder/'audit.csv', delimiter=',')
    expected = sum(int(fit[f'step{s}_objective_evaluations']) - 1 + 2 * len(fit[f'step{s}_theta']) for s in (1, 2))
    if audit.shape != (expected, 5) or not np.isfinite(audit).all() or np.any(audit[:, :2] <= 0):
        raise ValueError('Incomplete paired audit')
    np.testing.assert_array_less(audit.max(axis=0)[2:], [1e-8, 5e-7, 2e-11])
    print('Paired evaluations', len(audit), 'max gaps', audit.max(axis=0)[2:])
    with np.load(folder/'work-gradient.npz') as data:
        current = dict(data)
    for name in ('stock', 'base', 'work'):
        with np.load(folder/f'{name}-gradient.npz') as ref:
            for field in ('points', 'W', 'direction', 'h'):
                np.testing.assert_array_equal(ref[field], current[field])
            gaps = []
            for key in ('q', 'g', 'micro', 'delta', 'tilde_costs'):
                left, right = ref['forward_'+key], current['adjoint_'+key]
                if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
                    raise ValueError(f'Invalid gradient probe {name} {key}')
                if name != 'stock':
                    np.testing.assert_array_equal(left, current['forward_'+key])
                    if key in ('delta', 'tilde_costs'):
                        np.testing.assert_array_equal(left, right)
                gaps.append(float(np.max(abs(left-right))))
            print(name, 'median seconds', np.median(ref['forward_times']), 'max gaps q, g, micro, delta, log cost', gaps)
    np.testing.assert_allclose(current['adjoint_g'], current['forward_g'], atol=2e-7, rtol=1e-9)
    q = current['forward_q']
    fd = (8*(q[3]-q[4]) - (q[5]-q[6]))/(12*current['h'])
    analytic = current['adjoint_g'][2] @ current['direction']
    np.testing.assert_allclose(analytic, fd, rtol=1e-5, atol=1e-5)
    print('Adjoint median seconds', np.median(current['adjoint_times']), 'directional derivative', analytic,
          'finite difference', fd, 'absolute gap', abs(analytic-fd))


if __name__ == '__main__':
    main()
