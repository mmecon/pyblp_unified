"""Check the full demand, cost and survey gradient at fixed parameters on the published data."""
import argparse
from pathlib import Path
import time

import numpy as np
import petrin


def measure(problem, sigma, pi, micro, adjoint, weight, points, repeats):
    """Use one fixed W for every evaluation. Include fresh inversions and recomputed markups."""
    pyblp = petrin.pyblp
    values = []

    def probe(initial, bounds, objective, callback):
        for theta in points:
            times = []
            for _ in range(repeats):
                start = time.perf_counter()
                q, g, info = objective(theta.copy())
                times.append(time.perf_counter() - start)
            values.append((q, g, info.micro.ravel(), info.delta.ravel(), info.tilde_costs.ravel(), times))
        return initial, True
    extra = {'petrin_adjoint': True} if adjoint else {}
    problem.solve(sigma=sigma, pi=pi, method='1s', initial_update=False, optimization=pyblp.Optimization(probe),
                  iteration=pyblp.Iteration('squarem', {'atol': 1e-13}), W=weight,
                  W_type='clustered', se_type='clustered', micro_moments=micro, check_optimality='gradient',
                  error_behavior='raise', **extra)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--forward-only', action='store_true', help='For stock and pre-adjoint packages.')
    parser.add_argument('--output', type=Path, help='Save times and values at the seven fixed points.')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('Choose at least one repeat.')
    pyblp = petrin.pyblp
    pyblp.options.verbose = False
    problem, moments, sigma, pi = petrin.build()
    with np.load(args.reference) as a:
        theta = a['step2_theta'].ravel()
        W = a['step2_W']
    start = np.r_[sigma.diagonal()[sigma.diagonal() != 0], pi[pi != 0]]
    interior = .5 * (start + theta)
    direction = np.random.default_rng(959).normal(size=theta.size)
    direction /= np.linalg.norm(direction)
    h = 2e-4
    points = [start, theta, interior, interior + h*direction, interior - h*direction,
              interior + 2*h*direction, interior - 2*h*direction]
    observations = dict(points=np.stack(points), W=W, direction=direction, h=h, version=pyblp.__version__)

    def run(adjoint):
        label = 'adjoint' if adjoint else 'forward'
        result = measure(problem, sigma, pi, moments, adjoint, W, points, args.repeats)
        for key, column in zip(('q', 'g', 'micro', 'delta', 'tilde_costs', 'times'), zip(*result)):
            observations[f'{label}_{key}'] = np.stack(column)
        print(pyblp.__version__, label, 'median seconds', np.median(observations[f'{label}_times']), flush=True)
        return result

    forward = run(False)
    if not args.forward_only:
        reverse = run(True)
    if args.output:
        with args.output.open('xb') as f:
            np.savez_compressed(f, **observations)
    if args.forward_only:
        return
    for i, (fwd, adj) in enumerate(zip(forward, reverse)):
        print(f'point {i}', 'objective gap', abs(fwd[0]-adj[0]), 'max gradient gap',
              abs(fwd[1]-adj[1]).max(), 'micro gap', abs(fwd[2]-adj[2]).max())
        np.testing.assert_allclose(adj[0], fwd[0], atol=1e-8, rtol=1e-11)
        np.testing.assert_allclose(adj[1], fwd[1], atol=2e-7, rtol=1e-9)
        np.testing.assert_allclose(adj[2], fwd[2], atol=2e-11, rtol=0)
        np.testing.assert_array_equal(adj[3], fwd[3])
        np.testing.assert_array_equal(adj[4], fwd[4])
    diff = (8*(forward[3][0]-forward[4][0]) - (forward[5][0]-forward[6][0])) / (12*h)
    analytic = reverse[2][1] @ direction
    print('Directional derivative', analytic, 'finite difference', diff, 'gap', abs(analytic-diff))
    np.testing.assert_allclose(analytic, diff, rtol=1e-5, atol=1e-5)
    print('Median seconds for one objective and gradient (forward, adjoint)',
          np.median([v[-1] for v in forward]), np.median([v[-1] for v in reverse]))


if __name__ == '__main__':
    main()
