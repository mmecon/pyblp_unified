"""Check the optimized Bellman solver against the reference on independent randomized grids."""
from unittest.mock import patch

import numpy as np
import pyblp
from pyblp.markets.bayesian_beliefs import BeliefGrid


def main():
    rng = np.random.default_rng(815)
    total = converged = 0
    for i in range(100):
        points, beliefs, nodes = map(int, rng.integers([10, 2, 1], [51, 14, 18]))
        laws = tuple(zip(rng.normal(size=2), rng.uniform(-.97, .97, 2), np.exp(rng.normal(size=2))))
        spec = pyblp.BayesianBeliefs(laws, prior=(0., .4, 1.)[i % 3], belief_points=beliefs,
                                    value_bounds=(-6., 4.))
        draws = [(float(rng.uniform(-6., 4.)), float(rng.uniform(.1, .999)), hazard)
                 for hazard in (0., .02, .65, 1.)]
        draws.extend([(-1000., .95, .15), (1., .995, 0.)])
        results = []
        for enabled in (False, True):
            BeliefGrid.value.cache_clear()
            with patch.object(pyblp.options, 'dynamic_solver_fast_paths', enabled), np.errstate(under='ignore'):
                grid = BeliefGrid(spec, points, 4., nodes)
                results.append([grid.value(flow, beta, hazard, 1e-12, 100) for flow, beta, hazard in draws])
        for setting, ref, test in zip(draws, *results):
            for a, b in zip(ref, test):
                a, b = np.asarray(a), np.asarray(b)
                if (a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all()
                        or a.tobytes() != b.tobytes()):
                    raise AssertionError((i, points, beliefs, nodes, setting, np.max(np.abs(a - b))))
            total += 1
            converged += int(test[3])
    print(f'{pyblp.__version__}, seed 815, 100 randomized grids, {total} paired solves, {converged} converged.')
    print('Values, flow derivatives, iteration counts and convergence flags are byte-identical.')


if __name__ == '__main__':
    main()
