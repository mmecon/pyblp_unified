"""Reproduce the repurchase comparison with isolated previous and current installations."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

for env_var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[env_var] = '1'

import numpy as np
import pyblp
from pyblp.markets.bayesian_beliefs import BeliefGrid, _grid


def setup(T, J, I, supply=False, large=False, ar1=False):
    rng = np.random.default_rng(815)
    n = T * J
    z = rng.normal(size=(n, 3))
    prices = np.exp(.1 * z[:, 0] + .15 * rng.normal(size=n))
    x = rng.normal(size=n)
    products = dict(
        market_ids=np.repeat(np.arange(T), J), periods=np.repeat(np.arange(T), J),
        panel_ids=np.zeros(n, int), x=x, prices=prices, firm_ids=np.tile(np.arange(J), T),
        product_ids=np.tile(np.arange(J), T), shares=np.full(n, .1/n), demand_instruments=z,
        supply_instruments=rng.normal(size=(n, 2)),
    )
    agents = dict(
        market_ids=np.repeat(np.arange(T), I), nodes0=np.tile(np.linspace(-1, 1, I), T),
        weights=np.full(T*I, 1/I), income=np.tile(np.linspace(3.2, 8, I), T),
    )
    beta = [-1.4, .25, -1.35]
    truth = beta[0] + beta[1]*x + beta[2]*prices + rng.normal(0, .08, n)
    forms = (pyblp.Formulation("1 + x + prices"), pyblp.Formulation("0 + x"))
    if supply:
        forms += (pyblp.Formulation("1 + x"),)
    beliefs = pyblp.BayesianBeliefs(
        ((-.8, .15, .55), (.25, .48, .7)), prior=.4, belief_points=11 if large else 5, value_bounds=(-6., 4.)
    )
    settings = dict(
        agent_data=agents, model="repurchase", discount_factor=.8 if large else .4,
        grid_points=50 if large else 10, quadrature_nodes=15 if large else 5, beliefs=None if ar1 else beliefs,
        costs_type="linear", allow_linear_costs=True,
    )
    generator = pyblp.DynamicProblem(forms, products, **settings)
    products["shares"] = generator.compute_shares(truth, [[.3]], beta=beta).ravel()
    problem = pyblp.DynamicProblem(forms, products, **settings)
    return problem, dict(sigma=[[.3]], delta=truth, beta=[np.nan, np.nan, beta[-1]]), np.array(beta)[:, None]


def identical(a, b, label):
    np.testing.assert_array_equal(a, b, err_msg=label)
    if a.dtype != b.dtype or a.tobytes() != b.tobytes():
        raise AssertionError(f'Bit patterns or data types changed in {label}.')


def run(outfile, runs):
    pyblp.options.digits = 3
    pyblp.options.verbose = False
    print(pyblp.__version__, pyblp.__file__, flush=True)
    data = {}
    def time_case(name, prepare, compute, extract):
        elapsed = []
        for rep in range(runs):
            obj = prepare()
            BeliefGrid.value.cache_clear()
            _grid.cache_clear()
            start = perf_counter()
            result = compute(obj)
            elapsed.append(perf_counter() - start)
            for key, value in extract(result).items():
                label = name + '/' + key
                value = np.asarray(value)
                assert np.all(np.isfinite(value)), label
                if rep:
                    identical(data[label], value, label)
                else:
                    data[label] = value.copy()
        data[name + '_seconds'] = elapsed
        print(name, np.round(elapsed, 5), 'median', round(np.median(elapsed), 5), flush=True)

    def panel_result(result):
        path, converged, jacobian, (shares, implied, sensitivities, details) = result
        assert converged
        return dict(path=path, jacobian=jacobian, shares=shares, implied=implied, sensitivities=sensitivities,
                    probabilities=details['belief_probabilities'])
    for name, dims, large in [('panel270', (6, 9, 5), False), ('panel24_default_grid', (4, 3, 2), True)]:
        problem, kw, beta = setup(*dims, large=large)
        def new_panel():
            return next(iter(problem._build_panels([[.3]], None, beta).values()))
        time_case(name, new_panel, lambda p: p.solve_inclusive_values(kw['delta'].ravel()), panel_result)

    for name, dims, supply, sample in [
        ('ar1_quasi', (6, 9, 5), False, False), ('ar1_likelihood_supply', (6, 3, 4), True, False),
        ('quasi', (6, 9, 5), False, False), ('likelihood_supply', (6, 3, 4), True, False),
        ('chain_quasi', (4, 2, 3), False, True), ('chain_likelihood_supply', (4, 2, 3), True, True)
    ]:
        problem, kw, beta = setup(*dims, supply=supply, ar1=name.startswith('ar1_'))
        def sampler():
            opts = dict(kw, covariance=.0001*np.eye(2))
            if supply:
                return pyblp.BayesianBLP(problem, **opts)
            return pyblp.QuasiBayes(problem, W=np.eye(problem.MD), **opts)
        if sample:
            def chain(s):
                return s.sample(draws=6, warmup=3, chains=1, initial=s.start[None, :],
                                processes=1, seed=82, progress=False)
            def fields(c):
                assert not np.any(c.failed)
                keys = ['theta', 'log_posterior', 'acceptance', 'evaluations', 'failed', 'outside',
                        'log_likelihood' if supply else 'objective']
                return {k: getattr(c, k) for k in keys}
            time_case(name, sampler, chain, fields)
        else:
            time_case(name, sampler, lambda s: s.evaluate([s.start + [.003, 0.]]), lambda x: x)
    with outfile.open('xb') as f:
        np.savez(f, **data)


def compare(old_file, new_file):
    with np.load(old_file) as old, np.load(new_file) as new:
        assert set(old.files) == set(new.files)
        for key in old.files:
            if key.endswith('_seconds'):
                before, after = np.median(old[key]), np.median(new[key])
                print(f'{key[:-8]}   {before:.5f}s -> {after:.5f}s    {before/after:.2f}x')
            else:
                print(key, 'max absolute difference', np.max(np.abs(new[key].astype(float) - old[key]), initial=0.))
                identical(old[key], new[key], key)
        print('All data types, shapes and bytes match for', sum('/' in k for k in old.files), 'arrays.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--record', type=Path)
    parser.add_argument('--compare', nargs=2, type=Path)
    parser.add_argument('--folder', type=Path, help='New folder to retain individual and combined measurements.')
    parser.add_argument('--previous', type=Path, default=Path(sys.prefix) / 'previous/unified.2/site-packages')
    parser.add_argument('--current', type=Path, help='Use a separate site-packages directory for the new version.')
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    elif args.record:
        run(args.record, args.runs)
    else:
        if not (args.previous / 'pyblp').is_dir():
            raise FileNotFoundError(args.previous)
        if args.folder:
            folder = args.folder
            folder.mkdir(parents=True)
        else:
            folder = Path(tempfile.mkdtemp(prefix='pyblp-repurchase-results-'))
        print('Output directory', folder, flush=True)
        versions = [('previous', args.previous), ('updated', args.current or '')]
        for trial in range(args.runs):
            for name, source in versions[::(-1 if trial % 2 else 1)]:
                target = folder / f'{name}-{trial}.npz'
                subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--record', str(target),
                                '--runs', '1'], check=True, env=dict(os.environ, PYTHONPATH=str(source)))
        for name, _ in versions:
            merged = {}
            for trial in range(args.runs):
                with np.load(folder / f'{name}-{trial}.npz') as raw:
                    for key in raw.files:
                        if key.endswith('_seconds'):
                            merged.setdefault(key, []).extend(raw[key])
                        elif trial:
                            identical(merged[key], raw[key], key)
                        else:
                            merged[key] = raw[key]
            with (folder / f'{name}.npz').open('xb') as f:
                np.savez(f, **merged)
        compare(folder / 'previous.npz', folder / 'updated.npz')
