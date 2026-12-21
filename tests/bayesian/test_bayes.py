"""Fast tests of the quasi-Bayes module (pyblp/bayes.py). Run as a script (``python test_bayes.py``) or with pytest.

1. Sampler engine on known targets (correlated normal, half-normal from a bound).
2. R-hat and ESS on iid, AR(1), and non-mixed chains.
3. Priors.
4. A small simulated BLP problem (demand only, then demand + supply): the quasi-posterior at the GMM estimate
   reproduces the GMM objective; the posterior centres near GMM with spreads close to the GMM SEs; joint draws of the
   linear parameters match their GMM SEs; results_at / compute / evaluate / two worker processes work.
"""

import time


import numpy as np
import pyblp
from pyblp import bayes

pyblp.options.verbose = False


# 1. sampler engine ----------------------------------------------------------------------------------------------------

def test_engine_correlated_normal():
    mean = np.array([1.0, -2.0, 0.5])
    sd = np.array([1.0, 0.1, 10.0])
    correlation = np.array([[1, 0.9, -0.5], [0.9, 1, -0.3], [-0.5, -0.3, 1]])
    covariance = correlation * np.outer(sd, sd)
    precision = np.linalg.inv(covariance)

    def log_target(x):
        d = x - mean
        return -0.5 * d @ precision @ d, None

    draws = []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        chain = bayes._adaptive_metropolis(
            log_target, mean + 3 * sd * rng.standard_normal(3), np.full(3, -np.inf), np.full(3, np.inf),
            np.eye(3), rng, warmup=3000, draws=10000
        )
        assert 0.15 < chain['acceptance'] < 0.45
        draws.append(chain['theta'])
    draws = np.stack(draws)
    flat = draws.reshape(-1, 3)
    for k in range(3):
        assert bayes.rhat(draws[..., k]) < 1.01
        se_of_mean = sd[k] / np.sqrt(bayes.ess_bulk(draws[..., k]))
        assert abs(flat[:, k].mean() - mean[k]) < 4 * se_of_mean
    assert np.allclose(np.cov(flat.T) / covariance, 1, atol=0.1)


def test_engine_bound():
    def log_target(x):
        return -0.5 * float(x[0] ** 2), None

    rng = np.random.default_rng(0)
    chain = bayes._adaptive_metropolis(
        log_target, np.array([0.5]), np.array([0.0]), np.array([np.inf]), np.eye(1), rng, warmup=2000, draws=40000
    )
    x = chain['theta'][:, 0]
    assert x.min() >= 0
    assert abs(x.mean() - np.sqrt(2 / np.pi)) < 0.03
    assert abs(x.var() - (1 - 2 / np.pi)) < 0.03


# 2. diagnostics -------------------------------------------------------------------------------------------------------

def test_diagnostics():
    rng = np.random.default_rng(1)
    iid = rng.standard_normal((4, 1000))
    assert bayes.rhat(iid) < 1.01
    assert 3000 < bayes.ess_bulk(iid) < 5000
    assert 2500 < bayes.ess_tail(iid) < 5500

    rho = 0.9
    ar = np.zeros((4, 5000))
    for t in range(1, 5000):
        ar[:, t] = rho * ar[:, t - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal(4)
    expected = ar.size * (1 - rho) / (1 + rho)
    assert 0.6 * expected < bayes.ess_bulk(ar) < 1.5 * expected

    shifted = iid + np.array([[0], [0], [0], [2]])
    assert bayes.rhat(shifted) > 1.1


# 3. priors ------------------------------------------------------------------------------------------------------------

def test_priors():
    assert bayes.Flat()(3.0) == 0
    assert np.isclose(bayes.Normal(1, 2)(3) - bayes.Normal(1, 2)(1), -0.5)
    assert bayes.HalfNormal(1)(-0.1) == -np.inf
    assert np.isclose(bayes.HalfNormal(2)(2) - bayes.HalfNormal(2)(0), -0.5)
    assert bayes.LogNormal(0, 1)(0) == -np.inf
    assert np.isclose(bayes.LogNormal(0, 1)(1), 0)
    assert bayes.Uniform(0, 2)(3) == -np.inf and np.isclose(bayes.Uniform(0, 2)(1), -np.log(2))
    assert bayes.Custom(lambda x: -abs(x), lower=-1, upper=1)(2) == -np.inf


# 4. a small simulated BLP problem -------------------------------------------------------------------------------------

def simulate(T=40, J=20, seed=0):
    """Logit with one random coefficient on x, prices endogenous through a supply side (Bertrand-Nash). With fewer
    markets sigma becomes weakly identified (e.g., T=25, J=16: estimate 0.59, SE 1.09, and the objective is far from
    quadratic, so the quasi-posterior sd, 0.49, is well below the SE). The calibration checks below need T=40."""
    id_data = pyblp.build_id_data(T=T, J=J, F=10)
    simulation = pyblp.Simulation(
        product_formulations=(
            pyblp.Formulation('1 + prices + x'), pyblp.Formulation('0 + x'), pyblp.Formulation('0 + x + z')
        ),
        product_data={'market_ids': id_data.market_ids, 'firm_ids': id_data.firm_ids},
        beta=[1, -2, 1], sigma=1, gamma=[1, 4], xi_variance=0.2, omega_variance=0.2, correlation=0.7,
        integration=pyblp.Integration('product', 9), seed=seed
    )
    results = simulation.replace_endogenous()
    data = {k: results.product_data[k] for k in results.product_data.dtype.names}
    blp = pyblp.build_blp_instruments(pyblp.Formulation('0 + x'), results.product_data)
    data['demand_instruments'] = np.c_[data['z'], data['z'] ** 2, blp]
    data['supply_instruments'] = np.c_[data['x'] ** 2, blp]
    return simulation, data


def check_against_gmm(posterior, tolerance=0.5, tolerance_sd=(0.6, 1.6)):
    """Posterior medians within tolerance SEs of GMM; posterior sds between tolerance_sd times the SEs. (Medians,
    because a skewed quasi-posterior has its mean away from the mode: in the demand-only simulation the objective
    rises 0.7 one SE below the sigma estimate but 1.3 one SE above it.)"""
    s = posterior.summary()
    distance = np.abs(s['median'] - s['gmm']) / s['gmm_se']
    ratio = s['sd'] / s['gmm_se']
    assert np.all(distance < tolerance), (s['names'], distance)
    assert np.all((ratio > tolerance_sd[0]) & (ratio < tolerance_sd[1])), (s['names'], ratio)
    assert np.nanmax(s['rhat']) < 1.05
    return distance, ratio


def test_demand_only():
    simulation, data = simulate()
    problem = pyblp.Problem(simulation.product_formulations[:2], data, integration=simulation.integration)
    results = problem.solve(sigma=0.5, optimization=pyblp.Optimization('l-bfgs-b', {'gtol': 1e-10}))
    sampler = pyblp.QuasiBayes(results)
    assert sampler.names == ['sigma[x, x]'] and sampler.linear_names == ['beta[1]', 'beta[prices]', 'beta[x]']

    # the objective at the GMM estimate is the GMM objective, and the concentrated beta is the GMM beta
    at_gmm = sampler.evaluate(sampler.start)
    assert np.isclose(at_gmm['objective'][0], results.objective, rtol=1e-8)
    assert np.allclose(at_gmm['beta'][0], results.beta.ravel(), rtol=1e-6)

    # the conditional covariance of the linear parameters given theta is part of the GMM covariance
    gmm_linear_se = results.beta_se.ravel()
    assert np.all(np.sqrt(np.diag(sampler.linear_covariance)) <= gmm_linear_se * 1.05)

    start = time.time()
    posterior = sampler.sample(draws=1000, warmup=500, chains=2, seed=0, progress=False)
    elapsed = time.time() - start
    distance, ratio = check_against_gmm(posterior)
    print(posterior)
    print(f"demand only: {elapsed:.1f} s, |median - GMM| / SE max {distance.max():.2f}, sd / SE {ratio.round(2)}")

    # post-estimation at draws
    at_draw = posterior.results_at(0, 0)
    assert np.isclose(at_draw.sigma[0, 0], posterior.theta[0, 0, 0])
    assert np.allclose(at_draw.beta.ravel(), posterior.beta[0, 0])
    elasticities = posterior.compute(lambda r: r.extract_diagonal_means(r.compute_elasticities()).mean(), draws=20)
    assert elasticities.shape == (20,) and np.all(elasticities < 0)


def test_warm_start_hook():
    """Writing into OptimizationProgress.delta sets where the next contraction starts (what _WarmStart relies on)."""
    simulation, data = simulate(T=15)
    problem = pyblp.Problem(simulation.product_formulations[:2], data, integration=simulation.integration)
    results = problem.solve(sigma=0.5, optimization=pyblp.Optimization('l-bfgs-b', {'gtol': 1e-10}))
    sampler = pyblp.QuasiBayes(results)
    counts = []

    def routine(initial, bounds, objective_function, *_, **__):
        _, _, progress = objective_function(sampler.start)
        counts.append(progress.contraction_evaluations.sum())
        _, _, progress = objective_function(sampler.start)
        counts.append(progress.contraction_evaluations.sum())
        progress.delta[...] = 50.0
        objective, _, progress = objective_function(sampler.start)
        counts.append(progress.contraction_evaluations.sum())
        raise bayes._SamplingDone

    sampler._solve_with(routine)
    assert counts[2] > 5 * counts[1], counts  # restarting at the solution is cheap, at a poisoned delta it is not


def test_supply_and_processes():
    simulation, data = simulate(seed=1)
    problem = pyblp.Problem(simulation.product_formulations, data, integration=simulation.integration)
    results = problem.solve(
        sigma=0.5, beta=[None, -1.5, None], optimization=pyblp.Optimization('l-bfgs-b', {'gtol': 1e-10})
    )
    sampler = pyblp.QuasiBayes(results, priors={'sigma[x, x]': bayes.HalfNormal(5)})
    assert sampler.names == ['sigma[x, x]', 'beta[prices]']
    assert sampler.linear_names == ['beta[1]', 'beta[x]', 'gamma[x]', 'gamma[z]']
    print(sampler)
    start = time.time()
    posterior = sampler.sample(draws=1000, warmup=500, chains=2, seed=1, processes=2, progress=False)
    elapsed = time.time() - start
    distance, ratio = check_against_gmm(posterior)
    print(posterior)
    print(f"demand + supply, 2 processes: {elapsed:.1f} s, |median - GMM| / SE max {distance.max():.2f}, "
          f"sd / SE {ratio.round(2)}")
    markups = posterior.compute(lambda r: r.compute_markups().mean(), draws=10)
    assert markups.shape == (10,) and np.all(markups > 0)


if __name__ == '__main__':
    print(pyblp.__file__, pyblp.__version__)
    for name, test in list(globals().items()):
        if name.startswith('test_') and callable(test):
            start = time.time()
            test()
            print(f"{name}: passed ({time.time() - start:.1f} s)")
