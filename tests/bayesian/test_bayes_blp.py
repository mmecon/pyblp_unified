"""Tests of full-likelihood Bayesian BLP (pyblp/bayes_blp.py). Run as a script (``python test_bayes_blp.py``) or with
pytest.

1. The supply-side log Jacobian log|det(I - d eta / d p)| in O(I J^2) equals pyBLP's share-Hessian route.
2. The whole change of variables (shares, prices) -> (xi, omega) matches finite differences, log and linear costs.
3. Absorbed fixed effects integrated out = explicit dummies with flat priors (theta target up to a constant).
4. One market per pricing group gives the same likelihood as no pricing groups; multi-market groups and different
   demand/supply fixed effects raise.
5. Posterior on simulated data with normal errors (supply side; demand only with the log-price equation) covers the
   truth, has small R-hat, works with two processes, and post-estimation at draws works.
6. Speed-ups: the Sylvester log det(ds/d delta) equals slogdet; the batched contraction (padded, unequal market sizes)
   equals pyBLP market by market; both samplers give the same targets with batched=True and batched=False.
"""

import time


import contextlib
import re

import numpy as np
import pyblp
from pyblp.bayes_blp import _markups_and_log_jacobian
from pyblp.markets.problem_market import ProblemMarket
from pyblp.parameters import Parameters

from test_bayes import simulate

pyblp.options.verbose = False
ITERATION = pyblp.Iteration('squarem', {'atol': 1e-15})


@contextlib.contextmanager
def raises(exception, match=None):
    """Minimal pytest.raises, so that the tests also run as a script without pytest."""
    try:
        yield
    except exception as error:
        assert match is None or re.search(match, str(error)), str(error)
    else:
        raise AssertionError(f"{exception.__name__} was not raised.")


@contextlib.contextmanager
def quiet_collinearity():
    """The small FE problems have collinear BLP instruments, which the likelihood does not use."""
    tolerances = pyblp.options.collinear_atol, pyblp.options.collinear_rtol
    pyblp.options.collinear_atol = pyblp.options.collinear_rtol = 0
    try:
        yield
    finally:
        pyblp.options.collinear_atol, pyblp.options.collinear_rtol = tolerances


# 1. supply-side Jacobian ----------------------------------------------------------------------------------------------

def log_price_simulation(T=2, J=6, F=3, costs_type='log', gamma=(0.2, 0.3, 0.3), seed=3):
    """Prices in X1 and a lognormal coefficient on -log(prices) in X2, so that both first and second utility
    derivatives with respect to prices are nonzero."""
    id_data = pyblp.build_id_data(T=T, J=J, F=F)
    formulations = (
        pyblp.Formulation('1 + prices + x'), pyblp.Formulation('0 + I(-log(prices)) + x'),
        pyblp.Formulation('1 + x + z')
    )
    simulation = pyblp.Simulation(
        formulations, {'market_ids': id_data.market_ids, 'firm_ids': id_data.firm_ids}, beta=[1, -0.4, 1],
        sigma=np.diag([0.6, 0.8]), gamma=list(gamma), integration=pyblp.Integration('monte_carlo', 9, {'seed': 2}),
        xi_variance=0.3, omega_variance=0.1, seed=seed, rc_types=['log', 'linear'], costs_type=costs_type
    )
    results = simulation.replace_endogenous()
    data = {k: np.array(results.product_data[k]) for k in results.product_data.dtype.names}
    agents = {k: simulation.agent_data[k] for k in simulation.agent_data.dtype.names}
    return simulation, data, agents


def market_at_truth(simulation, data, agents, t=0, shares=None, prices=None):
    data = dict(data)
    if shares is not None:
        data['shares'] = np.c_[shares]
    if prices is not None:
        data['prices'] = np.c_[prices]
    problem = pyblp.Problem(
        simulation.product_formulations, data, agent_data=agents, rc_types=['log', 'linear'],
        costs_type=simulation.costs_type
    )
    parameters = Parameters(
        problem, simulation.sigma, None, None, None, simulation.beta, simulation.gamma
    )
    sigma, pi, rho, _, beta, _ = parameters.expand(parameters.compress())
    market = ProblemMarket(problem, t, parameters, sigma, pi, rho, beta)
    delta, _, stats, errors = market.safely_compute_delta(
        np.zeros((market.J, 1)), ITERATION, 'safe_linear', (1e-300, np.inf)
    )
    assert stats.converged and not errors
    return problem, market, delta


def test_supply_jacobian_matches_share_hessian():
    simulation, data, agents = log_price_simulation()
    for t in range(2):
        _, market, delta = market_at_truth(simulation, data, agents, t)
        probabilities, conditionals = market.compute_probabilities(delta)
        eta, log_jacobian = _markups_and_log_jacobian(market, probabilities, conditionals)

        # pyBLP's passthrough construction: I - d eta / d p from the J x J x J share Hessian
        a = market.compute_utility_derivatives('prices')
        b = market.compute_utility_derivatives('prices', order=2)
        jacobian = market.compute_shares_by_variable_jacobian(a, probabilities, conditionals)
        hessian = market.compute_shares_by_variable_hessian(a, b, probabilities, conditionals)
        ownership = market.get_ownership_matrix()
        capital_delta = -ownership * jacobian.T
        derivatives = -ownership[..., None] * hessian.swapaxes(0, 1)
        inverse = np.linalg.inv(capital_delta)
        matrix = np.eye(market.J) - inverse @ jacobian
        for j in range(market.J):
            matrix[:, [j]] += inverse @ derivatives[..., j] @ inverse @ market.products.shares
        assert np.isclose(log_jacobian, np.linalg.slogdet(matrix)[1], rtol=0, atol=1e-10)
        assert np.allclose(eta, market.compute_eta(probabilities=probabilities, conditionals=conditionals)[0])


# 2. change of variables -----------------------------------------------------------------------------------------------

def test_change_of_variables():
    for costs_type, gamma in [('log', (0.2, 0.3, 0.3)), ('linear', (2.0, 0.3, 0.3))]:
        check_change_of_variables(costs_type, gamma)


def check_change_of_variables(costs_type, gamma):
    simulation, data, agents = log_price_simulation(T=1, J=5, F=2, costs_type=costs_type, gamma=gamma)
    J = data['shares'].size

    def mapping(shares, prices):
        problem, market, delta = market_at_truth(simulation, data, agents, 0, shares, prices)
        probabilities, conditionals = market.compute_probabilities(delta)
        eta, supply_log_jacobian = _markups_and_log_jacobian(market, probabilities, conditionals)
        costs = market.products.prices - eta
        xi = delta - problem.products.X1 @ simulation.beta
        omega = (np.log(costs) if costs_type == 'log' else costs) - problem.products.X3 @ simulation.gamma
        demand_log_jacobian = np.linalg.slogdet(market.compute_shares_by_xi_jacobian(probabilities, conditionals))[1]
        formula = -demand_log_jacobian + supply_log_jacobian - (np.log(costs).sum() if costs_type == 'log' else 0)
        return np.r_[xi.ravel(), omega.ravel()], formula

    x0 = np.r_[data['shares'].ravel(), data['prices'].ravel()]
    _, formula = mapping(x0[:J], x0[J:])
    jacobian = np.zeros((2 * J, 2 * J))
    for k in range(2 * J):
        h = 1e-6 * abs(x0[k])
        up, down = x0.copy(), x0.copy()
        up[k] += h
        down[k] -= h
        jacobian[:, k] = (mapping(up[:J], up[J:])[0] - mapping(down[:J], down[J:])[0]) / (2 * h)
    assert np.isclose(formula, np.linalg.slogdet(jacobian)[1], rtol=0, atol=1e-6)


# 3. fixed effects -----------------------------------------------------------------------------------------------------

def test_fixed_effects_integrated_out():
    """With flat priors, integrating out absorbed product FE (n = N - rank) gives the same theta target as explicit
    product dummies in both equations, up to a constant."""
    with quiet_collinearity():
        check_fixed_effects_integrated_out()


def check_fixed_effects_integrated_out():
    simulation, data = simulate(T=12, J=10, seed=2)
    data['product_ids'] = np.tile(np.arange(10), 12)
    absorbed = pyblp.Problem((
        pyblp.Formulation('0 + prices + x', absorb='C(product_ids)'), pyblp.Formulation('0 + x'),
        pyblp.Formulation('0 + x + z', absorb='C(product_ids)')
    ), data, integration=simulation.integration)
    dummies = pyblp.Problem((
        pyblp.Formulation('0 + prices + x + C(product_ids)'), pyblp.Formulation('0 + x'),
        pyblp.Formulation('0 + x + z + C(product_ids)')
    ), data, integration=simulation.integration)
    values = []
    for problem in [absorbed, dummies]:
        sampler = pyblp.BayesianBLP(
            problem, sigma=1.0, beta=[-2] + [None] * (problem.K1 - 1), rescale_covariance=False,
            covariance_prior=(4, 0.1 * np.eye(2))
        )
        state = type('State', (), {'covariance': np.array([[0.2, 0.1], [0.1, 0.25]]), 'psi': None})()
        targets = []
        for theta in [[1.0, -2.0], [0.7, -1.8], [1.3, -2.2]]:
            evaluation = sampler._evaluate_theta(np.array(theta), sampler.delta)
            targets.append(sampler._theta_log_target(0.0, evaluation, state)[0])
        values.append(np.array(targets))
    assert absorbed.ED == 1 and dummies.ED == 0
    assert np.allclose(np.diff(values[0]), np.diff(values[1]), rtol=1e-8, atol=1e-6), values


# 4. pricing groups and validation -------------------------------------------------------------------------------------

def test_pricing_groups_and_validation():
    with quiet_collinearity():
        check_pricing_groups_and_validation()


def check_pricing_groups_and_validation():
    simulation, data = simulate(T=10, J=10, seed=3)
    problem = pyblp.Problem(simulation.product_formulations, data, integration=simulation.integration)
    grouped_data = dict(data, pricing_ids=data['market_ids'], product_ids=np.tile(np.arange(10), 10))
    grouped = pyblp.Problem(simulation.product_formulations, grouped_data, integration=simulation.integration)
    assert grouped.G == 10
    thetas = np.array([[1.0, -2.0], [0.8, -1.9]])
    likelihoods = [
        pyblp.BayesianBLP(p, sigma=1.0, beta=[None, -2, None]).evaluate(thetas)['log_likelihood']
        for p in [problem, grouped]
    ]
    assert np.allclose(likelihoods[0], likelihoods[1], rtol=1e-10)

    # pricing groups with several markets
    from national_pricing_dgp import AGENT_FORMULATION, PRODUCT_FORMULATIONS, simulate as national
    _, national_results, _, agent_data = national(seed=0, Y=3, M=4)
    national_data = {k: national_results.product_data[k] for k in national_results.product_data.dtype.names}
    national_problem = pyblp.Problem(PRODUCT_FORMULATIONS, national_data, AGENT_FORMULATION, agent_data)
    with raises(NotImplementedError):
        pyblp.BayesianBLP(national_problem, sigma=[[1, 0], [0, 0]], pi=[[0], [-2]], beta=[None, None, -1])

    # different fixed effects in demand and supply
    data['product_ids'] = np.tile(np.arange(10), 10)
    different = pyblp.Problem((
        pyblp.Formulation('0 + prices + x', absorb='C(product_ids)'), pyblp.Formulation('0 + x'),
        pyblp.Formulation('1 + x + z')
    ), data, integration=simulation.integration)
    with raises(ValueError, match='same fixed effects'):
        pyblp.BayesianBLP(different, sigma=1.0, beta=[-2, None])


# 5. posterior on simulated data ---------------------------------------------------------------------------------------

def check_covers(posterior, truth, level=0.99):
    s = posterior.summary(level)
    names = list(s['names'])
    for name, value in truth.items():
        k = names.index(name)
        assert s['lower'][k] <= value <= s['upper'][k], (name, value, s['lower'][k], s['upper'][k])
    assert np.nanmax(s['rhat']) < 1.1, dict(zip(names, s['rhat'].round(3)))
    return s


def test_supply_posterior():
    simulation, data = simulate(seed=1)
    problem = pyblp.Problem(simulation.product_formulations, data, integration=simulation.integration)
    results = problem.solve(
        sigma=0.5, beta=[None, -1.5, None], optimization=pyblp.Optimization('l-bfgs-b', {'gtol': 1e-10})
    )
    sampler = pyblp.BayesianBLP(results)
    assert sampler.names == ['sigma[x, x]', 'beta[prices]']
    assert sampler.linear_names == ['beta[1]', 'beta[x]', 'gamma[x]', 'gamma[z]']
    print(sampler)
    start = time.time()
    posterior = sampler.sample(draws=600, warmup=400, chains=2, seed=0, processes=2, progress=False)
    elapsed = time.time() - start
    print(posterior)
    truth = {
        'sigma[x, x]': 1.0, 'beta[prices]': -2.0, 'beta[1]': 1.0, 'beta[x]': 1.0, 'gamma[x]': 1.0, 'gamma[z]': 4.0,
        'sd(xi)': np.sqrt(0.2), 'sd(omega)': np.sqrt(0.2), 'corr(xi, omega)': 0.7,
    }
    s = check_covers(posterior, truth)
    print(f"supply side, 2 processes: {elapsed:.1f} s; posterior sd / GMM SE of sigma "
          f"{s['sd'][0] / s['gmm_se'][0]:.2f}")

    # draws are consistent with theta, and post-estimation at draws works
    assert np.allclose(posterior.beta[..., 1], posterior.theta[..., 1])
    at_draw = posterior.results_at(0, 5)
    assert np.isclose(at_draw.sigma[0, 0], posterior.theta[0, 5, 0])
    markups = posterior.compute(lambda r: r.compute_markups().mean(), draws=5)
    assert markups.shape == (5,) and np.all(markups > 0)


def test_demand_only_posterior():
    """Jiang et al.: demand with the reduced-form price equation on ZD. Costs in this design are linear in x and z,
    so the price equation is in levels (price_equation='linear'). The functional form matters: with
    price_equation='log' here, the price coefficient is biased toward zero (-1.94 and -1.95 against the true -2 in
    seeds 4 and 5, against -1.98 and -2.01 in levels)."""
    simulation, data = simulate(seed=4)
    problem = pyblp.Problem(simulation.product_formulations[:2], data, integration=simulation.integration)
    results = problem.solve(sigma=0.5, optimization=pyblp.Optimization('l-bfgs-b', {'gtol': 1e-10}))
    sampler = pyblp.BayesianBLP(results, price_equation='linear')
    assert sampler.linear_names == ['beta[1]', 'beta[prices]', 'beta[x]']
    assert sampler._X_second.shape[1] == problem.MD
    start = time.time()
    posterior = sampler.sample(draws=500, warmup=400, chains=2, seed=1, progress=False)
    elapsed = time.time() - start
    print(posterior)
    check_covers(posterior, {'sigma[x, x]': 1.0, 'beta[prices]': -2.0, 'beta[x]': 1.0})
    assert posterior.price_equation.shape == (2, 500, problem.MD)
    print(f"demand only: {elapsed:.1f} s")


# 6. speed-ups: Sylvester log determinant, batched contraction, market templates ---------------------------------------

def unequal_markets(seed=5):
    """simulate() data with different numbers of products (12-20) and agents (5-14) across markets, so that the batched
    solver pads, and one market has more agents than products (no Sylvester shortcut there)."""
    T, J = 8, 20
    simulation, data = simulate(T=T, J=J, seed=seed)
    keep = np.tile(np.arange(J), T) < np.repeat(12 + 2 * (np.arange(T) % 5), J)
    data = {k: np.asarray(v)[keep] for k, v in data.items()}
    sizes = [5, 6, 7, 8, 5, 14, 7, 8]
    rng = np.random.default_rng(seed)
    agents = {
        'market_ids': np.repeat(np.arange(T), sizes), 'weights': np.concatenate([np.full(I, 1 / I) for I in sizes]),
        'nodes': rng.standard_normal((sum(sizes), 1)),
    }
    return simulation, pyblp.Problem(simulation.product_formulations, data, agent_data=agents)


def test_sylvester_log_det():
    from pyblp.bayes_blp import _log_det_shares_by_delta
    simulation, problem = unequal_markets()
    parameters = Parameters(problem, simulation.sigma, None, None, None, simulation.beta, simulation.gamma)
    sigma, pi, rho, _, beta, _ = parameters.expand(parameters.compress())
    for t in problem.unique_market_ids:
        market = ProblemMarket(problem, t, parameters, sigma, pi, rho, beta)
        delta, *_ = market.safely_compute_delta(np.zeros((market.J, 1)), ITERATION, 'safe_linear', (1e-300, np.inf))
        probabilities, conditionals = market.compute_probabilities(delta)
        direct = np.linalg.slogdet(market.compute_shares_by_xi_jacobian(probabilities, conditionals))
        fast = _log_det_shares_by_delta(market, probabilities, conditionals)
        assert np.isclose(fast[0], direct[0]) and np.isclose(fast[1], direct[1], rtol=0, atol=1e-10), (t, fast, direct)


def test_batched_contraction():
    """All markets at once (padded) = pyBLP market by market: delta, convergence, log det(ds/d delta). At the samplers'
    default tolerance (atol 1e-14, near the rounding floor of delta), the two can stop one iteration apart because they
    sum shares in a different order; at atol 1e-15, below that floor, pyBLP stalls in some of these markets."""
    from pyblp.bayes_batched import BatchedContraction
    iteration = pyblp.Iteration('squarem', {'atol': 1e-14})
    simulation, problem = unequal_markets()
    parameters = Parameters(problem, simulation.sigma, None, None, None, simulation.beta, simulation.gamma)
    rng = np.random.default_rng(0)
    for scale in [1.0, 0.3, 2.5]:
        sigma, pi, rho, _, beta, _ = parameters.expand(parameters.compress() * scale)
        batched = BatchedContraction.create(problem, parameters, iteration, 'safe_linear', (1e-300, np.inf), sigma,
                                            pi, rho)
        assert batched is not None and batched.J.tolist() == [12, 14, 16, 18, 20, 12, 14, 16]
        prepared = batched.prepare(batched.compute_mu(sigma, pi))
        start = rng.normal(size=(problem.N, 1))
        solution = batched.solve(batched.stack(start), prepared)
        precomputed = batched.precomputed(solution)
        log_dets = batched.log_det_shares_by_delta(batched.compute_probabilities(prepared, solution['delta']))
        for k, t in enumerate(problem.unique_market_ids):
            market = ProblemMarket(problem, t, parameters, sigma, pi, rho, beta)
            indices = problem._product_market_indices[t]
            delta, clipped, stats, errors = market.safely_compute_delta(
                start[indices], iteration, 'safe_linear', (1e-300, np.inf)
            )
            delta_b, clipped_b, stats_b = precomputed[t]
            assert np.allclose(delta_b, delta, rtol=0, atol=1e-12)
            assert stats.converged and stats_b.converged and abs(stats_b.iterations - stats.iterations) <= 1
            assert (clipped_b == clipped).all()
            probabilities, conditionals = market.compute_probabilities(delta)
            log_det = np.linalg.slogdet(market.compute_shares_by_xi_jacobian(probabilities, conditionals))[1]
            assert np.isclose(log_dets[k], log_det, rtol=0, atol=1e-9)


def test_batched_matches_market_by_market():
    """Both samplers give the same targets with and without the batched contraction (and templates)."""
    simulation, problem = unequal_markets()
    thetas = np.array([[1.0, -2.0], [0.6, -1.7], [1.6, -2.3]])
    likelihoods = [
        pyblp.BayesianBLP(problem, sigma=1.0, beta=[None, -2, None], batched=b).evaluate(thetas)['log_likelihood']
        for b in [False, True]
    ]
    assert np.isfinite(likelihoods[0]).all()
    assert np.allclose(likelihoods[0], likelihoods[1], rtol=0, atol=1e-8), likelihoods
    with quiet_collinearity():
        results = problem.solve(sigma=1.0, beta=[None, -2, None], optimization=pyblp.Optimization('return'))
    objectives = [pyblp.QuasiBayes(results, batched=b).evaluate(thetas)['objective'] for b in [False, True]]
    assert np.isfinite(objectives[0]).all()
    assert np.allclose(objectives[0], objectives[1], rtol=1e-10, atol=0), objectives


if __name__ == '__main__':
    print(pyblp.__file__, pyblp.__version__)
    for name, test in list(globals().items()):
        if name.startswith('test_') and callable(test):
            start = time.time()
            test()
            print(f"{name}: passed ({time.time() - start:.1f} s)")
