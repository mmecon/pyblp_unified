"""Tests for Bernstein and Chebyshev utility, price instruments, and counterfactual derivatives."""

import numpy as np
import pytest
from scipy.special import softmax

import pyblp
from pyblp.configurations.bernstein import BernsteinIncome
from pyblp.configurations.chebyshev import ChebyshevIncome, chebyshev_slope_constraints


def market_data():
    random = np.random.default_rng(403)
    markets, products, agents = 20, 5, 7
    n = markets * products
    x, z = random.uniform(-1, 1, (2, n))
    projection = np.column_stack([np.ones(n), x, z, z**2])
    xi = random.normal(scale=0.2, size=n)
    xi -= projection @ np.linalg.lstsq(projection, xi, rcond=None)[0]
    prices = 8 + 1.7 * z + 0.8 * z**2 + 0.1 * x + 2.5 * xi
    incomes = random.uniform(14, 28, (markets, agents))
    disposable = incomes[:, :, None] - prices.reshape(markets, 1, products)

    def income_effect(y):
        return 0.65 * y - 0.006 * y**2

    delta = (-1.1 + 0.7 * x + xi).reshape(markets, 1, products)
    utility = delta + income_effect(disposable) - income_effect(incomes[..., None])
    probabilities = softmax(np.concatenate([np.zeros((*utility.shape[:2], 1)), utility], axis=-1), axis=-1)
    product_data = {
        'market_ids': np.repeat(np.arange(markets), products),
        'firm_ids': np.tile([0, 0, 1, 2, 3], markets),
        'shares': probabilities[:, :, 1:].mean(axis=1).ravel(),
        'prices': prices,
        'x': x,
        'demand_instruments': projection[:, 2:],
        'supply_instruments': z[:, None],
    }
    agent_data = {
        'market_ids': np.repeat(np.arange(markets), agents),
        'weights': np.full(incomes.size, 1 / agents),
        'income': incomes.ravel(),
        'nodes': np.zeros((incomes.size, 1)),
    }
    return product_data, agent_data, xi


def test_income_sieve_public_api_and_serialization(tmp_path):
    products, agents, _ = market_data()
    problem = pyblp.IncomeSieveProblem(pyblp.Formulation('1 + x'), products, agents, degree=2)
    assert 'IncomeSieveProblem' in pyblp.__all__
    path = tmp_path / 'sieve.pkl'
    pyblp.save_pickle(problem, path)
    restored = pyblp.read_pickle(path)
    assert type(restored) is pyblp.IncomeSieveProblem
    assert restored.degree == problem.degree
    np.testing.assert_array_equal(restored.products.ZD, problem.products.ZD)


def test_income_sieve_recovers_quadratic_with_endogenous_prices():
    products, agents, xi = market_data()
    problem = pyblp.IncomeSieveProblem(pyblp.Formulation('1 + x'), products, agents, degree=2)
    assert np.corrcoef(products['prices'], xi)[0, 1] > 0.3
    assert problem.excluded_instrument_rank == 2
    np.testing.assert_allclose(problem.products.ZD[:, :2], products['demand_instruments'])
    results = problem.solve(
        increments=[3, 3], method='1s', check_optimality='gradient',
        optimization=pyblp.Optimization('l-bfgs-b', {'gtol': 1e-10, 'ftol': 1e-15}),
    )
    assert results.converged and results.fp_converged.all()
    np.testing.assert_allclose(results.beta.ravel(), [-1.1, 0.7], atol=1e-6)
    np.testing.assert_allclose(results.xi.ravel(), xi, atol=1e-6)
    incomes = np.array([7, 15, 21])
    np.testing.assert_allclose(problem.compute_income_effect(results, incomes, order=1), 0.65 - 0.012 * incomes,
                               atol=1e-6)


def test_income_sieve_checks_excluded_instruments():
    products, agents, _ = market_data()
    x1 = pyblp.Formulation('1 + x')
    with pytest.raises(ValueError, match="Supply finite excluded"):
        pyblp.IncomeSieveProblem(x1, {**products, 'demand_instruments': None}, agents)
    with pytest.raises(ValueError, match="Observed prices"):
        pyblp.IncomeSieveProblem(x1, {**products, 'demand_instruments': products['prices']}, agents)
    with pytest.warns(UserWarning, match="collinearity"), pytest.raises(ValueError, match="found 1"):
        duplicate = np.column_stack([products['x'], products['demand_instruments'][:, 0]])
        pyblp.IncomeSieveProblem(x1, {**products, 'demand_instruments': duplicate}, agents, degree=2)


def test_income_sieve_joint_gmm_gradient_and_price_counterfactual():
    products, agents, _ = market_data()
    formulations = pyblp.Formulation('1 + x'), None, pyblp.Formulation('1 + x')
    problem = pyblp.IncomeSieveProblem(formulations, products, agents, degree=2, income_scale=8)

    def evaluate(increments):
        return problem.solve(
            increments=increments, method='1s', check_optimality='gradient', error_behavior='raise',
            optimization=pyblp.Optimization('return'),
        )

    increments = np.array([8., 5.])
    results = evaluate(increments)
    step = 1e-4
    gmm_derivative = [
        (evaluate(increments + direction).objective.item() - evaluate(increments - direction).objective.item())
        / (2 * step) for direction in step * np.eye(2)
    ]
    np.testing.assert_allclose(results.gradient.ravel(), gmm_derivative, rtol=2e-5, atol=1e-8)

    prices = products['prices'][:5] * 1.03
    estimated_jacobian = results.compute_demand_jacobians(market_id=0)
    price_derivative = np.column_stack([
        (results.compute_shares(prices=products['prices'][:5] + direction, market_id=0)
         - results.compute_shares(prices=products['prices'][:5] - direction, market_id=0)).ravel() / (2 * step)
        for direction in step * np.eye(5)
    ])
    np.testing.assert_allclose(estimated_jacobian, price_derivative, rtol=1e-6, atol=1e-10)
    counterfactual_shares = results.compute_shares(prices=prices, market_id=0)
    assert np.all(counterfactual_shares < products['shares'][:5, None])
    counterfactual_derivative = np.column_stack([
        (results.compute_shares(prices=prices + direction, market_id=0)
         - results.compute_shares(prices=prices - direction, market_id=0)).ravel() / (2 * step)
        for direction in step * np.eye(5)
    ])
    elasticities = results.compute_elasticities(prices=prices, market_id=0)
    np.testing.assert_allclose(elasticities, counterfactual_derivative * prices / counterfactual_shares, rtol=1e-6)
    with pytest.raises(ValueError, match="only be specified for price elasticities"):
        results.compute_elasticities('x', prices=prices, market_id=0)
    equilibrium = results.compute_prices(market_id=0, prices=prices)
    np.testing.assert_allclose(equilibrium.ravel(), products['prices'][:5], atol=1e-7)

    y = np.array([9., 19., 29.])
    second_derivative = (
        problem.compute_income_effect(results, y + step, order=1)
        - problem.compute_income_effect(results, y - step, order=1)
    ) / (2 * step)
    np.testing.assert_allclose(problem.compute_income_effect(results, y, order=2), second_derivative, atol=1e-9)


def test_cubic_bases_match_when_the_coefficients_describe_the_same_curve():
    bernstein = BernsteinIncome(3, -1.5, 5, 20)
    chebyshev = ChebyshevIncome(3, -1.5, 5, 20)
    increments = np.array([1.5, 4, .25])
    coefficients = np.array([[15, 18, 15], [-6, 0, 6], [1, -2, 1]]) @ increments / 32
    disposable_income = np.linspace(-200, 200, 101)
    for order in range(3):
        np.testing.assert_allclose(
            bernstein.basis(disposable_income, order) @ increments,
            chebyshev.basis(disposable_income, order) @ coefficients,
            atol=1e-15,
        )


def test_chebyshev_recovers_a_monotone_cubic_with_an_interior_slope_minimum():
    products, agents, xi = market_data()
    z = products['demand_instruments'][:, 0]
    instruments = np.column_stack([products['demand_instruments'], z**3])
    controls = np.column_stack([np.ones(z.size), products['x'], instruments])
    xi -= controls @ np.linalg.lstsq(controls, xi, rcond=None)[0]
    products['demand_instruments'] = instruments

    # This positive quadratic slope has a negative middle Bernstein coefficient.
    def income_effect(y):
        return 0.15 * y + 0.002 / 3 * (y - 16)**3

    income = agents['income'].reshape(20, 7, 1)
    prices = products['prices'].reshape(20, 1, 5)
    delta = (-1.1 + 0.7 * products['x'] + xi).reshape(20, 1, 5)
    utilities = delta + income_effect(income - prices) - income_effect(income)
    probabilities = softmax(np.concatenate([np.zeros((20, 7, 1)), utilities], axis=2), axis=2)
    products['shares'] = probabilities[:, :, 1:].mean(axis=1).ravel()

    problem = pyblp.IncomeSieveProblem(pyblp.Formulation('1 + x'), products, agents, degree=3, basis='chebyshev')
    lower, upper = problem.agent_formulation.lower, problem.agent_formulation.upper
    assert 0.15 + 0.002 * (lower - 16) * (upper - 16) < 0
    result = problem.solve(coefficients=[3, .2, .4], method='1s')
    assert result.converged and result.fp_converged.all()
    np.testing.assert_allclose(result.beta.ravel(), [-1.1, 0.7], atol=2e-4)
    coefficients = result.pi[0, 1:]
    assert (chebyshev_slope_constraints(coefficients) @ coefficients).min() > 0
    y = np.array([lower, 16, upper])
    np.testing.assert_allclose(problem.compute_income_effect(result, y, order=1), 0.15 + 0.002 * (y - 16)**2,
                               atol=2e-4)


def test_inverse_bernstein_joint_gradient_and_moving_budget_cutoff():
    products, agents, _ = market_data()
    z = products['demand_instruments'][:, 0]
    products['demand_instruments'] = np.column_stack([products['demand_instruments'], z**3, z**4])
    # Include household–car pairs on both sides of the budget at the observed prices.
    agents['income'][0] = 9.
    x = pyblp.Formulation('1 + x')
    problem = pyblp.IncomeSieveProblem((x, None, x), products, agents, basis='inverse_bernstein')
    assert problem.degree == 4

    def evaluate(increments):
        return problem.solve(
            increments=increments, method='1s', check_optimality='gradient', error_behavior='raise',
            optimization=pyblp.Optimization('return'),
        )

    increments = np.array([0.10, 0.19, 0.12, 0.06])
    results = evaluate(increments)
    step = 1e-6
    gmm_derivative = [
        (evaluate(increments + direction).objective.item() - evaluate(increments - direction).objective.item())
        / (2 * step) for direction in step * np.eye(4)
    ]
    np.testing.assert_allclose(results.gradient.ravel(), gmm_derivative, rtol=2e-5, atol=1e-8)

    prices = products['prices'][:5].copy()
    prices[0] = 9.
    shares = results.compute_shares(prices=prices, market_id=0)
    demand_derivative = np.column_stack([
        (results.compute_shares(prices=prices + direction, market_id=0)
         - results.compute_shares(prices=prices - direction, market_id=0)).ravel() / (2 * step)
        for direction in step * np.eye(5)
    ])
    elasticities = results.compute_elasticities(prices=prices, market_id=0)
    np.testing.assert_allclose(elasticities, demand_derivative * prices / shares, rtol=1e-6)

    cutoff_probabilities = []
    for price in [4., 8.9, 9., 9.1, 4.]:
        prices[0] = price
        cutoff_probabilities.append(results.compute_probabilities(prices=prices, market_id=0)[0, 0])
    assert cutoff_probabilities[0] > cutoff_probabilities[1] > 0
    assert cutoff_probabilities[1] < 1e-9
    assert cutoff_probabilities[2] == cutoff_probabilities[3] == 0
    assert cutoff_probabilities[-1] == cutoff_probabilities[0]

    y = np.array([2., 12., 25.])
    effect = problem.compute_income_effect
    first = (effect(results, y + step) - effect(results, y - step)) / (2 * step)
    second = (effect(results, y + step, 1) - effect(results, y - step, 1)) / (2 * step)
    np.testing.assert_allclose(effect(results, y, 1), first, rtol=1e-7)
    np.testing.assert_allclose(effect(results, y, 2), second, rtol=1e-7)
    assert np.isneginf(effect(results, 0.))

    equilibrium = results.compute_prices(market_id=0, prices=products['prices'][:5] * 1.01)
    np.testing.assert_allclose(equilibrium.ravel(), products['prices'][:5], atol=1e-7)


@pytest.mark.parametrize("basis", ["bernstein", "inverse_bernstein", "chebyshev"])
def test_rebuilding_an_income_sieve_problem_preserves_the_income_restrictions(basis):
    products, agents, _ = market_data()
    z = products['demand_instruments'][:, 0]
    if basis == 'chebyshev':
        products['demand_instruments'] = np.c_[products['demand_instruments'], z**3]
    degree = 3 if basis == 'chebyshev' else 2
    problem = pyblp.IncomeSieveProblem(
        pyblp.Formulation('1 + x'), products, agents, basis=basis, degree=degree, affordability=True,
    )
    if basis == 'chebyshev':
        start = dict(coefficients=[5., .1, .1])
    else:
        start = dict(increments=[.1, .2] if basis == 'inverse_bernstein' else [5., 5.])
    fit = problem.solve(method='1s', **start)
    optimal = fit.compute_optimal_instruments().to_problem()
    candidates = {field: np.repeat(values, 100, axis=0) for field, values in agents.items()}
    candidates['weights'] /= 100
    sampled = fit.importance_sampling(draws=7, seed=0, agent_data=candidates).to_problem()
    for rebuilt in (optimal, sampled):
        assert isinstance(rebuilt, pyblp.IncomeSieveProblem)
        assert rebuilt.agent_formulation is problem.agent_formulation
        assert rebuilt.degree == degree
        assert rebuilt._income_affordability
        fitted = rebuilt.solve(method='1s', **start)
        assert fitted.fp_converged.all()
        slope = rebuilt.compute_income_effect(fitted, np.linspace(1, 26, 21), order=1)
        assert slope.min() >= -1e-10
        if basis != 'chebyshev':
            assert (fitted.pi_bounds[0][0, 1:] >= 0).all()
        else:
            assert (chebyshev_slope_constraints(fitted.pi[0, 1:]) @ fitted.pi[0, 1:]).min() >= -1e-10


@pytest.mark.parametrize("basis, affordability", [("bernstein", True), ("inverse_bernstein", False)])
def test_income_sieve_refuses_positive_shares_without_affordable_agents(basis, affordability):
    products, agents, _ = market_data()
    products['prices'][0] = 29.
    # A draw with zero weight cannot give a product a positive market share.
    agents['income'][0] = 30.
    agents['weights'][0] = 0.
    agents['weights'][1:7] = 1 / 6
    with pytest.raises(ValueError, match=r"Market 0 .*positive observed shares.*product rows \[0\]"):
        pyblp.IncomeSieveProblem(
            pyblp.Formulation('1 + x'), products, agents, basis=basis, degree=2, affordability=affordability,
        )


def test_income_sieve_hard_budget_matches_static_mask_at_estimation_and_updates_at_new_prices():
    products, agents, _ = market_data()
    agents['income'][0] = 8.
    availability = agents['income'].reshape(20, 7, 1) >= products['prices'].reshape(20, 1, 5)
    agent_mask = {**agents, 'availability': availability.reshape(-1, 5)}
    x = pyblp.Formulation('1 + x')
    dynamic = pyblp.IncomeSieveProblem(x, products, agents, degree=2, affordability=True)
    static = pyblp.IncomeSieveProblem(x, products, agent_mask, degree=2, affordability=True)
    solver_options = dict(increments=[8., 5.], method='1s', check_optimality='gradient',
                          optimization=pyblp.Optimization('return'))
    fit = dynamic.solve(**solver_options)
    static_fit = static.solve(**solver_options)
    np.testing.assert_allclose(fit.delta, static_fit.delta, atol=1e-11)
    np.testing.assert_allclose(fit.gradient, static_fit.gradient, atol=1e-11)

    j = np.flatnonzero(~availability[0, 0])[0]
    prices = products['prices'][:5].copy()
    assert fit.compute_probabilities(market_id=0)[j, 0] == 0
    prices[j] = 8.
    assert fit.compute_probabilities(prices=prices, market_id=0)[j, 0] > 0
    assert static_fit.compute_probabilities(prices=prices, market_id=0)[j, 0] == 0
    prices[j] = 8.01
    assert fit.compute_probabilities(prices=prices, market_id=0)[j, 0] == 0
    prices[j] = 30.
    assert fit.compute_shares(prices=prices, market_id=0)[j, 0] == 0

    for method in (fit.compute_costs, fit.compute_prices, fit.compute_approximate_prices, fit.compute_passthrough):
        with pytest.warns(UserWarning, match="derivatives that omit jumps"):
            values = method(market_id=0)
        assert np.isfinite(values).all()


def test_income_sieve_detects_too_few_moments_for_nonprice_random_coefficients():
    products, agents, _ = market_data()
    agents['nodes'] = np.ones((agents['income'].size, 2))
    x = pyblp.Formulation('1 + x')
    problem = pyblp.IncomeSieveProblem((x, x), products, agents, degree=2)
    with pytest.raises(ValueError, match='unfixed parameters is 6.*total number of moments, 4'):
        problem.solve(np.eye(2), increments=[5., 5.], method='1s')



@pytest.mark.parametrize("basis, scale", [("bernstein", None), ("bernstein", 8.), ("chebyshev", 8.)])
def test_affordability_anchors_ordinary_sieves_at_smallest_positive_disposable_income(basis, scale):
    products, agents, _ = market_data()
    z = products['demand_instruments'][:, 0]
    products['demand_instruments'] = np.column_stack([products['demand_instruments'], z**3])
    agents['income'][0] = products['prices'][:5].max()
    agents['income'][1] = 5.
    disposable = agents['income'].reshape(20, 7, 1) - products['prices'].reshape(20, 1, 5)
    assert (disposable == 0).any() and (disposable < 0).any()
    eligible = disposable[disposable > 0]
    lower, upper = eligible.min(), agents['income'].max()
    x = pyblp.Formulation('1 + x')
    problem = pyblp.IncomeSieveProblem(x, products, agents, basis=basis, income_scale=scale, affordability=True)
    sieve = problem.agent_formulation
    expected = [lower, upper] if scale is None else np.arcsinh(np.array([lower, upper]) / scale)
    np.testing.assert_allclose([sieve.lower, sieve.upper], expected)
    unrestricted = pyblp.IncomeSieveProblem(x, products, agents, basis=basis, income_scale=scale)
    expected_lower = disposable.min() if scale is None else np.arcsinh(disposable.min() / scale)
    np.testing.assert_allclose(unrestricted.agent_formulation.lower, expected_lower)


@pytest.mark.parametrize("free_car", [False, True])
def test_affordability_uses_zero_when_positive_disposable_income_has_no_range(free_car):
    products, agents, _ = market_data()
    products['prices'].fill(10.)
    if free_car:
        products['prices'][::5] = 0.
    agents['income'].fill(10.)
    x = pyblp.Formulation('1 + x')
    problem = pyblp.IncomeSieveProblem(x, products, agents, degree=2, affordability=True)
    assert problem.agent_formulation.lower == 0.
