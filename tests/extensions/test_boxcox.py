"""Regression checks for Box–Cox estimation and quantity-based derivatives."""

import numpy as np
import pytest

import pyblp


def _make_data(power, sigma=0, fixed_effects=False):
    rng = np.random.default_rng(13)
    T, J = 60, 5
    market_ids = np.repeat(np.arange(T), J)
    prices = rng.uniform(0.7, 6, (T, J))
    x = rng.normal(size=(T, J))
    ids = np.tile(np.arange(J), T)
    budget = np.repeat(rng.uniform(1.8, 3.2, T), J)
    Z = np.c_[prices.ravel(), np.log(prices.ravel()), np.sqrt(prices.ravel()), prices.ravel() ** 2]
    exogenous = np.eye(J)[ids] if fixed_effects else np.ones((T * J, 1))
    span = np.c_[Z, exogenous, x.ravel()]
    xi = rng.normal(scale=0.015, size=T * J)
    xi -= span @ np.linalg.lstsq(span, xi, rcond=None)[0]
    nodes, weights = np.polynomial.hermite.hermgauss(12)
    nodes, weights = nodes * np.sqrt(2), weights / np.sqrt(np.pi)
    transformed = np.log(prices) if power == 0 else np.expm1(power * np.log(prices)) / power
    quality = np.linspace(-0.8, 0.3, J) if fixed_effects else -0.5
    delta = quality + 0.3 * x - 1.4 * transformed + xi.reshape(T, J)
    exp_utility = np.exp(delta[..., None] + sigma * transformed[..., None] * nodes)
    choice_shares = (exp_utility / (1 + exp_utility.sum(axis=1, keepdims=True))) @ weights
    quantity_shares = choice_shares.ravel() * (budget / prices.ravel()) ** (1 - power)
    products = {
        'market_ids': market_ids, 'prices': prices.ravel(), 'shares': quantity_shares,
        'firm_ids': np.tile([0, 0, 1, 2, 2], T), 'x': x.ravel(), 'product': ids,
        'clustering_ids': market_ids, 'demand_instruments': Z,
    }
    agents = {
        'market_ids': np.repeat(np.arange(T), nodes.size),
        'nodes': np.tile(nodes, T), 'weights': np.tile(weights, T),
    }
    return products, agents, budget, choice_shares.ravel()


@pytest.mark.parametrize('power', [0.0, 1.0])
def test_fixed_boxcox_limits(power):
    products, agents, budget, expected_choices = _make_data(power, sigma=0.45)
    results = pyblp.BoxCoxProblem(
        (pyblp.Formulation('1 + prices + x'), pyblp.Formulation('0 + prices')),
        products, budget, agent_data=agents,
    ).solve(lambda_=power, sigma=[[0.45]], sigma_bounds=([[0.45]], [[0.45]]), method='1s')
    native_column = 'log(prices)' if power == 0 else 'I(prices - 1)'
    native = pyblp.Problem(
        (pyblp.Formulation(f'1 + {native_column} + x'), pyblp.Formulation(f'0 + {native_column}')),
        {**products, 'shares': expected_choices}, agent_data=agents,
    ).solve(sigma=[[0.45]], sigma_bounds=([[0.45]], [[0.45]]), method='1s', check_optimality='gradient')

    np.testing.assert_allclose(results.beta, native.beta, atol=1e-10)
    np.testing.assert_allclose(results.compute_choice_shares().ravel(), expected_choices, atol=1e-12)
    np.testing.assert_allclose(results.compute_shares().ravel(), products['shares'], atol=1e-12)
    np.testing.assert_allclose(results.compute_probabilities(), native.compute_probabilities(), atol=1e-12)
    assert np.isnan(results.lambda_se)
    if power == 1:
        for name in ('compute_elasticities', 'compute_costs', 'compute_passthrough', 'compute_diversion_ratios'):
            np.testing.assert_allclose(
                getattr(results, name)(market_id=0), getattr(native, name)(market_id=0), atol=1e-11,
            )
    else:
        elasticities = native.compute_elasticities(market_id=0)
        diagonal = np.diag_indices_from(elasticities)
        elasticities[diagonal] -= 1
        np.testing.assert_allclose(results.compute_elasticities(market_id=0), elasticities, atol=1e-11)


def test_boxcox_joint_gmm_with_fixed_effects():
    true_power, true_sigma = 0.37, 0.42
    products, agents, budget, _ = _make_data(true_power, true_sigma, fixed_effects=True)
    problem = pyblp.BoxCoxProblem(
        (pyblp.Formulation('0 + prices + x', absorb='C(product)'), pyblp.Formulation('0 + prices')),
        products, budget, agent_data=agents,
    )
    results = problem.solve(
        lambda_bounds=(-0.3, 0.8), lambda_grid_size=5, lambda_tol=1e-8,
        sigma=[[0.4]], sigma_bounds=([[0.05]], [[0.8]]), W_type='clustered', se_type='clustered',
    )
    assert results.step == 2
    assert results.lambda_ == pytest.approx(true_power, abs=2e-6)
    assert results.sigma[0, 0] == pytest.approx(true_sigma, abs=2e-5)
    assert results.lambda_se > 0
    np.testing.assert_array_equal(results.W, results.first_step[1].updated_W)
    assert results.parameter_labels[-1] == 'lambda'

    h = 1e-5
    xi = []
    for change in (-h, h):
        fit = problem.solve(
            lambda_=results.lambda_ + change, sigma=results.sigma,
            sigma_bounds=(results.sigma, results.sigma), method='1s', W=results.W,
        )
        xi.append(fit.xi + fit.problem.products.X1 @ (fit.beta - results.beta))
    np.testing.assert_allclose(results.xi_by_lambda_jacobian, (xi[1] - xi[0]) / (2 * h), atol=1e-7)


def test_boxcox_quantity_derivatives_and_passthrough():
    products, _, budget, _ = _make_data(0.4)
    results = pyblp.BoxCoxProblem(pyblp.Formulation('1 + prices + x'), products, budget).solve(lambda_=0.4)
    prices = products['prices'][:5]
    costs = results.compute_costs(market_id=0).ravel()
    np.testing.assert_allclose(results.compute_prices(market_id=0).ravel(), prices, atol=1e-11)
    jacobian = results.compute_demand_jacobians(market_id=0)
    hessian = results.compute_demand_hessians(market_id=0)
    passthrough = results.compute_passthrough(market_id=0)
    h = 1e-5
    for k, change in enumerate(np.eye(prices.size) * h):
        higher, lower = prices + change, prices - change
        numerical_jacobian = (results.compute_shares(higher, 0) - results.compute_shares(lower, 0)) / (2 * h)
        numerical_hessian = (results.compute_demand_jacobians(0, prices=higher) -
                             results.compute_demand_jacobians(0, prices=lower)) / (2 * h)
        numerical_passthrough = (results.compute_prices(costs=costs + change, market_id=0) -
                                 results.compute_prices(costs=costs - change, market_id=0)) / (2 * h)
        np.testing.assert_allclose(jacobian[:, k], numerical_jacobian.ravel(), atol=1e-8)
        np.testing.assert_allclose(hessian[:, :, k], numerical_hessian, atol=1e-8)
        np.testing.assert_allclose(passthrough[:, k], numerical_passthrough.ravel(), atol=1e-8)


def test_boxcox_checks_quantity_share_feasibility():
    products, _, budget, _ = _make_data(0.4)
    products['shares'][0] = 1.2
    specification = pyblp.Formulation('1 + prices + x')
    problem = pyblp.BoxCoxProblem(specification, products, budget * 10)
    assert problem.solve(lambda_=0, method='1s').compute_shares()[0, 0] == pytest.approx(1.2)
    with pytest.raises(ValueError, match='choice shares'):
        problem.solve(lambda_=1, method='1s')
    invalid = budget.copy()
    invalid[0] *= 2
    with pytest.raises(ValueError, match='constant within each market'):
        pyblp.BoxCoxProblem(specification, products, invalid)
