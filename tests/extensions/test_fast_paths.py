"""Numerical parity of the unified speedups with the original market and panel solvers."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

import pyblp
from pyblp import bayes_batched, options
from pyblp.markets.bayesian_beliefs import BeliefGrid
from pyblp.markets.dynamic_likelihood import invert_panels
from pyblp.markets.market import _firm_markups
from test_combinations import BELIEFS, dynamic_data, make_sieve


@pytest.fixture(autouse=True)
def configure(monkeypatch):
    monkeypatch.setattr(options, 'verbose', False)
    monkeypatch.setattr(options, 'unified_fast_paths', True)


@pytest.mark.parametrize('prior', [0., .4, 1.])
def test_conditional_belief_operator(prior):
    grid = BeliefGrid(replace(BELIEFS, prior=prior), 10, 4., 5)
    rng = np.random.default_rng(16)
    path, moved = rng.normal(size=(2, 7, 4))
    posterior, rows, slopes = grid.observations(moved, True, history=path)
    for t in range(path.shape[0]):
        single = path.copy()
        single[t] = moved[t]
        post, row, slope = grid.observations(single, True)
        indices = slice(t*4, t*4 + 4)
        np.testing.assert_array_equal(posterior[t], post[t])
        np.testing.assert_array_equal(rows[indices].toarray(), row[indices].toarray())
        np.testing.assert_array_equal(slopes[indices].toarray(), slope[indices].toarray())


@pytest.mark.parametrize('discount', [0., .55])
def test_unbalanced_jacobians_with_nonlinear_prices(discount):
    """Cover both X1 and random X2 price movements, simultaneous firms, entry, and buyer masses."""
    rng = np.random.default_rng(935)
    sizes = [4, 1, 3, 5, 2]
    n = sum(sizes)
    periods = np.repeat(np.arange(len(sizes)), sizes)
    prices = rng.uniform(.7, 1.4, n)
    x = rng.normal(size=n)
    data = dict(market_ids=periods, periods=periods, panel_ids=np.zeros(n), entrants=np.ones(n),
                x=x, firm_ids=np.arange(n) % 2, prices=prices, shares=np.full(n, .02),
                demand_instruments=rng.normal(size=(n, 4)), supply_instruments=rng.normal(size=(n, 2)))
    agents = dict(market_ids=np.repeat(np.arange(len(sizes)), 3), nodes0=np.tile([-1., 0., 1.], len(sizes)),
                  weights=np.full(3*len(sizes), 1/3))
    forms = (pyblp.Formulation('1 + x + prices + I(prices**2)'), pyblp.Formulation('0 + prices'),
             pyblp.Formulation('1 + x'))
    kw = dict(agent_data=agents, model='one-time', discount_factor=discount, grid_points=10,
              quadrature_nodes=5, beliefs=BELIEFS, costs_type='linear', allow_linear_costs=True)
    truth = -1.4 + .25*x - 1.35*prices - .1*prices**2 + rng.normal(0., .1, n)
    beta = np.c_[[-1.4, .25, -1.35, -.1]]
    sigma = np.array([[.15]])
    generator = pyblp.DynamicProblem(forms, data, **kw)
    data['shares'] = generator.compute_shares(truth, sigma, beta=beta).ravel()
    p = pyblp.DynamicProblem(forms, data, **kw)
    p._initialize_price_derivatives()
    args = (p, sigma, np.empty((1, 0)), beta, truth[:, None], p._coerce_optional_delta_iteration(None), (1e-300, np.inf))
    with patch.object(options, 'unified_fast_paths', False):
        dense = invert_panels(*args, buyers=True)
    with patch('pyblp.markets.dynamic_likelihood._jacobian', side_effect=AssertionError):
        fast = invert_panels(*args, buyers=True)
    assert dense is not None and fast is not None
    for attr in ['delta', 'costs', 'demand_jacobian', 'supply_jacobian']:
        np.testing.assert_allclose(getattr(fast, attr), getattr(dense, attr), atol=1e-10, rtol=0.)
    for mid in fast.buyer_mass:
        np.testing.assert_array_equal(fast.buyer_mass[mid], dense.buyer_mass[mid])


def test_working_set_exact_reuse_eviction_and_invalidation():
    problem, truth, beta = dynamic_data('repurchase', beliefs=BELIEFS)
    panel = next(iter(problem._build_panels([[.3]], None, beta).values()))
    delta = truth[panel.structure.product_indices]
    path = panel.compute_inclusive_values(delta)[1]
    flows = delta[:, None] + panel.mu - panel.purchase
    def solve(x, f):
        return panel.compute_holding_values(x, f, belief_slopes=True)
    with patch.object(options, 'unified_fast_paths', False):
        expected = solve(path, flows)
    BeliefGrid.value.cache_clear()
    first = solve(path, flows)
    misses = BeliefGrid.value.cache_info().misses
    assert misses > 0
    BeliefGrid.value.cache_clear()
    second = solve(path, flows)
    assert BeliefGrid.value.cache_info().misses == 0
    for actual in [first, second]:
        for a, b in zip(actual[:2], expected[:2]):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(actual[2], expected[2]):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(actual[3]['own_belief_slopes'], expected[3]['own_belief_slopes'])
    changed = flows.copy()
    changed[0, 0] = np.nextafter(changed[0, 0], np.inf)
    solve(path, changed)
    assert BeliefGrid.value.cache_info().misses == 1
    with patch.object(options, 'belief_cache_bytes', 1):
        changed[0, 0] += .1
        solve(path, changed)
        assert not panel._belief_values


@pytest.mark.parametrize('basis', ['bernstein', 'inverse_bernstein', 'chebyshev'])
@pytest.mark.parametrize('numpy_only', [True, False])
def test_batched_sieve_with_random_intercept_and_budget_masks(basis, numpy_only, monkeypatch):
    if numpy_only:
        monkeypatch.setattr(bayes_batched, '_C_KERNEL', None)
    rng = np.random.default_rng(156)
    sizes = [5, 8, 6, 9, 8, 9, 7]
    n = sum(sizes)
    types = [3, 4, 5, 4, 4, 4, 4]
    data = dict(market_ids=np.repeat(np.arange(len(sizes)), sizes), firm_ids=np.arange(n) % 3,
                x=rng.normal(size=n), prices=rng.uniform(1., 2.8, n), shares=rng.uniform(.01, .04, n),
                demand_instruments=rng.normal(size=(n, 5)), supply_instruments=rng.normal(size=(n, 4)))
    # The first type in every market has no affordable products. Other types face a partial or empty mask.
    agents = dict(market_ids=np.repeat(np.arange(len(sizes)), types),
                  income=np.concatenate([np.linspace(.2, 4., i) for i in types]),
                  weights=np.concatenate([np.full(i, 1/i) for i in types]), nodes0=rng.normal(size=sum(types)))
    x1 = pyblp.Formulation('1 + x')
    problem = pyblp.IncomeSieveProblem((x1, None, x1), data, agents, basis=basis, degree=3,
                                   affordability=basis != 'inverse_bernstein')
    kw = dict(coefficients=[1.2, .08, .03]) if basis == 'chebyshev' else dict(increments=[1.1, 1.5, 1.7])
    for estimator, extra in [(pyblp.BayesianBLP, {}), (pyblp.QuasiBayes, dict(W=np.eye(problem.MD + problem.MS)))]:
        with patch.object(options, 'unified_fast_paths', False):
            reference = estimator(problem, sigma=[[.18]], **kw, **extra)
            assert reference._batched is None
            theta = np.array([reference.start, reference.start * 1.07])
            expected = reference.evaluate(theta)
        fast = estimator(problem, sigma=[[.18]], **kw, **extra)
        assert fast._batched is not None
        if estimator is pyblp.BayesianBLP:
            assert fast._batched_supply is not None
        actual = fast.evaluate(theta)
        for key in actual:
            assert np.isfinite(actual[key]).all(), key
            np.testing.assert_allclose(actual[key], expected[key], rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize('estimator', [pyblp.QuasiBayes, pyblp.BayesianBLP])
@pytest.mark.parametrize('joint', [True, False])
def test_same_seed_sieve_chains(estimator, joint):
    p = make_sieve('bernstein', supply=joint)
    extra = dict(W=np.eye(p.MD+p.MS)) if estimator is pyblp.QuasiBayes else {}
    def sample(fast):
        with patch.object(options, 'unified_fast_paths', fast):
            s = estimator(p, increments=[1.1, 1.5, 1.7], **extra)
            return s.sample(draws=8, warmup=4, chains=1, seed=82, progress=False)
    reference, optimized = sample(False), sample(True)
    np.testing.assert_allclose(optimized.theta, reference.theta, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(optimized.log_posterior, reference.log_posterior, atol=1e-9, rtol=1e-10)


def test_firm_blocks_and_condition_fallback():
    rng = np.random.default_rng(711)
    P = rng.uniform(.002, .008, (81, 13))
    w = np.full((13, 1), 1/13)
    U = -P * rng.uniform(.7, 2., P.shape)
    firms = tuple(np.arange(81) % 7)
    shares = P @ w
    matrix = P @ (w*U.T) - np.diag((U @ w).ravel())
    matrix *= np.equal.outer(firms, firms)
    actual = _firm_markups(firms, P, U, w, shares)
    np.testing.assert_allclose(actual, np.linalg.solve(matrix.T, shares), rtol=1e-13, atol=1e-13)
    U[0] *= 1e-18
    assert _firm_markups(firms, P, U, w, shares) is None
    assert _firm_markups(firms, P, 0*U, w, shares) is None


def test_custom_ownership_survives_dropped_product_fields(monkeypatch):
    rng = np.random.default_rng(433)
    J = 70
    data = dict(market_ids=np.zeros(J), firm_ids=np.arange(J) % 4, ownership=np.eye(J),
                shares=rng.uniform(.001, .01, J), prices=rng.uniform(1, 2, J), x=rng.normal(size=J),
                demand_instruments=rng.normal(size=(J, 4)), supply_instruments=rng.normal(size=(J, 2)))
    agents = dict(market_ids=np.zeros(4), nodes0=np.zeros(4), income=np.arange(3., 7.), weights=np.full(4, .25))
    x1 = pyblp.Formulation('1 + x')
    p = pyblp.IncomeSieveProblem((x1, None, x1), data, agents)
    monkeypatch.setattr(options, 'drop_product_fields', True)
    with patch('pyblp.markets.market._firm_markups', side_effect=AssertionError):
        full = pyblp.BayesianBLP(p, increments=[1.1, 1.5, 1.7])
        assert full._batched_supply is None
        assert np.isfinite(full.evaluate(full.start)['log_likelihood']).all()
        q = pyblp.QuasiBayes(p, increments=[1.1, 1.5, 1.7], W=np.eye(p.MD+p.MS))
        assert np.isfinite(q.evaluate(q.start)['objective']).all()


def test_singular_intermediate_supply_falls_back_to_dense():
    p = make_sieve('bernstein', supply=True)
    s = pyblp.BayesianBLP(p, increments=[1.1, 1.5, 1.7])
    assert s._batched_supply is not None
    original = s.evaluate(s.start)
    with patch.object(s._batched_supply, '_evaluate', side_effect=np.linalg.LinAlgError):
        dense = s.evaluate(s.start)
    for key in original:
        np.testing.assert_allclose(original[key], dense[key], atol=1e-10, rtol=0.)


def test_same_seed_learning_chain():
    p, truth, beta = dynamic_data(beliefs=BELIEFS, supply=True, extra=dict(costs_type='linear', allow_linear_costs=True))
    def sample(fast):
        with patch.object(options, 'unified_fast_paths', fast):
            s = pyblp.BayesianBLP(p, sigma=[[.3]], delta=truth, beta=[np.nan, np.nan, beta[-1]])
            return s.sample(draws=4, warmup=2, chains=1, seed=17, progress=False)
    reference, optimized = sample(False), sample(True)
    np.testing.assert_allclose(optimized.theta, reference.theta, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(optimized.log_posterior, reference.log_posterior, atol=1e-9, rtol=1e-10)


@pytest.mark.parametrize('quasi', [True, False])
def test_retry_one_unconverged_sieve_market(quasi, monkeypatch):
    """Failure of one batched contraction must not silently reject a valid posterior proposal."""
    p = make_sieve('inverse_bernstein', supply=quasi)
    kw = dict(increments=[1.1, 1.5, 1.7])
    sampler = pyblp.QuasiBayes(p, W=np.eye(p.MD+p.MS), **kw) if quasi else pyblp.BayesianBLP(p, **kw)
    theta = sampler.start * 1.08
    expected = sampler.evaluate([theta])
    batched = sampler._batched
    monkeypatch.setattr(bayes_batched, '_C_KERNEL', None)
    original = batched._solve_numpy
    def fail_one(start, prepared):
        solution = original(start, prepared)
        assert solution['converged'].all()
        solution['converged'][1] = False
        solution['delta'][1] = np.nan
        return solution
    monkeypatch.setattr(batched, '_solve_numpy', fail_one)
    actual = sampler.evaluate([theta])
    for key in actual:
        assert np.isfinite(actual[key]).all()
        np.testing.assert_allclose(actual[key], expected[key], rtol=0., atol=1e-9)
