"""Cross-check estimates when beliefs, income sieves and inference methods are combined."""
import numpy as np
import pytest
from scipy.stats import norm

import pyblp
from pyblp.markets.problem_market import ProblemMarket
from pyblp.markets.bayesian_beliefs import BeliefGrid


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(pyblp.options, 'verbose', False)


def make_sieve(basis, supply=False):
    rng = np.random.default_rng(815)
    T, J, I = 9, 3, 5
    markets = np.repeat(np.arange(T), J)
    z = rng.normal(size=(T * J, 3))
    prices = np.exp(1.0 + .07 * z[:, 0] + .1 * rng.normal(size=T * J))
    x = rng.normal(size=T * J)
    u = -2 + .3 * x - .26 * prices + rng.normal(0, .1, T * J)
    e = np.exp(u.reshape(T, J))
    products = dict(market_ids=markets, firm_ids=np.tile(np.arange(J), T), x=x, prices=prices,
                    shares=(e / (1 + e.sum(axis=1, keepdims=True))).ravel(), demand_instruments=z,
                    supply_instruments=z[:, :1])
    agents = dict(market_ids=np.repeat(np.arange(T), I), income=rng.uniform(3.2, 8, T * I),
                  weights=np.full(T * I, 1 / I), nodes0=np.zeros(T * I))
    x1 = pyblp.Formulation('1 + x')
    return pyblp.IncomeSieveProblem((x1, None, x1) if supply else x1, products, agents,
                               basis=basis, degree=3, affordability=basis == 'bernstein')


@pytest.mark.parametrize('basis', ['bernstein', 'inverse_bernstein', 'chebyshev'])
def test_sieve_posterior_targets(basis):
    problem = make_sieve(basis)
    start = np.array([1.2, .08, .03]) if basis == 'chebyshev' else np.array([1.1, 1.5, 1.7])
    options = dict(coefficients=start) if basis == 'chebyshev' else dict(increments=start)
    W = np.eye(problem.MD)
    quasi = pyblp.QuasiBayes(problem, W=W, batched=True, **options)
    full = pyblp.BayesianBLP(problem, batched=True, **options)
    assert quasi._batched is not None and full._batched is not None
    for theta in (start, start * [1.18, .8, 1.12]):
        pi, bounds = problem._sieve_parameters(None, theta) if basis == 'chebyshev' else problem._sieve_parameters(theta, None)
        fresh = pyblp.Problem.solve(problem, sigma=np.zeros((1, 1)), pi=pi, pi_bounds=bounds, method='1s',
                                    W=W, optimization=pyblp.Optimization('return'))
        np.testing.assert_allclose(quasi.evaluate(theta)['objective'], fresh.objective.ravel(), atol=1e-10)
        expanded = full._expand(theta)
        evaluated = full._evaluate_theta(theta, full.delta)
        np.testing.assert_allclose(evaluated['delta'], fresh.delta, atol=1e-9)
        expected = -np.log(problem.products.prices).sum()
        # Independently differentiate shares in a newly built market at the candidate sieve.
        for t, indices in problem._product_market_indices.items():
            market = ProblemMarket(problem, t, full._parameters, expanded.sigma, expanded.pi, expanded.rho)
            d = fresh.delta[indices]
            jac = []
            for direction in np.eye(market.J):
                step = direction[:, None] * 1e-5
                hi = market.compute_probabilities(d + step)[0] @ market.agent_weights
                lo = market.compute_probabilities(d - step)[0] @ market.agent_weights
                jac.append(((hi - lo) / 2e-5).ravel())
            expected -= np.linalg.slogdet(jac)[1]
        np.testing.assert_allclose(full.evaluate(theta)['log_jacobian'], expected, atol=1e-7)
    invalid = [-1., 0., 0.] if basis != 'chebyshev' else [1., 0., 1.]
    for sampler in (quasi, full):
        assert np.isneginf(sampler.log_prior_density(invalid))
        draws = sampler.sample(draws=4, warmup=2, chains=1, seed=13, progress=False)
        fitted = draws.results_at(0, 0)
        np.testing.assert_allclose(fitted.pi[0, 1:], draws.theta[0, 0])
        assert np.isfinite(fitted.compute_demand_curvature()).all()


def dynamic_data(model='one-time', discount=.4, beliefs=None, extra=None, supply=False, static_panels=False):
    rng = np.random.default_rng(961)
    T, J, I = 4, 2, 3
    n = 2 * T * J
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    prices = np.exp(.1 * z + .15 * rng.normal(size=n))
    data = dict(market_ids=np.repeat(np.arange(2 * T), J), panel_ids=np.repeat([0, 1], T * J),
                periods=np.tile(np.repeat(np.arange(T), J), 2), x=x, firm_ids=np.tile([0, 1], 2 * T),
                prices=prices, shares=np.full(n, .03), demand_instruments=z, entrants=np.ones(n))
    if static_panels:
        data['panel_ids'] = data['market_ids'].copy()
    agents = dict(market_ids=np.repeat(np.arange(2 * T), I), weights=np.full(2 * T * I, 1 / I),
                  nodes0=np.tile([-1., 0., 1.], 2 * T))
    forms = (pyblp.Formulation('1 + x + prices'), pyblp.Formulation('0 + x'))
    if supply:
        forms += (pyblp.Formulation('1 + x'),)
    config = dict(agent_data=agents, model=model, discount_factor=discount, grid_points=10,
                  quadrature_nodes=5, beliefs=beliefs, **(extra or {}))
    beta = [-1.4, .25, -1.35]
    truth = beta[0] + beta[1] * x + beta[2] * prices + rng.normal(0, .08, n)
    p = pyblp.DynamicProblem(forms, data, **config)
    data['shares'] = p.compute_shares(truth, [[.3]], beta=beta).ravel()
    return pyblp.DynamicProblem(forms, data, **config), truth, beta


BELIEFS = pyblp.BayesianBeliefs(((-.8, .15, .55), (.25, .48, .7)), prior=.4, belief_points=5,
                                value_bounds=(-6., 4.))


def test_filter_and_bellman():
    x = np.array([-.7, -.1, .6, .05])
    odds = .4 / .6
    reference = [.4]
    for last, now in zip(x[:-1], x[1:]):
        p0, p1 = [norm.pdf(now, a + b * last, sd) for a, b, sd in BELIEFS.regimes]
        odds *= p1 / p0
        reference.append(odds / (1 + odds))
    np.testing.assert_allclose(BELIEFS.filter(x), reference)
    grid = BeliefGrid(BELIEFS, 20, 4., 7)
    np.testing.assert_allclose(grid.transition.sum(axis=1), 1., atol=1e-14)
    # A Bayesian posterior is a martingale. Quadrature error shrinks as the predictive mixture is integrated.
    fine = BeliefGrid(BELIEFS, 16, 4., 85)
    q = np.tile(np.linspace(0, 1, BELIEFS.belief_points), 16)
    np.testing.assert_allclose(fine.transition @ q, q, atol=2e-5)
    value, _, _, converged = grid.value(0., .6, 0., 1e-12, 100)
    assert converged
    np.testing.assert_allclose(value, np.logaddexp(grid.state, .6 * (grid.transition @ value)), atol=1e-11)


@pytest.mark.parametrize('model', ['one-time', 'repurchase'])
def test_dynamic_learning(model):
    p, truth, beta = dynamic_data(model, beliefs=BELIEFS)
    details = p.compute_dynamics(truth, [[.3]], beta=beta)
    for result in details.values():
        np.testing.assert_allclose(result['belief_probabilities'], BELIEFS.filter(result['inclusive_values']))
    after = truth.copy()
    after[4:8] += .2
    before_shares = p.compute_shares(truth, [[.3]], beta=beta)
    after_shares = p.compute_shares(after, [[.3]], beta=beta)
    np.testing.assert_allclose(after_shares[:4], before_shares[:4], atol=1e-10)
    fitted = p.solve(sigma=[[.3]], beta=[np.nan, np.nan, beta[-1]], optimization=pyblp.Optimization('return'),
                     method='1s')
    np.testing.assert_allclose(fitted.delta.ravel(), truth, atol=2e-8)
    assert np.isfinite(fitted.compute_elasticities()).all()
    quasi = pyblp.QuasiBayes(fitted, W=fitted.W, batched=True)
    np.testing.assert_allclose(quasi.evaluate(fitted.theta.ravel())['objective'], fitted.objective.ravel(), atol=1e-9)


def test_full_dynamic_likelihood():
    p, truth, beta = dynamic_data(beliefs=BELIEFS)
    sampler = pyblp.BayesianBLP(p, sigma=[[.3]], delta=truth)
    observed = sampler.evaluate([.3])
    jac = np.empty((p.N, p.N))
    for j in range(p.N):
        step = 2e-5 * np.eye(p.N)[j]
        jac[:, j] = ((p.compute_shares(truth + step, [[.3]], beta=beta) -
                      p.compute_shares(truth - step, [[.3]], beta=beta)) / 4e-5).ravel()
    np.testing.assert_allclose(observed['log_jacobian'],
                               -np.linalg.slogdet(jac)[1] - np.log(p.products.prices).sum(), atol=2e-7)
    assert np.isfinite(observed['log_likelihood']).all()
    draws = sampler.sample(draws=3, warmup=1, chains=1, seed=14, progress=False)
    assert isinstance(draws.results_at(0, 0), pyblp.DynamicProblemResults)


def test_dynamic_supply_change_of_variables_matches_static_limit():
    p, truth, beta = dynamic_data(discount=0., supply=True, static_panels=True,
                                  extra=dict(costs_type='linear', allow_linear_costs=True))
    # Copy the raw exogenous fields and the excluded instrument, preserving the original IV span.
    products = {k: p.products[k] for k in ('market_ids', 'x', 'prices', 'shares', 'firm_ids')}
    products['demand_instruments'] = p.products.ZD[:, :1]
    agents = {k: p.agents[k] for k in ('market_ids', 'nodes', 'weights')}
    static = pyblp.Problem(p.product_formulations, products, agent_data=agents)
    kw = dict(sigma=[[.3]], beta=[np.nan, np.nan, beta[-1]], delta=truth)
    dynamic_fit = pyblp.BayesianBLP(p, **kw).evaluate([.3, beta[-1]])
    static_fit = pyblp.BayesianBLP(static, **kw).evaluate([.3, beta[-1]])
    for key in ('log_jacobian', 'log_likelihood', 'linear'):
        np.testing.assert_allclose(dynamic_fit[key], static_fit[key], rtol=2e-6, atol=1e-6)


@pytest.mark.parametrize('model', ['one-time', 'repurchase'])
def test_joint_dynamic_likelihood_with_learning(model):
    p, truth, beta = dynamic_data(model, beliefs=BELIEFS, supply=True,
                                  extra=dict(costs_type='linear', allow_linear_costs=True))
    kw = dict(sigma=[[.3]], beta=[np.nan, np.nan, beta[-1]], delta=truth)
    full = pyblp.BayesianBLP(p, **kw)
    result = full.evaluate([.3, beta[-1]])
    assert np.isfinite(result['log_likelihood']).all()
    # Inversion, pricing and filtering must use the same fitted dynamic model throughout.
    fitted = p.solve(sigma=[[.3]], beta=kw['beta'], method='1s', optimization=pyblp.Optimization('return'))
    evaluated = full._evaluate_theta(full.start, full.delta)
    costs = fitted.compute_costs()
    np.testing.assert_allclose(evaluated['stats']['y22'], (costs.T @ costs).item(), atol=2e-7)


def test_income_likelihood_with_reciprocal_sieve_and_annual_survey():
    p = make_sieve('inverse_bernstein', supply=True)
    incomes = p.agents.demographics[:, 0]
    years = 2020 + p.products.market_ids.astype(int).ravel() // 3
    targets = {2020: 6., 2021: 5.5, 2022: 5.7}
    kw = dict(increments=[1.1, 1.5, 1.7], agent_income_k=incomes, years=years, dat_targets=targets, dat_n=20)
    full = pyblp.IncomeLikelihoodBLP(p, **kw)
    draw = full.start * 1.1
    ev = full._evaluate_theta(draw, full.delta)
    assert np.isfinite(ev['log_jacobian'])
    groups = {}
    params = full._expand(draw)
    for t, idx in p._product_market_indices.items():
        m = ProblemMarket(p, t, full._parameters, params.sigma, params.pi, params.rho)
        probabilities = m.compute_probabilities(ev['delta'][idx])[0]
        weights = m.agent_weights.ravel() * probabilities.sum(axis=0)
        groups.setdefault(years[idx[0]], []).append((weights, incomes[p._agent_market_indices[t]]))
    ll = 0.
    for year, pairs in groups.items():
        w, y = (np.concatenate(v) for v in zip(*pairs))
        mean = np.average(y, weights=w)
        variance = np.average((y - mean) ** 2, weights=w)
        np.testing.assert_allclose(ev['dat_by_yr'][year], [mean, np.sqrt(variance)])
        ll -= .5 * ((targets[year] - mean) ** 2 / (variance / 20) + np.log(variance / 20))
    np.testing.assert_allclose(ev['dat_ll'], ll)
    draws = full.sample(draws=3, warmup=1, chains=1, progress=False, seed=5)
    assert np.isfinite(draws.dat_ll).all()


def test_grouped_boxcox_quantity_prices():
    rng = np.random.default_rng(73)
    T, J = 5, 3
    x = rng.normal(size=(T, J))
    price = np.array([3., 1.8, 2.4])
    budget = np.broadcast_to(np.linspace(3., 4., T)[:, None], x.shape)
    # Independent logit choices and units purchased, with a square-root Box–Cox transform.
    exp_u = np.exp(-.4 + .25 * x - 1.7 * 2 * (np.sqrt(price) - 1))
    choices = exp_u / (1 + exp_u.sum(axis=1, keepdims=True))
    data = dict(market_ids=np.repeat(np.arange(T), J), pricing_ids=np.zeros(T * J), x=x.ravel(),
                product_ids=np.tile(np.arange(J), T), firm_ids=np.tile([0, 0, 1], T),
                prices=np.tile(price, T), shares=(choices * np.sqrt(budget / price)).ravel(),
                market_sizes=np.repeat(np.arange(1, T + 1), J), demand_instruments=np.tile(np.log(price), T))
    fit = pyblp.BoxCoxProblem(pyblp.Formulation('1 + x + prices'), data, budget.ravel()).solve(lambda_=.5, method='1s')
    costs = fit.compute_costs().reshape(T, J)
    np.testing.assert_allclose(costs, np.tile(costs[0], (T, 1)), atol=1e-12)
    np.testing.assert_allclose(fit.compute_prices(market_id=1).ravel(), price, atol=1e-9)
    weights = np.arange(1, T + 1)
    def profits(p):
        shares = fit.compute_shares(prices=np.tile(p, T)).reshape(T, J)
        return np.sum(weights[:, None] * shares[:, :2] * (p[None, :2] - costs[:, :2]))
    for j in (0, 1):
        dp = np.eye(J)[j] * 1e-5
        assert abs(profits(price + dp) - profits(price - dp)) / 2e-5 < 1e-7


def test_dynamic_income_moments_with_learning():
    rng = np.random.default_rng(74)
    T, J, I = 4, 3, 5
    prices = rng.uniform(.7, 1.5, (T, J))
    x = rng.normal(size=(T, J))
    data = dict(market_ids=np.repeat(np.arange(2020, 2020 + T), J), year=np.repeat(np.arange(2020, 2020 + T), J),
                product_ids=np.tile(np.arange(J), T), panel_ids=np.zeros(T * J), prices=prices.ravel(), x=x.ravel(),
                shares=np.full(T * J, .03), demand_instruments=rng.normal(size=(T * J, 3)))
    agents = dict(market_ids=np.repeat(np.arange(2020, 2020 + T), I), nodes0=np.tile(np.linspace(-1, 1, I), T),
                  weights=np.full(T * I, 1 / I), y=np.tile(np.linspace(3, 6, I), T))
    config = dict(agent_data=agents, agent_formulation=pyblp.Formulation('1 + y'), model='repurchase',
                  beliefs=BELIEFS, grid_points=10, quadrature_nodes=3, discount_factor=.3)
    forms = (pyblp.Formulation('1 + x'), pyblp.Formulation('0 + prices'))
    problem = pyblp.DynamicProblem(forms, data, **config)
    delta = -1.6 + .3 * x.ravel() + rng.normal(0, .05, T * J)
    data['shares'] = problem.compute_shares(delta, [[.15]], pi=[[-1.3, .04]]).ravel()
    problem = pyblp.DynamicProblem(forms, data, **config)
    model = pyblp.DynamicIncomeGMM(problem, data, agents, panel_id=0, income_targets={2022: 4.5},
                                   holding_targets={2023: (24., 3.)})
    result = model.evaluate([-1.3, .15, .04], model.W_initial())
    np.testing.assert_allclose(result['delta'].ravel(), delta, atol=1e-8)
    assert np.isfinite(result['income_values']).all() and np.isfinite(result['holding_values']).all()


@pytest.mark.parametrize('model', ['one-time', 'repurchase'])
def test_myopic_consumers_still_filter(model):
    p, truth, beta = dynamic_data(model, beliefs=BELIEFS, discount=0.)
    for panel in p.compute_dynamics(truth, [[.3]], beta=beta).values():
        path = panel['inclusive_values']
        np.testing.assert_allclose(panel['belief_probabilities'], BELIEFS.filter(path))
        for prior in (0., 1.):
            belief = pyblp.BayesianBeliefs(BELIEFS.regimes, prior=prior)
            np.testing.assert_array_equal(belief.filter(path), np.full_like(path, prior))


def test_dynamic_income_buyer_likelihood():
    p, truth, beta = dynamic_data('repurchase', beliefs=BELIEFS)
    incomes = np.tile([5., 8., 13.], p.T)
    years = np.tile(np.repeat(np.arange(2019, 2023), 2), 2)
    full = pyblp.IncomeLikelihoodBLP(p, sigma=[[.3]], beta=[np.nan, np.nan, beta[-1]], delta=truth,
                                     years=years, agent_income_k=incomes, dat_targets={2021: 9.})
    path = p.compute_dynamics(truth, [[.3]], beta=beta)
    mass = sum(panel['buying'][2] for panel in path.values())
    income = incomes[:3]
    mean = np.average(income, weights=mass)
    sd = np.sqrt(np.average((income - mean) ** 2, weights=mass))
    evaluated = full._evaluate_theta(full.start, full.delta)
    np.testing.assert_allclose(evaluated['dat_by_yr'][2021], [mean, sd], atol=1e-10)
    assert np.isfinite(evaluated['dat_ll'])


def test_student_t_income_sieve_without_fixed_effects():
    p = make_sieve('inverse_bernstein', supply=True)
    full = pyblp.IncomeLikelihoodBLP(p, increments=[1.1, 1.5, 1.7], student_t=True,
                                     years=2020 + p.products.market_ids.astype(int).ravel() // 3,
                                     agent_income_k=p.agents.demographics[:, 0], dat_targets={2021: 5.7})
    evaluation = full._evaluate_theta(full.start, full.delta)
    w = np.linspace(.4, 2.1, p.N)
    stats = full._weighted_stats(evaluation['y1'], evaluation['y2'], full._weighted_context(w))
    expected = evaluation['y1'] @ (w * evaluation['y2'])
    np.testing.assert_allclose(stats['y12'], expected)
    base = pyblp.BayesianBLP(p, increments=[1.1, 1.5, 1.7])
    np.testing.assert_allclose(full.evaluate(full.start)['log_likelihood'],
                               base.evaluate(full.start)['log_likelihood'] + evaluation['dat_ll'])
    draws = full.sample(draws=4, warmup=2, chains=1, seed=19, progress=False)
    assert np.isfinite(draws.nu).all() and np.isfinite(draws.dat_ll).all()


@pytest.mark.parametrize('second', [[0, 0, 0, 0, 0, 0, 0], [1, 2, 1, 2, 3, 3, 4]])
def test_weighted_fixed_effects_with_singletons_and_components(second):
    from pyblp.bayes_blp import _fixed_effect_rank
    rng = np.random.default_rng(116)
    first, second = np.array([0, 0, 1, 1, 2, 2, 3]), np.array(second)
    F = np.column_stack([np.eye(v.max() + 1)[v] for v in (first, second)])
    w = rng.uniform(.3, 1.7, first.size)
    y = rng.normal(size=(first.size, 2))
    rank = np.linalg.matrix_rank(F)
    assert _fixed_effect_rank(np.column_stack([first, second])) == rank
    projector = pyblp.WeightedTwoWayFE(first, second, expected_rank=rank)
    projector.update_weights(w)
    # The ratio of pseudo-determinants is invariant to the omitted dummy level.
    ws = np.linalg.svd(np.sqrt(w)[:, None] * F, compute_uv=False)[:rank]
    us = np.linalg.svd(F, compute_uv=False)[:rank]
    np.testing.assert_allclose(projector._logdet - projector._unit_logdet, 2 * np.log(ws / us).sum(), atol=1e-12)
    coefficients = np.linalg.lstsq(np.sqrt(w)[:, None] * F, np.sqrt(w)[:, None] * y, rcond=None)[0]
    np.testing.assert_allclose(projector.absorb(y), y - F @ coefficients, atol=1e-13)
    # A conditional FE draw changes only the component in the column space of F.
    simulated = projector.sample_residuals(y, np.eye(2), rng)
    np.testing.assert_allclose(projector.absorb(simulated), projector.absorb(y), atol=1e-13)


@pytest.mark.parametrize('absorbed', ['C(group)', 'C(group) + C(period_group)'])
def test_student_t_uses_model_fixed_effects(absorbed):
    base = make_sieve('bernstein', supply=True)
    data = {k: base.products[k] for k in ('market_ids', 'x', 'prices', 'shares', 'firm_ids')}
    data.update(group=np.tile(np.arange(3), base.T), period_group=base.products.market_ids.ravel() % 3,
                demand_instruments=base.products.ZD[:, :3], supply_instruments=base.products.ZS[:, :1])
    agents = dict(market_ids=base.agents.market_ids, income=base.agents.demographics[:, 0],
                  weights=base.agents.weights, nodes=base.agents.nodes)
    x = pyblp.Formulation('0 + x', absorb=absorbed)
    p = pyblp.IncomeSieveProblem((x, None, x), data, agents, degree=3)
    sampler = pyblp.IncomeLikelihoodBLP(p, increments=[1.1, 1.5, 1.7], student_t=True, use_dat=False)
    assert sampler.fixed_effects_rank == (5 if '+' in absorbed else 3)
    draws = sampler.sample(draws=3, warmup=2, chains=1, seed=29, progress=False)
    assert np.isfinite(draws.log_likelihood).all() and np.isfinite(draws.log_posterior).all()


def test_saved_market_with_product_specific_demographics():
    base = make_sieve('bernstein')
    products = {k: base.products[k] for k in ('market_ids', 'x', 'prices', 'shares', 'firm_ids')}
    products['demand_instruments'] = base.products.ZD[:, :3]
    rng = np.random.default_rng(116)
    agents = dict(market_ids=base.agents.market_ids, weights=base.agents.weights,
                  nodes=rng.normal(size=base.agents.size))
    for j in range(3):
        agents[f'dem{j}'] = rng.normal(size=base.agents.size)
    p = pyblp.Problem((pyblp.Formulation('1 + x + prices'), pyblp.Formulation('0 + x')),
                      products, pyblp.Formulation('0 + dem'), agents)
    sampler = pyblp.BayesianBLP(p, sigma=[[.3]], pi=[[.1]], batched=False)
    market = next(iter(sampler._templates.values()))
    legacy = object.__new__(type(market))
    legacy.__setstate__({k: v for k, v in market.__getstate__().items()
                         if k not in ('_income_sieve', '_income_affordability')})
    np.testing.assert_array_equal(legacy.compute_mu(), market.compute_mu())
    np.testing.assert_array_equal(legacy.update_mu_with_variable('prices', market.products.prices),
                                  market.update_mu_with_variable('prices', market.products.prices))
