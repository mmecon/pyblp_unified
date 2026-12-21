"""Tests for compute_demand_curvature() (Miravete-Seim-Thurk own-variable curvature)."""
import numpy as np
import pandas as pd
import pytest

import pyblp


def _finite_diff_own_derivatives(results, market_id, h_rel=1e-5):
    """Central finite differences of own market shares with respect to own price in one market."""
    products = results.problem.products
    mask = products.market_ids.ravel() == market_id
    prices = products.prices[mask].ravel().astype(float)
    shares0 = results.compute_shares(market_id=market_id).ravel()
    J = prices.size
    ds = np.empty(J)
    d2s = np.empty(J)
    for j in range(J):
        h = h_rel * max(1.0, abs(prices[j]))
        p_plus = prices.copy()
        p_minus = prices.copy()
        p_plus[j] += h
        p_minus[j] -= h
        s_plus = results.compute_shares(prices=p_plus, market_id=market_id).ravel()[j]
        s_minus = results.compute_shares(prices=p_minus, market_id=market_id).ravel()[j]
        ds[j] = (s_plus - s_minus) / (2.0 * h)
        d2s[j] = (s_plus - 2.0 * shares0[j] + s_minus) / (h * h)
    eps = ds * prices / shares0
    rho = shares0 * d2s / (ds ** 2)
    return eps, rho


def _make_synthetic_data(n_markets=6, J=5, nested=False, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_markets):
        prices = rng.uniform(15.0, 50.0, size=J)
        fed = rng.uniform(0.0, 4.0, size=J)
        x = rng.normal(size=J)
        xi = rng.normal(scale=0.3, size=J)
        delta = -0.06 * prices + 0.5 * x + xi - 1.5
        exp_d = np.exp(delta)
        shares = exp_d / (1.0 + exp_d.sum())
        for j in range(J):
            row = {
                'market_ids': t,
                'firm_ids': j,
                'product_ids': j,
                'prices': prices[j],
                'fed': fed[j],
                'p_ref': 5.0,
                'x': x[j],
                'shares': shares[j],
                'demand_instruments0': rng.normal(),
                'demand_instruments1': rng.normal(),
                'demand_instruments2': rng.normal(),
                'demand_instruments3': rng.normal(),
            }
            if nested:
                row['nesting_ids'] = 'A' if j < max(1, J // 2) else 'B'
            rows.append(row)
    return pd.DataFrame(rows)


def test_plain_logit_linear_closed_form():
    # Include a single-product monopolist market (t=0, J=1) and multi-product markets
    df_multi = _make_synthetic_data(n_markets=5, J=5, seed=1)
    df_mono = _make_synthetic_data(n_markets=1, J=1, seed=11)
    df_mono['market_ids'] = 99
    df = pd.concat([df_multi, df_mono], ignore_index=True)

    prob = pyblp.Problem(pyblp.Formulation('1 + prices + x'), df)
    fit = prob.solve(method='1s')
    curv = fit.compute_demand_curvature()
    assert curv.shape == (len(df), 2)
    shares = fit.problem.products.shares.ravel()
    prices = fit.problem.products.prices.ravel()
    alpha = fit.beta[1, 0]
    expected_eps = alpha * prices * (1.0 - shares)
    expected_rho = (1.0 - 2.0 * shares) / (1.0 - shares)
    np.testing.assert_allclose(curv[:, 0], expected_eps, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(curv[:, 1], expected_rho, rtol=1e-12, atol=1e-12)

    # Exact single-product monopolist pass-through identity: tau = 1 / (2 - rho)
    pt_mono = fit.compute_passthrough(market_id=99)
    curv_mono = fit.compute_demand_curvature(market_id=99)
    np.testing.assert_allclose(pt_mono.item(), 1.0 / (2.0 - curv_mono[0, 1]), rtol=1e-11, atol=1e-11)


def test_plain_logit_log_price_closed_form():
    df_multi = _make_synthetic_data(n_markets=5, J=5, seed=2)
    df_mono = _make_synthetic_data(n_markets=1, J=1, seed=12)
    df_mono['market_ids'] = 99
    df = pd.concat([df_multi, df_mono], ignore_index=True)

    prob = pyblp.Problem(pyblp.Formulation('1 + I(-log(prices)) + x'), df)
    fit = prob.solve(method='1s')
    curv = fit.compute_demand_curvature()
    shares = fit.problem.products.shares.ravel()
    alpha_pos = fit.beta[1, 0]
    expected_eps = -alpha_pos * (1.0 - shares)
    expected_rho = (1.0 / alpha_pos + 1.0 - 2.0 * shares) / (1.0 - shares)
    np.testing.assert_allclose(curv[:, 0], expected_eps, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(curv[:, 1], expected_rho, rtol=1e-12, atol=1e-12)

    pt_mono = fit.compute_passthrough(market_id=99)
    curv_mono = fit.compute_demand_curvature(market_id=99)
    np.testing.assert_allclose(pt_mono.item(), 1.0 / (2.0 - curv_mono[0, 1]), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize('price_expr', ['I(-log(prices - fed))', 'I(-log((prices - fed) / p_ref))'])
def test_rc_nonlinear_german_price_and_spec_c(price_expr):
    df_multi = _make_synthetic_data(n_markets=4, J=5, seed=3)
    df_mono = _make_synthetic_data(n_markets=1, J=1, seed=13)
    df_mono['market_ids'] = 99
    df = pd.concat([df_multi, df_mono], ignore_index=True)
    mids = sorted(df['market_ids'].unique())
    rng = np.random.default_rng(10)
    n_ag = 25
    agents = pd.DataFrame({
        'market_ids': np.repeat(mids, n_ag),
        'weights': np.full(len(mids) * n_ag, 1.0 / n_ag),
        'nodes0': rng.normal(size=len(mids) * n_ag),
        'ly': rng.normal(scale=0.5, size=len(mids) * n_ag),
    })
    prob = pyblp.Problem(
        product_formulations=(pyblp.Formulation('1 + x'), pyblp.Formulation(f'0 + {price_expr}')),
        product_data=df,
        agent_formulation=pyblp.Formulation('1 + ly'),
        agent_data=agents,
        rc_types=['log'],
    )
    fit = prob.solve(
        sigma=[[0.8]], pi=[[1.1, -0.35]],
        sigma_bounds=([[0.8]], [[0.8]]),
        pi_bounds=([[1.1, -0.35]], [[1.1, -0.35]]),
        optimization=pyblp.Optimization('return'),
        method='1s',
    )
    curv = fit.compute_demand_curvature()
    for t in [0, 99]:
        mask = fit.problem.products.market_ids.ravel() == t
        curv_t = fit.compute_demand_curvature(market_id=t)
        np.testing.assert_allclose(curv[mask], curv_t, rtol=1e-13, atol=1e-13)
        elast_t = fit.compute_elasticities(market_id=t)
        np.testing.assert_allclose(curv_t[:, 0], np.diag(elast_t), rtol=1e-12, atol=1e-12)

        jac_t = fit.compute_demand_jacobians(market_id=t)
        hess_t = fit.compute_demand_hessians(market_id=t)
        shares_t = fit.problem.products.shares[mask].ravel()
        ds_diag = np.diag(jac_t)
        d2s_diag = np.einsum('jjj->j', hess_t)
        np.testing.assert_allclose(curv_t[:, 1], shares_t * d2s_diag / (ds_diag ** 2), rtol=1e-12, atol=1e-12)

        fd_eps, fd_rho = _finite_diff_own_derivatives(fit, market_id=t)
        np.testing.assert_allclose(curv_t[:, 0], fd_eps, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(curv_t[:, 1], fd_rho, rtol=1e-4, atol=1e-5)

    # Exact monopolist pass-through check on market 99
    pt_mono = fit.compute_passthrough(market_id=99)
    curv_mono = fit.compute_demand_curvature(market_id=99)
    np.testing.assert_allclose(pt_mono.item(), 1.0 / (2.0 - curv_mono[0, 1]), rtol=1e-10, atol=1e-10)


def test_nested_logit_and_epsilon_scale():
    # Nested logit with RC + nonlinear price
    df = _make_synthetic_data(n_markets=5, J=6, nested=True, seed=4)
    prob = pyblp.Problem(
        product_formulations=(pyblp.Formulation('1 + x'), pyblp.Formulation('0 + I(-log(prices))')),
        product_data=df,
        integration=pyblp.Integration('product', 5),
        rc_types=['log'],
    )
    fit = prob.solve(
        sigma=[[0.5]], rho=0.4,
        sigma_bounds=([[0.5]], [[0.5]]), rho_bounds=(0.4, 0.4),
        optimization=pyblp.Optimization('return'),
        method='1s',
    )
    curv0 = fit.compute_demand_curvature(market_id=0)
    jac0 = fit.compute_demand_jacobians(market_id=0)
    hess0 = fit.compute_demand_hessians(market_id=0)
    mask0 = fit.problem.products.market_ids.ravel() == 0
    shares0 = fit.problem.products.shares[mask0].ravel()
    expected_rho0 = shares0 * np.einsum('jjj->j', hess0) / (np.diag(jac0) ** 2)
    np.testing.assert_allclose(curv0[:, 0], np.diag(fit.compute_elasticities(market_id=0)), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(curv0[:, 1], expected_rho0, rtol=1e-12, atol=1e-12)
    fd_eps, fd_rho = _finite_diff_own_derivatives(fit, market_id=0)
    np.testing.assert_allclose(curv0[:, 0], fd_eps, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(curv0[:, 1], fd_rho, rtol=1e-4, atol=1e-5)

    # epsilon_scale != 1 (both prices and name=None), including monopolist market 99
    df2_m = _make_synthetic_data(n_markets=5, J=5, nested=False, seed=5)
    df2_1 = _make_synthetic_data(n_markets=1, J=1, nested=False, seed=15)
    df2_1['market_ids'] = 99
    df2 = pd.concat([df2_m, df2_1], ignore_index=True)
    prob2 = pyblp.Problem(
        product_formulations=(pyblp.Formulation('1 + prices + x'), pyblp.Formulation('0 + prices')),
        product_data=df2,
        integration=pyblp.Integration('product', 5),
        epsilon_scale=2.5,
    )
    fit2 = prob2.solve(
        sigma=[[0.02]], sigma_bounds=([[0.02]], [[0.02]]),
        optimization=pyblp.Optimization('return'),
        method='1s',
    )
    curv2_0 = fit2.compute_demand_curvature(market_id=0)
    jac2_0 = fit2.compute_demand_jacobians(market_id=0)
    hess2_0 = fit2.compute_demand_hessians(market_id=0)
    m0 = fit2.problem.products.market_ids.ravel() == 0
    s2_0 = fit2.problem.products.shares[m0].ravel()
    expected_rho2 = s2_0 * np.einsum('jjj->j', hess2_0) / (np.diag(jac2_0) ** 2)
    np.testing.assert_allclose(curv2_0[:, 0], np.diag(fit2.compute_elasticities(market_id=0)), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(curv2_0[:, 1], expected_rho2, rtol=1e-12, atol=1e-12)

    # Exact monopolist pass-through check with epsilon_scale != 1
    pt2_mono = fit2.compute_passthrough(market_id=99)
    curv2_mono = fit2.compute_demand_curvature(market_id=99)
    np.testing.assert_allclose(pt2_mono.item(), 1.0 / (2.0 - curv2_mono[0, 1]), rtol=1e-10, atol=1e-10)

    # name=None (delta) with epsilon_scale != 1: check against finite diff in delta
    curv_delta0 = fit2.compute_demand_curvature(name=None, market_id=0)
    delta0 = fit2.delta[m0].ravel()
    h = 1e-4
    for j in range(5):
        dp = delta0.copy(); dm = delta0.copy()
        dp[j] += h; dm[j] -= h
        sp = fit2.compute_shares(delta=dp, market_id=0).ravel()[j]
        sm = fit2.compute_shares(delta=dm, market_id=0).ravel()[j]
        ds = (sp - sm) / (2 * h)
        d2s = (sp - 2 * s2_0[j] + sm) / (h * h)
        np.testing.assert_allclose(curv_delta0[j, 0], ds * delta0[j] / s2_0[j], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(curv_delta0[j, 1], s2_0[j] * d2s / (ds ** 2), rtol=1e-5, atol=1e-6)


def test_blp_autos_finite_diff_and_passthrough():
    product_data = pd.read_csv(pyblp.data.BLP_PRODUCTS_LOCATION)
    agent_data = pd.read_csv(pyblp.data.BLP_AGENTS_LOCATION)
    problem = pyblp.Problem(
        product_formulations=(
            pyblp.Formulation('1 + hpwt + air + mpd + space'),
            pyblp.Formulation('1 + prices + hpwt + air + mpd + space'),
        ),
        product_data=product_data,
        agent_formulation=pyblp.Formulation('0 + I(1 / income)'),
        agent_data=agent_data,
    )
    sigma = np.diag([2.0, 0.0, 1.5, 0.5, 0.5, 0.5])
    pi = np.array([[0.0], [-40.0], [0.0], [0.0], [0.0], [0.0]])
    fit = problem.solve(
        sigma=sigma, pi=pi,
        sigma_bounds=(sigma, sigma), pi_bounds=(pi, pi),
        optimization=pyblp.Optimization('return'),
    )
    curv = fit.compute_demand_curvature()
    assert curv.shape == (len(product_data), 2)
    m0 = sorted(product_data['market_ids'].unique())[0]
    curv0 = fit.compute_demand_curvature(market_id=m0)
    fd_eps, fd_rho = _finite_diff_own_derivatives(fit, market_id=m0, h_rel=1e-5)
    np.testing.assert_allclose(curv0[:, 0], fd_eps, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(curv0[:, 1], fd_rho, rtol=1e-3, atol=1e-4)

    # Single-product firm override: equilibrium pass-through diagonal differs from 1/(2 - rho)
    # only by small rival-response feedback (~0.7% max here)
    m0_n = int((product_data['market_ids'] == m0).sum())
    pt0 = fit.compute_passthrough(firm_ids=np.arange(m0_n), market_id=m0)
    tau0 = 1.0 / (2.0 - curv0[:, 1])
    np.testing.assert_allclose(np.diag(pt0), tau0, rtol=1e-2, atol=2e-2)


@pytest.mark.parametrize(
    'basis,affordability,income_scale',
    [
        ('bernstein', False, None),
        ('bernstein', False, 20.0),
        ('bernstein', True, None),
        ('chebyshev', False, None),
        ('inverse_bernstein', False, None),
    ],
)
def test_income_sieve_demand_curvature(basis, affordability, income_scale):
    rng = np.random.default_rng(123)
    T, J, I = 10, 5, 30
    prod_rows = []
    ag_rows = []
    for t in range(T + 1):
        Jt = 1 if t == T else J
        prices = rng.uniform(5.0, 16.0, size=Jt)
        x = rng.normal(size=Jt)
        incomes = rng.uniform(22.0, 80.0, size=I)
        if affordability:
            incomes[:4] = rng.uniform(6.0, 12.0, size=4)
        u = -0.10 * prices[:, None] + 0.4 * x[:, None] - 1.2 + 0.01 * incomes[None, :]
        if affordability:
            u = np.where(incomes[None, :] > prices[:, None], u, -np.inf)
        e = np.exp(u)
        shares = (e / (1.0 + e.sum(axis=0, keepdims=True))).mean(axis=1)
        for j in range(Jt):
            prod_rows.append({
                'market_ids': t,
                'firm_ids': j,
                'prices': prices[j],
                'x': x[j],
                'shares': shares[j],
                'demand_instruments0': rng.normal(),
                'demand_instruments1': rng.normal(),
                'demand_instruments2': rng.normal(),
                'demand_instruments3': rng.normal(),
            })
        for i in range(I):
            ag_rows.append({
                'market_ids': t,
                'weights': 1.0 / I,
                'income': incomes[i],
                'nodes0': 0.0,
            })

    product_data = pd.DataFrame(prod_rows)
    agent_data = pd.DataFrame(ag_rows)
    problem = pyblp.IncomeSieveProblem(
        product_formulations=pyblp.Formulation('1 + x'),
        product_data=product_data,
        agent_data=agent_data,
        degree=3,
        basis=basis,
        affordability=affordability,
        income_scale=income_scale,
    )
    if basis == 'chebyshev':
        fit = problem.solve(coefficients=np.array([1.2, -0.15, 0.05]), method='1s')
    else:
        fit = problem.solve(
            increments=np.array([0.8, 0.5, 0.3]),
            optimization=pyblp.Optimization('return'),
            method='1s',
        )
    curv0 = fit.compute_demand_curvature(market_id=0)
    assert curv0.shape == (J, 2)
    np.testing.assert_allclose(curv0[:, 0], np.diag(fit.compute_elasticities(market_id=0)), rtol=1e-12, atol=1e-12)

    jac0 = fit.compute_demand_jacobians(market_id=0)
    hess0 = fit.compute_demand_hessians(market_id=0)
    m0 = fit.problem.products.market_ids.ravel() == 0
    s0 = fit.problem.products.shares[m0].ravel()
    expected_rho0 = s0 * np.einsum('jjj->j', hess0) / (np.diag(jac0) ** 2)
    np.testing.assert_allclose(curv0[:, 1], expected_rho0, rtol=1e-12, atol=1e-12)

    if not affordability:
        fd_eps, fd_rho = _finite_diff_own_derivatives(fit, market_id=0, h_rel=1e-5)
        np.testing.assert_allclose(curv0[:, 0], fd_eps, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(curv0[:, 1], fd_rho, rtol=1e-3, atol=1e-4)

    # Exact monopolist pass-through identity on market T (J=1)
    curv_mono = fit.compute_demand_curvature(market_id=T)
    pt_mono = fit.compute_passthrough(market_id=T)
    np.testing.assert_allclose(pt_mono.item(), 1.0 / (2.0 - curv_mono[0, 1]), rtol=1e-9, atol=1e-9)

    # Alternative prices override
    p0 = fit.problem.products.prices[m0].ravel() * 1.05
    curv_alt = fit.compute_demand_curvature(market_id=0, prices=p0)
    elast_alt = fit.compute_elasticities(market_id=0, prices=p0)
    np.testing.assert_allclose(curv_alt[:, 0], np.diag(elast_alt), rtol=1e-12, atol=1e-12)


def test_pricing_groups_supported():
    df = _make_synthetic_data(n_markets=5, J=5, seed=7)
    df['pricing_ids'] = 'national'
    prob = pyblp.Problem(pyblp.Formulation('1 + I(-log(prices)) + x'), df)
    fit = prob.solve(method='1s')
    curv = fit.compute_demand_curvature()
    assert curv.shape == (len(df), 2)
    shares = fit.problem.products.shares.ravel()
    alpha_pos = fit.beta[1, 0]
    expected_rho = (1.0 / alpha_pos + 1.0 - 2.0 * shares) / (1.0 - shares)
    np.testing.assert_allclose(curv[:, 1], expected_rho, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('power', [0.0, 0.5, 1.0])
def test_boxcox_quantity_demand_curvature(power):
    rng = np.random.default_rng(77)
    T, J = 10, 5
    rows = []
    budgets = []
    for t in range(T + 1):
        Jt = 1 if t == T else J
        prices = rng.uniform(2.0, 7.0, size=Jt)
        b_t = 12.0
        x = rng.normal(size=Jt)
        boxcox_p = np.log(prices) if power == 0 else (prices ** power - 1.0) / power
        delta = -1.5 * boxcox_p + 0.4 * x - 0.8
        e = np.exp(delta)
        choice_shares = e / (1.0 + e.sum())
        quantity_shares = choice_shares * (b_t / prices) ** (1.0 - power)
        for j in range(Jt):
            budgets.append(b_t)
            rows.append({
                'market_ids': t,
                'firm_ids': j,
                'prices': prices[j],
                'x': x[j],
                'shares': quantity_shares[j],
                'demand_instruments0': rng.normal(),
                'demand_instruments1': rng.normal(),
                'demand_instruments2': rng.normal(),
            })

    product_data = pd.DataFrame(rows)
    budget = np.asarray(budgets)
    problem = pyblp.BoxCoxProblem(
        product_formulations=(pyblp.Formulation('1 + prices + x'), pyblp.Formulation('0 + prices')),
        product_data=product_data,
        budget=budget,
        integration=pyblp.Integration('product', 5),
    )
    fit = problem.solve(
        lambda_=power,
        sigma=[[0.25]],
        sigma_bounds=([[0.25]], [[0.25]]),
        optimization=pyblp.Optimization('return'),
        method='1s',
    )
    curv0 = fit.compute_demand_curvature(market_id=0)
    assert curv0.shape == (J, 2)
    np.testing.assert_allclose(curv0[:, 0], np.diag(fit.compute_elasticities(market_id=0)), rtol=1e-12, atol=1e-12)

    jac0 = fit.compute_demand_jacobians(market_id=0)
    hess0 = fit.compute_demand_hessians(market_id=0)
    q0 = fit.compute_shares(market_id=0).ravel()
    expected_rho0 = q0 * np.einsum('jjj->j', hess0) / (np.diag(jac0) ** 2)
    np.testing.assert_allclose(curv0[:, 1], expected_rho0, rtol=1e-12, atol=1e-12)

    # Finite differences of quantity shares on market 0
    m0 = fit.problem.products.market_ids.ravel() == 0
    p0 = fit.problem.products.prices[m0].ravel()
    h_rel = 1e-5
    ds = np.empty(J)
    d2s = np.empty(J)
    for j in range(J):
        h = h_rel * p0[j]
        pp = p0.copy(); pm = p0.copy()
        pp[j] += h; pm[j] -= h
        qp = fit.compute_shares(prices=pp, market_id=0).ravel()[j]
        qm = fit.compute_shares(prices=pm, market_id=0).ravel()[j]
        ds[j] = (qp - qm) / (2 * h)
        d2s[j] = (qp - 2 * q0[j] + qm) / (h * h)
    np.testing.assert_allclose(curv0[:, 0], ds * p0 / q0, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(curv0[:, 1], q0 * d2s / (ds ** 2), rtol=1e-3, atol=1e-4)

    # Exact monopolist pass-through identity on market T (J=1) in quantity space
    curv_mono = fit.compute_demand_curvature(market_id=T)
    pt_mono = fit.compute_passthrough(market_id=T)
    np.testing.assert_allclose(pt_mono.item(), 1.0 / (2.0 - curv_mono[0, 1]), rtol=1e-9, atol=1e-9)

    # Underlying choice_results also supports compute_demand_curvature
    choice_curv = fit.choice_results.compute_demand_curvature(market_id=0)
    assert choice_curv.shape == (J, 2)

    with pytest.raises(ValueError):
        fit.compute_demand_curvature(name='x')
