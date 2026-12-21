"""Regression tests for fixed market design reuse and exact first-choice survey acceleration."""
from unittest.mock import patch

import numpy as np
import pytest

import pyblp
from pyblp import options
from pyblp.markets import _rust
from pyblp.markets.market import _firm_pattern
from pyblp.markets.tangents import FirstChoiceTangents


@pytest.fixture(autouse=True)
def configure(monkeypatch):
    monkeypatch.setattr(options, 'verbose', False)
    monkeypatch.setattr(options, 'static_solver_fast_paths', True)
    monkeypatch.setattr(options, 'unified_fast_paths', True)


def test_native_categories_and_nonseparable_fallback():
    mask = np.arange(84) % 4 == 2
    values = np.outer(np.arange(90, dtype=float), mask)
    for a in (values, values * 0, np.asfortranarray(values), values[::-1]):
        with patch.object(_rust, 'supports', lambda x: False):
            expected = FirstChoiceTangents.find_category(a)
        result = FirstChoiceTangents.find_category(a)
        for actual, ref in zip(result, expected):
            np.testing.assert_array_equal(actual, ref)
    for change in (np.nan, np.inf, np.nextafter(89., np.inf)):
        amended = values.copy()
        amended[-1, -2] = change
        assert FirstChoiceTangents.find_category(amended) is None
    if _rust.supports(values):
        weights = np.ones_like(values)
        assert _rust.classify_agent_weights(weights) is True
        weights[0] = 2.
        assert _rust.classify_agent_weights(weights) is False
        weights[0, 0] = 3.
        assert _rust.classify_agent_weights(weights) is None
        weights[0] = np.inf
        assert _rust.classify_agent_weights(weights) is None


def test_firm_pattern_preserves_interleaved_products():
    firms = ('c', 'b', 'c', 'a', 'b', 'd', 'a')
    rows, groups, indices, indptr = _firm_pattern(firms)
    np.testing.assert_array_equal(groups[:, None] == groups, np.equal.outer(firms, firms))
    for k, selected in enumerate(rows):
        np.testing.assert_array_equal(selected, np.flatnonzero(groups == k))
        np.testing.assert_array_equal(selected, indices[indptr[k]:indptr[k+1]])


@pytest.mark.parametrize('chunks', [1, 2])
def test_gmm_with_first_choice_moments(chunks):
    rng = np.random.default_rng(42)
    T, J, I = 4, 37, 145
    n = T * J
    z = rng.normal(size=(n, 3))
    products = dict(
        market_ids=np.repeat(np.arange(T), J), firm_ids=np.tile(np.arange(J) % 6, T),
        x=rng.normal(size=n), prices=np.exp(.1*z[:, 0] + .1*rng.normal(size=n)),
        shares=rng.uniform(.002, .008, n), demand_instruments=z,
        supply_instruments=rng.normal(size=(n, 2))
    )
    agents = dict(market_ids=np.repeat(np.arange(T), I), nodes=rng.normal(size=(T*I, 2)),
                  weights=np.full(T*I, 1/I))
    forms = tuple(map(pyblp.Formulation, ('1+x+prices', '0+x+prices', '1+x')))
    problem = pyblp.Problem(forms, products, agent_data=agents)
    dataset = pyblp.MicroDataset('survey', 4000, lambda t, p, a: np.ones((a.size, p.size+1)))
    def moment(j):
        def compute(t, p, a):
            return np.outer(a.nodes[:, 0], np.r_[False, np.arange(p.size) % 3 == j])
        label = f'category {j}'
        return pyblp.MicroMoment(label, .02, pyblp.MicroPart(label, dataset, compute))
    moments = [moment(0), moment(1), moment(2)]
    def evaluate(enabled):
        path = []
        def check(theta, bounds, objective_function, iteration_callback, **kw):
            for d in (0., .003, -.001):
                obj, gradient, _ = objective_function(theta+d)
                path.append((np.asarray(obj).copy(), gradient.copy()))
                iteration_callback()
            return theta, True
        with patch.object(options, 'static_solver_fast_paths', enabled), patch.object(
                options, 'micro_computation_chunks', chunks):
            fitted = problem.solve(
                sigma=np.diag([.18, .07]), beta=[np.nan, np.nan, -2.], method='1s',
                micro_moments=moments, optimization=pyblp.Optimization(check), check_optimality='gradient'
            )
        assert path and fitted.converged
        return path, fitted
    path1, old = evaluate(False)
    path2, new = evaluate(True)
    assert len(path1) == len(path2)
    for (q0, g0), (q1, g1) in zip(path1, path2):
        np.testing.assert_array_equal(q0, q1)
        np.testing.assert_array_equal(g0, g1)
    for name in ('objective', 'gradient', 'delta', 'tilde_costs', 'micro', 'micro_values',
                 'parameter_covariances', 'micro_covariances', 'xi_by_theta_jacobian', 'omega_by_theta_jacobian'):
        np.testing.assert_array_equal(getattr(old, name), getattr(new, name), err_msg=name)
