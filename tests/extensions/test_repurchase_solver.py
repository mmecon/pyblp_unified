"""Exact comparisons with the unified.2 dynamic solvers, using independent caches."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from pyblp import options
from pyblp.markets import _native, bayesian_beliefs as beliefs
from pyblp.markets.dynamic_likelihood import invert_panels
from pyblp.markets.dynamic_panel import solve_holdings_natively
from test_combinations import BELIEFS, dynamic_data


@pytest.fixture(autouse=True)
def configure(monkeypatch):
    monkeypatch.setattr(options, 'verbose', False)
    monkeypatch.setattr(options, 'dynamic_solver_fast_paths', True)
    monkeypatch.setattr(options, 'unified_fast_paths', True)
    yield
    clear()


def clear():
    beliefs.BeliefGrid.value.cache_clear()
    beliefs._grid.cache_clear()


def identical(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            identical(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            identical(x, y)
    elif a is None:
        assert b is None
    else:
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('points,posteriors,nodes', [(10, 2, 1), (10, 5, 5), (21, 7, 9), (50, 11, 15)])
def test_newton_and_transition(points, posteriors, nodes):
    spec = replace(BELIEFS, belief_points=posteriors)
    args = [(-1.5, .4, 0.), (.37, .98, .13), (0., .6, 1.), (-1000., .5, 0.), (.8, 0., 0.)]
    def solve():
        grid = beliefs.BeliefGrid(spec, points, 4., nodes)
        path = np.array([[-7., 4.], [1., 5.], [.25, -.1], [-.3, .25]])
        posterior, rows, slopes = grid.observations(path, True)
        matrices = [(a.data, a.indices, a.indptr) for a in (grid.transition, rows, slopes)]
        # The extreme flow deliberately underflows the logit probability to zero.
        with np.errstate(under='ignore'):
            values = [grid.value(f, d, h, 1e-12, 100) for f, d, h in args]
        return matrices, posterior, values, grid.value(.1, .9, .25, 1e-15, 1)
    with patch.object(options, 'dynamic_solver_fast_paths', False):
        expected = solve()
    clear()
    actual = solve()
    identical(expected, actual)
    assert not actual[-1][-1]


def test_shared_grid_has_private_newton_arrays():
    grid = beliefs.BeliefGrid(BELIEFS, 20, 4., 7)
    def value(f):
        return grid.value(f, .95, .15, 1e-12, 100)
    flows = np.linspace(-1., 1., 20)
    with patch.object(options, 'dynamic_solver_fast_paths', False):
        expected = list(map(value, flows))
    clear()
    with ThreadPoolExecutor(4) as pool:
        actual = list(pool.map(value, flows))
    identical(expected, actual)


@pytest.mark.parametrize('hazard,burn,points,prior', [
    (0., 0, None, .4), (.13, 3, None, .4), (.13, 3, 7, .4), (0., 0, 5, 1.), (1., 0, None, 0.)
])
def test_prepared_projection_and_jacobians(hazard, burn, points, prior):
    p, truth, beta = dynamic_data('repurchase', beliefs=replace(BELIEFS, prior=prior), extra=dict(
        exit_hazard=hazard, burn_in_periods=burn, flow_grid_points=points))
    def build():
        return next(iter(p._build_panels([[.3]], None, beta).values()))
    panel = build()
    delta = truth[panel.structure.product_indices]
    path = panel.compute_inclusive_values(delta)[1]
    with patch.object(options, 'dynamic_solver_fast_paths', False):
        expected = panel.solve_inclusive_values(delta)
        detailed = panel.compute_shares(delta, keep_details=True)
        reference = []
        for types in (None, np.array([2, 0]), np.array([1])):
            x = path if types is None else path[:, types]
            updated = panel.update_inclusive_values(delta, x, types)
            reference.append(panel.compute_inclusive_value_jacobian(delta, x, updated, types))
    clear()
    panel = build()
    project = beliefs.prepare_inclusive(panel, delta)
    assert project is not None
    for types, target in zip((None, np.array([2, 0]), np.array([1])), reference):
        x = path if types is None else path[:, types]
        updated = panel.update_inclusive_values(delta, x, types)
        identical(target, panel.compute_inclusive_value_jacobian(delta, x, updated, types, project))
    identical(expected, panel.solve_inclusive_values(delta))
    identical(detailed, panel.compute_shares(delta, keep_details=True))
    with patch.object(options, 'belief_cache_bytes', 1):
        assert beliefs.prepare_inclusive(panel, delta) is None
        identical(expected, panel.solve_inclusive_values(delta))


def test_nonconvergence_diagnostics():
    p, truth, beta = dynamic_data('repurchase', beliefs=BELIEFS)
    def solve():
        clear()
        panel = next(iter(p._build_panels([[.3]], None, beta).values()))
        delta = truth[panel.structure.product_indices]
        with patch.object(panel.settings, 'bellman_max_iterations', 1):
            result = panel.solve_inclusive_values(delta)
        return result, panel.bellman_failures, panel.bellman_iterations, panel.bellman_failed_types
    with patch.object(options, 'dynamic_solver_fast_paths', False):
        reference = solve()
    assert not reference[0][1]
    identical(reference, solve())


def test_dense_repurchase_inversion_with_buyers_and_supply():
    p, truth, beta = dynamic_data('repurchase', beliefs=BELIEFS, supply=True, extra=dict(
        costs_type='linear', allow_linear_costs=True, exit_hazard=.2, burn_in_periods=2))
    p._initialize_price_derivatives()
    args = (p, np.array([[.3]]), np.empty((1, 0)), np.asarray(beta)[:, None], truth[:, None],
            p._coerce_optional_delta_iteration(None), (1e-300, np.inf))
    clear()
    with patch.object(options, 'dynamic_solver_fast_paths', False):
        reference = invert_panels(*args, buyers=True)
    clear()
    actual = invert_panels(*args, buyers=True)
    assert reference is not None
    identical(reference, actual)


@pytest.mark.parametrize('hazard', [0., .12])
@pytest.mark.parametrize('slopes', [False, True])
def test_native_partition_equivalence(hazard, slopes):
    if _native.get_library() is None:
        pytest.skip('Native compiler unavailable.')
    rng = np.random.default_rng(815)
    C, F, S = 4, 18, 10
    grid = np.tile(np.linspace(-6., 4., S), (C, 1))
    flows = rng.uniform(-2., 1., (C, F))
    flows[:, 0] = 0.
    initial = np.logaddexp(grid[:, None, :], flows[:, :, None] / .6)
    transitions = rng.random((C, S, S))
    transitions /= transitions.sum(2, keepdims=True)
    from types import SimpleNamespace
    settings = SimpleNamespace(exit_hazard=hazard, discount_factor=.4, bellman_tol=1e-12, bellman_max_iterations=80)
    args = grid, flows, transitions, initial, settings, slopes, 4
    with patch.object(options, 'dynamic_solver_fast_paths', False):
        reference = solve_holdings_natively(*args)
    with patch.object(options, 'dynamic_threads', None):
        identical(reference, solve_holdings_natively(*args))
    with patch.object(options, 'dynamic_threads', 4):
        identical(reference, solve_holdings_natively(*args))
