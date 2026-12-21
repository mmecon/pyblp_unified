"""Change-of-variables terms for full likelihood with dynamic demand and period-by-period pricing."""
from copy import copy
from typing import NamedTuple

import numpy as np

from .bayesian_beliefs import one_time_values
from . import bayesian_beliefs
from .dynamic_panel import compute_capital_delta, single_threaded_blas
from .. import exceptions, options


class PanelInversion(NamedTuple):
    delta: np.ndarray
    demand_jacobian: float
    costs: np.ndarray | None
    supply_jacobian: float
    buyer_mass: dict


def _jacobian(center, function):
    """Differentiate the full panel mapping, allowing all subsequent periods to respond."""
    jac = np.empty((center.size, center.size))
    for j, step in enumerate(np.cbrt(np.finfo(float).eps) * np.maximum(1., np.abs(center))):
        jac[:, j] = (function(j, step) - function(j, -step)) / (2 * step)
    return jac


def _outcomes(panel, delta, prices, inputs, supply, buyers=False):
    if panel.settings.model == 'repurchase':
        reuse = bayesian_beliefs.accelerated() and getattr(panel.settings, 'beliefs', None) is not None
        path, converged, _, outputs = panel.solve_inclusive_values(
            delta, keep_details=buyers and reuse, price_factors=supply and reuse
        )
        if not converged:
            raise exceptions.DeltaConvergenceError()
        if not reuse:
            outputs = panel.compute_repurchase_shares(delta, path, keep_details=buyers, price_factors=supply)
        shares, _, _, details = outputs
        if supply and not details['price_responses_converged']:
            raise exceptions.DynamicPriceDerivativesError()
        weights = details.get('buying')
    else:
        shares, details = panel.compute_one_time_shares(delta, keep_details=buyers, price_factors=supply)
        weights = details['potential_buyers'] * (1 - details['waiting_probabilities']) if buyers else None
    if panel.bellman_failures:
        raise exceptions.BellmanConvergenceError()
    costs = _costs(panel, inputs, prices, shares, details['price_factors']) if supply else None
    return costs, weights


def _costs(panel, inputs, prices, shares, factors):
    costs = prices.copy()
    starts = panel.structure.starts
    for t, block in enumerate(factors):
        rows = slice(starts[t], starts[t + 1] if t + 1 < len(starts) else None)
        capital_delta = compute_capital_delta(block, inputs.firm_codes[t], inputs.ownership[t])
        costs[rows] -= np.linalg.solve(capital_delta, shares[rows])
    return costs


def _counterfactual(problem, panel, inputs, sigma, pi, beta, center, prices, j, change):
    """Change one price, or one per period with the incoming history fixed, holding xi fixed."""
    index = np.atleast_1d(j)
    period = panel.structure.period_index[index]
    product = problem.products[panel.structure.product_indices[index]]
    override = {'prices': product.prices + np.asarray(change).reshape(-1, 1)}
    random = np.stack([inputs.compute_random_coefficients(t, sigma, pi) for t in period], axis=1)
    counterfactual = copy(panel)
    counterfactual.mu = panel.mu.copy()
    counterfactual.price_derivatives = panel.price_derivatives.copy()
    counterfactual.price_derivatives[index] = 0.
    if panel.purchase is not None:
        counterfactual.purchase = panel.purchase.copy()
    delta = center.copy()
    for linear, columns, purchase_mask in [(True, problem._X1_formulations, inputs.purchase_X1_index),
                                            (False, problem._X2_formulations, inputs.purchase_X2_index)]:
        for k, column in enumerate(columns):
            if 'prices' not in column.names:
                continue
            coefficient = beta[k, 0] if linear else random[k]
            difference = np.asarray(column.evaluate(product, override) - column.evaluate(product)).reshape(-1, 1)
            movement = difference * coefficient
            if linear:
                delta[index] += movement.ravel()
            else:
                counterfactual.mu[index] += movement
            if counterfactual.purchase is not None and purchase_mask[k]:
                counterfactual.purchase[index] += movement
            slope = column.evaluate_derivative('prices', product, override)
            counterfactual.price_derivatives[index] += np.asarray(slope).reshape(-1, 1) * coefficient
    new_prices = prices.copy()
    new_prices[index] += change
    return counterfactual, delta, new_prices


def _period_logdet(panel, inputs, history, point, perturb, supply):
    """Log absolute determinant of a causal panel map, using the original central differences.

    Fixing the incoming history makes the diagonal blocks independent. Perturb column k in
    every period with at least k+1 products. Batch the expectation operators across a bounded
    number of perturbations, preserving the original step even at interpolation knots.
    """
    starts = panel.structure.starts
    sizes = np.diff(np.r_[starts, point.size])
    blocks = [np.empty((size, size)) for size in sizes]
    steps = np.cbrt(np.finfo(float).eps) * np.maximum(1., np.abs(point))
    path, potential = history
    # Limit temporary utilities and sparse interpolation weights, including both signs.
    work = max(panel.mu.size, path.size * panel.settings.quadrature_nodes * 8)
    width = max(1, min(32, 250_000 // work))
    for first in range(0, sizes.max(), width):
        cases = []
        columns = range(first, min(first + width, sizes.max()))
        for k in columns:
            indices = starts[sizes > k] + k
            for sign in (1, -1):
                moved, delta, prices = perturb(indices, sign * steps[indices])
                utilities, w = moved.compute_inclusive_values(delta)
                cases.append((moved, utilities, w, prices))
        paths = np.hstack([case[2] for case in cases])
        if panel.settings.discount_factor:
            expected, details = one_time_values(panel, paths, supply, np.tile(path, (1, len(cases))))
            if panel.bellman_failures:
                raise exceptions.BellmanConvergenceError()
        else:
            expected, details = np.zeros_like(paths), {}
        values = []
        for i, (moved, utilities, w, prices) in enumerate(cases):
            types = slice(i * panel.I, (i + 1) * panel.I)
            extra = {}
            if 'belief_slopes' in details:
                extra['belief_slopes'] = details['belief_slopes'][:, types]
            shares, info = moved._one_time_outcomes(utilities, w, expected[:, types], extra, False, supply, potential)
            values.append(_costs(moved, inputs, prices, shares, info['price_factors']) if supply else shares)
        for k, hi, lo in zip(columns, values[::2], values[1::2]):
            difference = hi - lo
            for t in np.flatnonzero(sizes > k):
                start = starts[t]
                blocks[t][:, k] = difference[start:start + sizes[t]] / (2 * steps[start + k])
    total = 0.
    orientation = 1.
    for block in blocks:
        sign, logdet = np.linalg.slogdet(block)
        if sign == 0 or not np.isfinite(logdet):
            return 0, -np.inf
        orientation *= sign
        total += logdet
    return orientation, total


def invert_panels(problem, sigma, pi, beta, start_delta, iteration, shares_bounds, buyers=False):
    """Invert observed shares, recover Bertrand costs if specified, and evaluate both panel determinants."""
    delta = np.empty((problem.N, 1))
    supply = problem.K3 > 0
    costs = np.empty_like(delta) if supply else None
    demand_jacobian = supply_jacobian = 0.
    buyer_mass = {}
    with single_threaded_blas():
        for key, panel in problem._build_panels(sigma, pi, beta).items():
            inputs = problem._dynamic_inputs[key]
            indices = panel.structure.product_indices
            fitted, clipped, stats, _, errors = panel.solve(start_delta[indices], iteration, shares_bounds)
            if errors or not stats.converged or clipped.any() or not np.isfinite(fitted).all():
                return None
            delta[indices] = fitted
            center = fitted.ravel()

            # A fixed regime filter uses only current and earlier observations. A fitted
            # transition or a repurchase problem can couple all dates, so use the full map.
            history = None
            if (options.unified_fast_paths and panel.settings.model == 'one-time'
                    and getattr(panel.settings, 'beliefs', None) is not None and panel.structure.T > 1):
                _, details = panel.compute_one_time_shares(center, keep_details=True)
                history = details['inclusive_values'], details['potential_buyers']

            def shift_delta(j, step):
                moved = center.copy()
                moved[j] += step
                return panel, moved, None

            if history is None:
                def shares(j, step):
                    return panel.compute_shares(shift_delta(j, step)[1])[0]
                sign, logdet = np.linalg.slogdet(_jacobian(center, shares))
            else:
                sign, logdet = _period_logdet(panel, inputs, history, center, shift_delta, False)
            if panel.bellman_failures or sign == 0 or not np.isfinite(logdet):
                return None
            demand_jacobian -= logdet
            if supply or buyers:
                prices = problem.products.prices[indices, 0]
                panel_costs, weights = _outcomes(panel, center, prices, inputs, supply, buyers)
                if buyers:
                    buyer_mass.update(zip(panel.structure.market_ids, weights))
                if supply:
                    costs[indices, 0] = panel_costs
                    def change_prices(j, step):
                        return _counterfactual(problem, panel, inputs, sigma, pi, beta, center, prices, j, step)

                    if history is None:
                        def cost_map(j, step):
                            moved, new_delta, new_prices = change_prices(j, step)
                            return _outcomes(moved, new_delta, new_prices, inputs, True)[0]
                        sign, logdet = np.linalg.slogdet(_jacobian(prices, cost_map))
                    else:
                        sign, logdet = _period_logdet(panel, inputs, history, prices, change_prices, True)
                    if sign == 0 or not np.isfinite(logdet):
                        return None
                    supply_jacobian += logdet
    return PanelInversion(delta, demand_jacobian, costs, supply_jacobian, buyer_mass)
