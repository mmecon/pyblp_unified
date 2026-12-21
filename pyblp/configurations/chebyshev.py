"""Cubic Chebyshev sieve and a monotonicity-constrained optimizer."""

import numpy as np
import scipy.optimize

from .income import IncomeSieve
from ..utilities.basics import Array, output


class ChebyshevIncome(IncomeSieve):
    """Use the first three Chebyshev polynomials, centered at the lower endpoint."""

    name = 'Chebyshev'
    coefficient_prefix = 'chebyshev_coefficient'

    def _index_basis(self, index: Array, order: int) -> Array:
        t = 2 * index - 1
        if order == 0:
            return np.stack([t + 1, 2 * (t**2 - 1), (t + 1) * (2 * t - 1)**2], axis=-1)
        if order == 1:
            return 2 * _slope_basis(t)
        return np.stack([np.zeros_like(t), np.full_like(t, 16), 96 * t], axis=-1)


def _slope_basis(t: Array) -> Array:
    """Differentiate the Chebyshev basis on [-1, 1]."""
    return np.stack([np.ones_like(t), 4 * t, 12 * t**2 - 3], axis=-1)


def chebyshev_slope_constraints(coefficients: Array) -> Array:
    """Return slope-basis rows at the endpoints and the interior minimum, when present."""
    _, c2, c3 = coefficients
    # Outside the convex interior case, the midpoint constraint follows from the two endpoint constraints.
    interior = -c2 / (6 * c3) if c3 > 0 and abs(c2) < 6 * c3 else 0
    return _slope_basis(np.array([-1, 1, interior]))


def optimize_monotone_chebyshev(initial, bounds, objective_function, iteration_callback):
    """Use SLSQP with analytic GMM gradients and monotonicity over the entire index interval."""
    _, _, progress = objective_function(initial)
    intercept = progress.sigma_labels[0]
    indices = np.array([
        progress.theta_labels.index(f'{intercept} x {label}') for label in progress.pi_labels[1:]
    ])
    scale = np.ones_like(initial)
    scale[indices] = np.sqrt(max(1, np.abs(initial[indices]).max()))

    def objective(values):
        value, gradient, _ = objective_function(values * scale)
        return value, gradient * scale

    def constraints(values):
        coefficients = values[indices]
        return chebyshev_slope_constraints(coefficients) @ coefficients

    def constraint_jacobian(values):
        jacobian = np.zeros((3, values.size))
        jacobian[:, indices] = chebyshev_slope_constraints(values[indices])
        return jacobian

    def callback(_):
        iteration_callback()

    rescaled_bounds = [(lo / factor, hi / factor) for (lo, hi), factor in zip(bounds, scale)]
    result = scipy.optimize.minimize(
        objective, initial / scale, method='SLSQP', jac=True, bounds=rescaled_bounds, callback=callback,
        constraints={'type': 'ineq', 'fun': constraints, 'jac': constraint_jacobian},
        options={'ftol': 1e-10, 'maxiter': 400},
    )
    minimum_slope = constraints(result.x).min() * scale[indices[0]]
    output(f"Chebyshev SLSQP status: {result.message} Minimum slope on [-1, 1]: {minimum_slope:.3e}.")
    if not np.isfinite(result.fun) or not np.isfinite(minimum_slope) or minimum_slope < -1e-8:
        return initial, False
    return result.x * scale, bool(result.success)
