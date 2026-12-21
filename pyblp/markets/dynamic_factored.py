"""Implicit derivatives of mean utilities with repeat purchases from factorized Bellman equations.

DynamicPanel.differentiate computes the Jacobian of mean utilities as -F_delta^-1 F_theta with GMRES, where each
product with F_delta is a central difference of the share map along a direction in mean utilities and inclusive values
(two evaluations of implied inclusive values and two of shares, each of which solves the Bellman equations of all
holdings). Here, the model is instead linearized once at the solution (developed in tests/try_warm_and_factored.py of
the prototype copy, and ported with the same computations):

    1. The grids, transition matrices, and quadrature weights at the observed inclusive values are functions of the
       path of inclusive values x, through five numbers per type: the intercept, slope, and standard deviation of the
       AR(1) fit of beliefs, and the lower bound and step of the grid. Their derivatives with respect to these, and the
       derivatives of these with respect to each period's inclusive values, are in closed form.
    2. Value functions solve V = log(exp(g) + exp(f + beta P V)). Each holding's matrix I - beta K P (K are
       probabilities of keeping the holding) is factorized once, and solved against the derivative of the Bellman
       operator with respect to the holding's flow utility and to each of the five numbers at fixed V.
    3. Expected values, choice values, and implied inclusive values then have derivatives in closed form, and the
       consistency of inclusive values (x = G(delta, x)) is imposed with one T x T solve per type.
    4. Products with F_delta propagate a direction in mean utilities through implied inclusive values, purchase
       probabilities, and the recursion of holdings, without solving any Bellman equation.

GMRES then solves for each column as before, with a tighter tolerance (FACTORED_GMRES_TOL) and the same preconditioner.
In tests of a first version, one evaluation replaced 251 solves of all Bellman equations on a 12-period panel with 20
types (13.4 s to 0.17 s for the demand Jacobian), and agreed with fully converged central differences of GMM objectives
to about 6e-6 (gradient) and 4e-6 (Jacobian columns of xi) on four larger panels, and to 2e-7 in the quality-sigma
column of the small test data, where the GMRES-based derivative was off by 1e-4. Derivatives of inclusive values agreed
with the national supply side's regression test (omega Jacobian to 8e-6).

That version took the derivatives in 1 with central differences with a step of 1e-6, whose rounding errors (which grow
as the step shrinks) moved gradients of the BLP example by 2e-5 to 7e-5 between solves of the same equations
(tests/diagnose_fd_step.py), and solved for each column to a relative residual of 1e-6, which moved them by up to 1e-5.
With the closed forms and 1e-8, gradients at six different solves of the same equations agree to 1e-10 up to the error
of GMRES (2e-7), and central differences of the objective agree with them to 2.5e-8 (tests/diagnose_referee.py).

The derivatives in 1 are those of the branches of the code at the solution (the AR(1) fit with the caps of
compute_caps, and grids and interpolation weights between the points where their formulas change). If value functions
were solved with another cap (after a failure, see BELLMAN_CHECK_TOL), or if they do not solve the Bellman equations
with these operators, the linearization does not apply, and FactoredDerivativeError is raised so that the GMRES-based
derivative is used instead.
"""

from typing import Any, List, Optional, Tuple

import numpy as np
import scipy.sparse.linalg
import scipy.special

from . import _native
from .. import options
from ..utilities.basics import Array


# relative tolerance of GMRES for the Jacobian of mean utilities with factored products: they are not finite differences
#   (so are accurate to about rounding), and each costs little, so this is tighter than that of the generic
#   branch (IMPLICIT_GMRES_TOL). At 1e-6, gradients of the BLP example had errors of up to 1e-5, and the last
#   digits of columns depended on the column that GMRES started from.
FACTORED_GMRES_TOL = 1e-8

# types' five numbers that grids, transition matrices, and quadrature weights depend on, in this order
INTERCEPT, SLOPE, SD, LOWER, STEP = range(5)

# the linearization requires inclusive values consistent with value functions to this tolerance, and value functions
#   that solve the Bellman equations with the derived operators to this tolerance
FACTORED_PATH_TOL = 2e-10
FACTORED_BELLMAN_TOL = 1e-10


class FactoredDerivativeError(Exception):
    """The factored derivative does not apply at this solution."""


def differentiate_beliefs(
        path: Array, settings: Any, joint: Any) -> Tuple[Tuple[Array, Array, Array], Array, Array, Array]:
    """Differentiate the AR(1) fit of beliefs and the grids of inclusive values (fit_ar1 and build_grids) with respect
    to the T x I inclusive values. Return the AR(1) parameters, the I x 5 x T derivatives of each type's numbers
    (intercept, slope, standard deviation, lower bound, step) with respect to each period's inclusive values, the
    caps, and the derivatives of caps with respect to slopes.
    """
    from .dynamic_panel import CAP_TRANSITION, MIN_INNOVATION_SD
    T, I = path.shape
    n = max(T - 1, 1)
    beliefs = joint.fit_ar1(path, settings.ar1_slope_bound)
    gamma0, gamma1, sd = beliefs

    # the AR(1) fit (the derivatives of the sum of squared residuals with respect to the intercept and slope are zero)
    x, y = path[:-1], path[1:]
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    x_deviations, y_deviations = x - x_mean, y - y_mean
    sxx = (x_deviations**2).sum(axis=0)
    degenerate = sxx <= 1e-14 * np.maximum(1, (x**2).sum(axis=0))
    residuals = y - gamma0 - gamma1 * x
    first, last = np.zeros((T, I)), np.zeros((T, I))
    first[:-1] = 1
    last[1:] = 1
    sxx_slopes, sxy_slopes, sum_slopes = np.zeros((T, I)), np.zeros((T, I)), np.zeros((T, I))
    sxx_slopes[:-1] = 2 * x_deviations
    sxy_slopes[:-1] = y_deviations
    sxy_slopes[1:] += x_deviations
    sum_slopes[1:] += residuals
    sum_slopes[:-1] -= gamma1 * residuals
    gamma1_slopes = np.where(
        degenerate, 0, (sxy_slopes - gamma1 * sxx_slopes) / np.where(degenerate, 1, sxx)
    )
    if settings.ar1_slope_bound is not None:
        gamma1_slopes[:, np.abs(gamma1) >= settings.ar1_slope_bound] = 0.
    gamma0_slopes = last / n - gamma1_slopes * x_mean - gamma1 * first / n
    degrees = max(T - 3, 1)
    sd_slopes = np.where(sd > MIN_INNOVATION_SD, sum_slopes / (degrees * sd), 0)

    # the grids
    c, extension = settings.grid_sds, settings.grid_extension
    columns = np.arange(I)
    low, high = path.argmin(axis=0), path.argmax(axis=0)
    minimum, maximum = path[low, columns], path[high, columns]
    minimum_slopes, maximum_slopes = np.zeros((T, I)), np.zeros((T, I))
    minimum_slopes[low, columns] = 1
    maximum_slopes[high, columns] = 1

    def smaller(a: Array, a_slopes: Array, b: Array, b_slopes: Array) -> Tuple[Array, Array]:
        """Smaller of two numbers and its derivatives."""
        return np.minimum(a, b), np.where(a <= b, a_slopes, b_slopes)

    def larger(a: Array, a_slopes: Array, b: Array, b_slopes: Array) -> Tuple[Array, Array]:
        """Larger of two numbers and its derivatives."""
        return np.maximum(a, b), np.where(a >= b, a_slopes, b_slopes)

    at_minimum = gamma0 + gamma1 * minimum
    at_maximum = gamma0 + gamma1 * maximum
    at_minimum_slopes = gamma0_slopes + gamma1_slopes * minimum + gamma1 * minimum_slopes
    at_maximum_slopes = gamma0_slopes + gamma1_slopes * maximum + gamma1 * maximum_slopes
    image_minimum, image_minimum_slopes = smaller(at_minimum, at_minimum_slopes, at_maximum, at_maximum_slopes)
    image_maximum, image_maximum_slopes = larger(at_minimum, at_minimum_slopes, at_maximum, at_maximum_slopes)
    lower, lower_slopes = smaller(minimum, minimum_slopes, image_minimum, image_minimum_slopes)
    upper, upper_slopes = larger(maximum, maximum_slopes, image_maximum, image_maximum_slopes)
    lower, lower_slopes = lower - c * sd, lower_slopes - c * sd_slopes
    upper, upper_slopes = upper + c * sd, upper_slopes + c * sd_slopes
    span, span_slopes = larger(maximum - minimum, maximum_slopes - minimum_slopes, sd, sd_slopes)
    lower_cap, lower_cap_slopes = minimum - extension * span, minimum_slopes - extension * span_slopes
    upper_cap, upper_cap_slopes = maximum + extension * span, maximum_slopes + extension * span_slopes
    stationary = np.abs(gamma1) < 1
    with np.errstate(all='ignore'):
        mean = gamma0 / (1 - gamma1)
        mean_slopes = (gamma0_slopes + mean * gamma1_slopes) / (1 - gamma1)
        stationary_sd = sd / np.sqrt(1 - gamma1**2)
        stationary_sd_slopes = (
            sd_slopes / np.sqrt(1 - gamma1**2) + stationary_sd * gamma1 * gamma1_slopes / (1 - gamma1**2)
        )
    inner, inner_slopes = larger(
        mean - c * stationary_sd, mean_slopes - c * stationary_sd_slopes, lower_cap, lower_cap_slopes
    )
    outer, outer_slopes = smaller(
        mean + c * stationary_sd, mean_slopes + c * stationary_sd_slopes, upper_cap, upper_cap_slopes
    )
    stationary_lower = smaller(lower, lower_slopes, inner, inner_slopes)
    other_lower = smaller(lower, lower_slopes, lower_cap, lower_cap_slopes)
    stationary_upper = larger(upper, upper_slopes, outer, outer_slopes)
    other_upper = larger(upper, upper_slopes, upper_cap, upper_cap_slopes)
    lower_slopes = np.where(stationary, stationary_lower[1], other_lower[1])
    upper_slopes = np.where(stationary, stationary_upper[1], other_upper[1])
    S = settings.grid_points
    number_slopes = np.stack([
        gamma0_slopes, gamma1_slopes, sd_slopes, lower_slopes, (upper_slopes - lower_slopes) / (S - 1)
    ]).transpose(2, 0, 1)

    # the caps (see compute_caps) move with slopes only in the transition
    cap = joint.compute_caps(gamma1, settings)
    product = settings.discount_factor * gamma1
    with np.errstate(all='ignore'):
        cap_slopes = -(S - 1) * CAP_TRANSITION * settings.discount_factor / (product - 1 + CAP_TRANSITION)**2
    cap_slopes = np.where((product <= 1 - CAP_TRANSITION) | (product >= 1), 0, cap_slopes)
    return beliefs, number_slopes, cap, cap_slopes


class FactoredGradient(object):
    """Linearization of repeat-purchase shares and inclusive values around a solution of a DynamicPanel."""

    def __init__(self, panel: Any, delta: Array, path: Array) -> None:
        """Linearize at mean utilities delta and their consistent inclusive values (path). Value functions are
        solved at the solution by computing shares there, which leaves them in panel._warm.
        """
        from .dynamic_joint import JointMap
        settings = panel.settings
        if settings.model != 'repurchase' or settings.discount_factor == 0 or settings.flow_grid_points is not None:
            raise FactoredDerivativeError("The factored derivative requires repeat purchases and exact flows.")
        self.beta = beta = settings.discount_factor
        self.structure = structure = panel.structure
        self.delta = delta
        failures = panel.bellman_failures
        with np.errstate(all='ignore'):
            shares, implied, self.sensitivities, details = panel.compute_repurchase_shares(
                delta, path, keep_details=True
            )
        if panel.bellman_failures > failures or panel._warm is None or panel._warm[3] is not None:
            panel.bellman_failures = failures
            raise FactoredDerivativeError("Value functions could not be solved at the solution.")
        if not np.isfinite(implied).all() or np.abs(implied - path).max() > FACTORED_PATH_TOL:
            raise FactoredDerivativeError("Inclusive values are not consistent with value functions.")
        values, lower, step, _, _ = panel._warm
        I, H, S = values.shape
        T = path.shape[0]
        self.holdings = details['holdings']
        self.sales = shares * structure.market_sizes[structure.period_index]
        self.ends = np.r_[structure.starts[1:], delta.size]
        self.probabilities = np.exp(details['choice_values'] - implied[structure.period_index])
        self.flow = np.c_[np.zeros(I), (delta[:, None] + panel.mu - panel.purchase).T]

        # grids, transitions, and quadrature weights, and the derivatives of their five numbers per type with respect to
        #   each period's inclusive values (types only depend on their own inclusive values)
        self.joint = JointMap(panel)
        grid, transitions, observation = self.compute_operators(path)
        if not (np.allclose(lower, grid[:, 0], atol=1e-12, rtol=0) and
                np.allclose(step, grid[:, 1] - grid[:, 0], atol=1e-12, rtol=0)):
            raise FactoredDerivativeError("Value functions are on different grids.")
        beliefs, number_slopes, cap, cap_slopes = differentiate_beliefs(path, settings, self.joint)
        self.number_slopes = number_slopes

        # value functions must solve the Bellman equations with these operators (not, for example, with the cap of a
        #   failed solve's retry)
        keep_values = self.flow[:, :, None] + beta * (values @ transitions.transpose(0, 2, 1))
        residual = values - np.logaddexp(grid[:, None, :], keep_values)
        if not np.isfinite(residual).all() or np.abs(residual).max() > FACTORED_BELLMAN_TOL:
            raise FactoredDerivativeError("Value functions do not solve the Bellman equations with these operators.")

        # derivatives of value functions with respect to flow utilities and the five numbers, with one factorization of
        #   each holding's Bellman Jacobian, and of expected values at the observed inclusive values with respect to
        #   flow utilities, the five numbers, and the period's own inclusive value (which moves the points at which
        #   expected values are evaluated)
        keep = scipy.special.expit(keep_values - grid[:, None, :])
        expected = values @ observation.transpose(0, 2, 1)
        nodes, node_weights = settings.nodes, settings.node_weights
        gamma0, gamma1, sd = beliefs
        location = np.arange(S)
        points = gamma0[:, None, None] + gamma1[:, None, None] * grid[:, :, None] + sd[:, None, None] * nodes
        bellman_slopes = self.differentiate_weights(
            points, lower, step, cap, np.arange(I)[:, None, None] * S * S + location[None, :, None] * S, node_weights,
            nodes, (I, S, S)
        )
        points = (gamma0 + gamma1 * path).T[:, :, None] + sd[:, None, None] * nodes
        observed_slopes = self.differentiate_weights(
            points, lower, step, cap, self.joint.row_offsets, node_weights, nodes, (I, T, S)
        )
        self.expected_flow_slopes = np.empty_like(expected)
        self.expected_slopes = np.empty((I, 5, H, T))
        self.expected_direct_slopes = np.empty_like(expected)
        native = bool(getattr(panel, 'native', False)) and _native.get_library() is not None
        identity = np.eye(S)
        for i in range(I):
            k = keep[i]
            number_right = self.combine_weight_slopes(
                values[i], [m[i] for m in bellman_slopes], gamma1[i], step[i], grid[i], cap_slopes[i], location
            )
            right = beta * k * number_right
            right[LOWER] += 1 - k
            right[STEP] += (1 - k) * location
            right = np.ascontiguousarray(np.concatenate([k[None], right]).transpose(1, 2, 0))
            if native:
                value_slopes = _native.solve_directions(transitions[i], k, right, beta)
            else:
                value_slopes = np.linalg.solve(identity - beta * k[:, :, None] * transitions[i], right)
            if not np.isfinite(value_slopes).all():
                raise FactoredDerivativeError("A Bellman Jacobian could not be factorized.")
            self.expected_flow_slopes[i] = value_slopes[:, :, 0] @ observation[i].T
            observed_number = self.combine_weight_slopes(
                values[i], [m[i] for m in observed_slopes], gamma1[i], step[i], path[:, i], cap_slopes[i]
            )
            self.expected_slopes[i] = (
                value_slopes[:, :, 1:].transpose(2, 0, 1) @ observation[i].T + observed_number
            )
            # the points at which expected values are evaluated move with the period's own inclusive value
            self.expected_direct_slopes[i] = gamma1[i] / step[i] * (values[i] @ observed_slopes[0][i].T)

        # the T x T Jacobians of implied inclusive values with respect to inclusive values, for the consistency of
        #   inclusive values, and probabilities of buying in each period given each holding
        self.own_rows = 1 + np.arange(delta.size)
        self.own_flow_slopes = self.expected_flow_slopes[:, self.own_rows, structure.period_index].T
        own_slopes = self.expected_slopes[:, :, self.own_rows, structure.period_index]
        own_direct = self.expected_direct_slopes[:, self.own_rows, structure.period_index]
        by_number = np.add.reduceat(
            self.probabilities[:, :, None] * own_slopes.transpose(2, 0, 1), structure.starts, axis=0
        ).transpose(1, 0, 2)
        by_own_period = np.add.reduceat(self.probabilities * own_direct.T, structure.starts, axis=0).T
        inclusive_jacobian = beta * (by_number @ number_slopes)
        inclusive_jacobian[:, np.arange(T), np.arange(T)] += beta * by_own_period
        self.consistency = np.eye(T) - inclusive_jacobian
        self.buy: List[Array] = []
        for t, start in enumerate(structure.starts):
            width = start + 1
            value = self.flow[:, :width] + beta * expected[:, :width, t]
            self.buy.append(scipy.special.expit(implied[t, :, None] - value))

    def compute_operators(self, path: Array) -> Tuple[Array, Array, Array]:
        """Compute the grids, transition matrices, and quadrature weights at observed inclusive values for a path."""
        joint = self.joint
        beliefs, lower, step, grid = joint.grids(path)
        cap = joint.compute_caps(beliefs[1], joint.settings)
        transitions = joint.build_transitions(grid, lower, step, *beliefs, joint.settings, cap)
        observation = joint.compute_observation_weights(path, beliefs, lower, step, cap)
        return grid, transitions, observation

    def differentiate_weights(
            self, points: Array, lower: Array, step: Array, cap: Array, offsets: Array, node_weights: Array,
            nodes: Array, shape: Tuple[int, int, int]) -> List[Array]:
        """Differentiate the interpolation weights of points (with quadrature nodes in the last dimension) with respect
        to their positions on the grids. Return sums over nodes of the derivatives times the node weights: alone, times
        the standard normal nodes, times positions (so that derivatives with respect to steps can be built), and those
        of capped points alone (which move only with the cap). Offsets are locations of rows in the flat outputs.
        """
        S = shape[-1]
        grid_shape = (lower.size,) + (1,) * (points.ndim - 1)
        position = (points - lower.reshape(grid_shape)) / step.reshape(grid_shape)
        capped = position > cap.reshape(grid_shape)
        bounded = np.minimum(position, cap.reshape(grid_shape))
        if self.joint.settings.interpolation == 'cubic':
            first, slopes = self.joint.locate_cubic(
                bounded, np.zeros(lower.size), np.ones(lower.size), S, None, derivative=True
            )
        else:
            first = np.clip(np.floor(bounded), 0, S - 2).astype(np.int64)
            inside = (bounded >= first).astype(bounded.dtype)
            slopes = [-inside, inside]
        locations = np.concatenate([(offsets + first + k).ravel() for k in range(len(slopes))])
        size = int(np.prod(shape))
        free = node_weights * ~capped
        out = []
        for factor in [free, free * nodes, free * position, node_weights * capped]:
            out.append(np.bincount(
                locations, np.concatenate([(factor * w).ravel() for w in slopes]), minlength=size
            ).reshape(shape))
        return out

    @staticmethod
    def combine_weight_slopes(
            values: Array, slopes: List[Array], gamma1: float, step: float, centers: Array, cap_slope: float,
            locations: Optional[Array] = None) -> Array:
        """Combine derivatives of weights from differentiate_weights into those of expected values with respect to the
        five numbers of a type, given the H x S values. Return a 5 x H x K array, where K is the number of points. The
        points are gamma0 + gamma1 * centers + sd * nodes. With locations (the indices of grid points when centers
        are the grid itself), centers move with the lower bound and step of the grid. Otherwise, they are fixed.
        """
        plain, by_node, by_position, by_cap = (values @ m.T for m in slopes)
        out = np.empty((5, *plain.shape))
        out[INTERCEPT] = plain / step
        out[SLOPE] = centers * plain / step + cap_slope * by_cap
        out[SD] = by_node / step
        if locations is None:
            out[LOWER] = -plain / step
            out[STEP] = -by_position / step
        else:
            out[LOWER] = (gamma1 - 1) * plain / step
            out[STEP] = (gamma1 * locations * plain - by_position) / step
        return out

    def direction(self, utility: Array, flow: Array) -> Tuple[Array, Array]:
        """Differentiate log shares and the consistent inclusive values along changes in the N x I (or N x 1)
        utilities of buying and flow utilities. Return the N derivatives of log shares and the T x I derivatives of
        inclusive values.
        """
        structure = self.structure
        beta = self.beta
        flow = np.broadcast_to(flow, self.probabilities.shape)
        utility = np.broadcast_to(utility, self.probabilities.shape)
        own_fixed = utility + beta * self.own_flow_slopes * flow
        direct = np.add.reduceat(self.probabilities * own_fixed, structure.starts, axis=0)
        path_slopes = np.linalg.solve(self.consistency, direct.T[:, :, None])[:, :, 0]
        I, _, H, T = self.expected_slopes.shape
        number_changes = np.einsum('int,it->in', self.number_slopes, path_slopes)
        expected_path = (number_changes[:, None, :] @ self.expected_slopes.reshape(I, 5, H * T)).reshape(I, H, T)
        expected_path += self.expected_direct_slopes * path_slopes[:, None, :]
        holding_flow = np.c_[np.zeros(flow.shape[1]), flow.T]
        expected_slopes = expected_path + self.expected_flow_slopes * holding_flow[:, :, None]
        choice_slopes = utility + beta * expected_slopes[:, self.own_rows, structure.period_index].T

        # the recursion of holdings
        mass_slopes = np.zeros_like(self.flow)
        log_share_slopes = np.empty_like(self.sales)
        for t, (start, end) in enumerate(zip(structure.starts, self.ends)):
            old = slice(0, start + 1)
            products = slice(start, end)
            kept = self.holdings[t, :, old]
            buy = self.buy[t]
            keep_slopes = holding_flow[:, old] + beta * expected_slopes[:, old, t]
            buy_slopes = buy * (1 - buy) * (path_slopes[:, t, None] - keep_slopes)
            buying = (kept * buy).sum(axis=1)
            buying_slopes = (mass_slopes[:, old] * buy + kept * buy_slopes).sum(axis=1)
            probabilities = self.probabilities[products]
            choice_probability_slopes = probabilities * (choice_slopes[products] - path_slopes[:, t])
            bought_slopes = choice_probability_slopes * buying + probabilities * buying_slopes
            mass_slopes[:, old] = mass_slopes[:, old] * (1 - buy) - kept * buy_slopes
            mass_slopes[:, 1 + start:1 + end] = bought_slopes.T
            log_share_slopes[products] = bought_slopes.sum(axis=1) / self.sales[products]
        return log_share_slopes, path_slopes.T

    def differentiate(
            self, perturbed: List[Tuple[Any, Any]], theta_step: float, directions: Optional[Array],
            initial_jacobian: Optional[Array]) -> Tuple[Array, Array, int]:
        """Compute the N x P Jacobian of mean utilities (with directions added back, as in DynamicPanel.differentiate),
        the T x I x P derivatives of inclusive values, and the number of products with F_delta. Raise
        FactoredDerivativeError if GMRES does not converge.
        """
        from .dynamic_panel import IMPLICIT_GMRES_CYCLES, IMPLICIT_GMRES_MAX
        N = self.delta.size
        P = len(perturbed)
        if directions is None or directions.shape != (N, P):
            directions = np.zeros((N, P), options.dtype)
        products = 0

        def apply(vector: Array) -> Array:
            """Compute the product of F_delta with a vector."""
            nonlocal products
            products += 1
            column = np.asarray(vector, options.dtype).reshape(-1, 1)
            return self.direction(column, column)[0]

        operator = scipy.sparse.linalg.LinearOperator((N, N), matvec=apply, dtype=options.dtype)
        preconditioner = scipy.sparse.linalg.LinearOperator(
            (N, N), matvec=lambda v: np.asarray(v).flatten() / self.sensitivities, dtype=options.dtype
        )
        jacobian = np.zeros((N, P), options.dtype)
        tangents = np.empty((*self.holdings.shape[:2], P), options.dtype)
        for p, (plus, minus) in enumerate(perturbed):
            initial = None
            if initial_jacobian is not None and initial_jacobian.shape == (N, P):
                initial = initial_jacobian[:, p] - directions[:, p]
            utility = (plus.mu - minus.mu) / theta_step + directions[:, p, None]
            flow = utility - (plus.purchase - minus.purchase) / theta_step
            direct_shares, direct_path = self.direction(utility, flow)
            slopes, info = scipy.sparse.linalg.gmres(
                operator, -direct_shares, x0=initial, M=preconditioner, rtol=FACTORED_GMRES_TOL, atol=0,
                restart=IMPLICIT_GMRES_MAX, maxiter=IMPLICIT_GMRES_CYCLES
            )
            if info != 0 or not np.isfinite(slopes).all():
                raise FactoredDerivativeError(f"GMRES did not converge for parameter {p}.")
            jacobian[:, p] = slopes + directions[:, p]
            tangents[..., p] = direct_path + self.direction(slopes[:, None], slopes[:, None])[1]
        return jacobian, tangents, products
