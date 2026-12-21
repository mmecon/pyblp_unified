"""Joint mapping for the mean utilities of DynamicProblem with repeat purchases.

This adapts the mapping of Fukasawa (2025, "Fast and simple inner-loop algorithms of static / dynamic BLP estimations",
arXiv:2404.04494, section 6.2.2) to the model of Gowrisankaran and Rysman (2012). The nested solver of DynamicPanel.solve
iterates on mean utilities, and at each of their values solves for inclusive values, whose map solves the Bellman
equations of all holdings with Newton's method. Here, the state is the T x I path of inclusive values x that consumers
use to form expectations together with the I x H x S value functions V of holdings on the grids that x implies. Given
the state, mean utilities follow from observed sales period by period, in closed form: the masses of consumers who hold
each product at the start of a period, and so the mass that enters the market, only depend on earlier mean utilities,
and the mean utility of a product then equates its predicted and observed sales. One evaluation of the map recovers
mean utilities in this way, takes one Bellman update of the value functions (one multiplication by the transition
matrices instead of Newton's method), and replaces x by the inclusive values implied by the resulting choice values. At
a fixed point, value functions solve the Bellman equations, inclusive values are consistent with them, and predicted
shares equal observed shares, which are the equations that the nested solver solves.

Plain iteration converges at the rate of the discount factor, so iterations are accelerated with Anderson acceleration
(safeguarded as in anderson_accelerate). On cold starts of 12-period panels with 20 types and a discount factor of
0.99, the mapping took 6 to 7 seconds per panel against 26 to 63 seconds for the nested solver, which spends most of
its Newton solves far from the solution.

Mean utilities are recovered by a compiled kernel (recover_delta in _bellman.c) when it is available; it took about
1/7 of the time of the NumPy version, which had been 43% of each evaluation.
"""

from typing import Any, Callable, Optional, Tuple

import numpy as np
import scipy.special

from . import _native
from ..utilities.basics import Array


# Anderson acceleration of the joint mapping: the number of past iterates that are used, the factor by which the
#   largest residual may grow before an accelerated iterate is rejected, and relative regularization of its normal
#   equations
JOINT_DEPTH = 8
JOINT_REJECTION = 1.25
JOINT_REGULARIZATION = 1e-10

# the joint mapping stops when the largest absolute change in the state (inclusive values and value functions) is below
#   this tolerance or after this many evaluations (across the 400 panels of the scale benchmark, cold solves took a
#   median of 407 evaluations and at most 998, at roughly 6 ms each, while the nested solver that a failure falls back
#   to takes minutes)
JOINT_TOL = 1e-12
JOINT_MAX_EVALUATIONS = 3000

# the joint mapping is not used if the state has more elements than this, since Anderson acceleration keeps 2 x
#   JOINT_DEPTH vectors of its size
JOINT_MAX_ELEMENTS = 2**22

# without earlier value functions, the joint mapping starts from value functions solved at its starting inclusive values
#   (instead of the values of keeping each holding forever)
JOINT_SOLVE_START = True


def anderson_accelerate(
        evaluate: Callable[[Array], Array], initial: Array, tol: float, max_evaluations: int, depth: int,
        weights: Array) -> Tuple[Array, bool, int, int, float]:
    """Find a fixed point of evaluate with Anderson acceleration, starting from initial. Each iterate combines the
    images of the last depth + 1 iterates with the coefficients that minimize the weighted norm of the combined
    residuals. An accelerated iterate is rejected if its largest absolute residual is not finite or is more than
    JOINT_REJECTION times that of the last iterate: past iterates are then discarded, and iteration continues from the
    image of the last iterate (a plain step). Differences of residuals and of images are kept in circular buffers, and
    the normal equations are updated by one row and column per iterate.

    Iteration stops when the largest absolute residual is at most tol, when it is not finite, or after max_evaluations
    evaluations. Return the last iterate, whether its residual is at most tol, the number of evaluations, the number of
    rejected iterates, and its largest absolute residual.
    """
    def residual(x: Array) -> Tuple[Array, Array, float]:
        """Evaluate the map at x, returning its image, the residual, and the largest absolute residual."""
        with np.errstate(all='ignore'):
            image = evaluate(x)
            difference = image - x
            norm = np.abs(difference).max()
        return image, difference, float(norm) if np.isfinite(norm) else np.inf

    size = initial.size
    residual_differences = np.empty((depth, size))
    image_differences = np.empty((depth, size))
    gram = np.zeros((depth, depth))
    count = position = 0
    previous: Optional[Tuple[Array, Array]] = None
    x = initial
    image, difference, norm = residual(x)
    evaluations = 1
    rejections = 0
    while np.isfinite(norm) and norm > tol and evaluations < max_evaluations:
        weighted = difference * weights

        # add the differences to the last iterate to the buffers and update the normal equations
        if previous is not None:
            slot = position
            residual_differences[slot] = weighted - previous[0]
            image_differences[slot] = image - previous[1]
            position = (position + 1) % depth
            count = min(count + 1, depth)
            products = residual_differences[:count] @ residual_differences[slot]
            gram[slot, :count] = products
            gram[:count, slot] = products
        previous = (weighted, image)

        # combine past images with the coefficients that minimize the combined weighted residual
        trial = image
        if count > 0 and evaluations + 1 < max_evaluations:
            system = gram[:count, :count].copy()
            scale = system.diagonal().max()
            if scale > 0 and np.isfinite(scale):
                system.flat[::count + 1] += JOINT_REGULARIZATION * scale
                try:
                    coefficients = np.linalg.solve(system, residual_differences[:count] @ weighted)
                except np.linalg.LinAlgError:
                    coefficients = None
                if coefficients is not None and np.isfinite(coefficients).all():
                    proposed = image - coefficients @ image_differences[:count]
                    if np.isfinite(proposed).all():
                        trial = proposed

        # evaluate the new iterate, and take a plain step instead if an accelerated iterate fits much worse
        trial_image, trial_difference, trial_norm = residual(trial)
        evaluations += 1
        if trial is not image and (not np.isfinite(trial_norm) or trial_norm > JOINT_REJECTION * norm):
            rejections += 1
            count = position = 0
            previous = None
            trial = image
            trial_image, trial_difference, trial_norm = residual(trial)
            evaluations += 1
        x, image, difference, norm = trial, trial_image, trial_difference, trial_norm
    return x, np.isfinite(norm) and norm <= tol, evaluations, rejections, norm


class JointResults(object):
    """Results of the joint mapping: mean utilities, the path of inclusive values, the value functions of holdings on
    the grids implied by the path (in the layout of DynamicPanel._warm), and statistics.
    """

    delta: Array
    path: Array
    warm: Tuple[Any, ...]
    converged: bool
    evaluations: int
    rejections: int
    norm: float

    def __init__(
            self, delta: Array, path: Array, warm: Tuple[Any, ...], converged: bool, evaluations: int, rejections: int,
            norm: float) -> None:
        """Store the results."""
        self.delta = delta
        self.path = path
        self.warm = warm
        self.converged = converged
        self.evaluations = evaluations
        self.rejections = rejections
        self.norm = norm


class JointMap(object):
    """The joint map of inclusive values and value functions of a DynamicPanel with repeat purchases and value functions
    solved at exact flow utilities (flow_grid_points is None).
    """

    def __init__(self, panel: Any) -> None:
        """Store the parts of the panel that the map uses."""
        from .dynamic_panel import (
            build_grids, build_transitions, compute_caps, fit_ar1, interpolate_rows, locate, locate_cubic
        )
        self.build_grids = build_grids
        self.build_transitions = build_transitions
        self.compute_caps = compute_caps
        self.fit_ar1 = fit_ar1
        self.interpolate_rows = interpolate_rows
        self.locate = locate
        self.locate_cubic = locate_cubic
        self.panel = panel
        self.settings = panel.settings
        self.structure = panel.structure
        self.beta = self.settings.discount_factor
        self.exit_hazard = self.settings.exit_hazard
        self.burn_in = self.settings.burn_in_periods
        self.T, self.I = self.structure.T, panel.I
        self.N = panel.log_shares.size
        self.H = self.N + 2 if self.burn_in > 0 else self.N + 1
        self.S = self.settings.grid_points
        self.path_size = self.T * self.I
        self.pre_size = self.I if self.burn_in > 0 else 0
        self.size = self.path_size + self.pre_size + self.I * self.H * self.S
        self.starts = np.asarray(self.structure.starts, np.int64)
        self.ends = np.r_[self.starts[1:], self.N]
        self.row_offsets = np.arange(self.I * self.T).reshape(self.I, self.T, 1) * self.S
        self.log_sales = panel.log_shares + np.log(self.structure.market_sizes[self.structure.period_index])
        self.native = bool(getattr(panel, 'native', False)) and _native.get_library() is not None
        self.last: Optional[Tuple[Array, Array, Array, Array, Array]] = None

    @staticmethod
    def applies(panel: Any) -> bool:
        """Whether the joint map can be used for a panel."""
        settings = panel.settings
        if getattr(settings, 'beliefs', None) is not None:
            return False
        if settings.model != 'repurchase' or settings.discount_factor == 0 or settings.flow_grid_points is not None:
            return False
        size = panel.structure.T * panel.I + panel.I * (panel.log_shares.size + 1) * settings.grid_points
        return size <= JOINT_MAX_ELEMENTS

    def grids(self, path: Array) -> Tuple[Tuple[Array, Array, Array], Array, Array, Array]:
        """Fit beliefs to a path of inclusive values and build their grids. Return the AR(1) parameters, lower bounds,
        steps, and grid points.
        """
        beliefs = self.fit_ar1(path, self.settings.ar1_slope_bound)
        lower, step = self.build_grids(path, *beliefs, self.settings)
        return beliefs, lower, step, lower[:, None] + step[:, None] * np.arange(self.S)

    def initialize(self, delta: Array, path: Optional[Array] = None, warm: Optional[Tuple[Any, ...]] = None) -> Array:
        """Build a starting state: the given path of inclusive values (if it is finite), or else that of consumers who
        keep products forever at delta, and the given value functions interpolated onto the grids of the path (if they
        are value functions of the panel's holdings). Otherwise, if JOINT_SOLVE_START is True, value functions are
        solved at the path and the flow utilities of delta with the panel's Newton solver (one sweep), or else (or if
        that fails) they are the values of keeping each holding forever.
        """
        if path is None or path.shape != (self.T, self.I) or not np.isfinite(path).all():
            path = self.panel.initialize_inclusive_values(delta)
        _, _, _, grid = self.grids(path)
        values = None
        if warm is None and JOINT_SOLVE_START:
            panel = self.panel
            failures = panel.bellman_failures
            with np.errstate(all='ignore'):
                panel.compute_holding_values(path, delta[:, None] + panel.mu - panel.purchase, own_only=True)
            if panel.bellman_failures == failures and panel._warm is not None:
                warm = panel._warm
            panel.bellman_failures = failures
        if warm is not None and warm[0] is not None and warm[0].shape == (self.I, self.H, self.S) and warm[3] is None:
            values = self.interpolate_rows(warm[0], warm[1], warm[2], grid[:, None, :])
        if values is None or not np.isfinite(values).all():
            flows_p = (delta[:, None] + self.panel.mu - self.panel.purchase)
            if self.burn_in > 0:
                end0 = int(self.ends[0])
                f_pre_init = flows_p[:end0].mean(axis=0)
                flows = np.c_[np.zeros(self.I), flows_p.T, f_pre_init]
            else:
                flows = np.c_[np.zeros(self.I), flows_p.T]
            values = np.logaddexp(grid[:, None, :], flows[:, :, None] / (1 - self.beta))
        if self.burn_in > 0:
            flows_p = (delta[:, None] + self.panel.mu - self.panel.purchase)
            f_pre_init = flows_p[:int(self.ends[0])].mean(axis=0)
            return np.r_[path.ravel(), f_pre_init.ravel(), values.ravel()]
        return np.r_[path.ravel(), values.ravel()]

    def unpack(self, state: Array) -> Tuple[Array, Optional[Array], Array]:
        """Split a state into the path of inclusive values, optional pre-sample flow utility, and value functions."""
        path = state[:self.path_size].reshape(self.T, self.I)
        if self.burn_in > 0:
            f_pre = state[self.path_size:self.path_size + self.pre_size]
            values = state[self.path_size + self.pre_size:].reshape(self.I, self.H, self.S)
            return path, f_pre, values
        return path, None, state[self.path_size:].reshape(self.I, self.H, self.S)

    def compute_expectations(
            self, path: Array, values: Array, beliefs: Tuple[Array, Array, Array], lower: Array, step: Array,
            cap: Array) -> Array:
        """Compute the T x I x H expected values of holdings in each period, E[V_i(f_h, x') | x_it], with the quadrature
        and interpolation of the nested solver.
        """
        weights = self.compute_observation_weights(path, beliefs, lower, step, cap)
        return np.ascontiguousarray((values @ weights.transpose(0, 2, 1)).transpose(2, 0, 1))

    def compute_observation_weights(
            self, path: Array, beliefs: Tuple[Array, Array, Array], lower: Array, step: Array, cap: Array) -> Array:
        """Compute the I x T x S weights on grid points of the expected values of holdings in each period (quadrature
        over next period's inclusive values, with the interpolation of the nested solver between grid points).
        """
        intercept, slope, sd = beliefs
        points = (intercept + slope * path).T[:, :, None] + sd[:, None, None] * self.settings.nodes
        if self.settings.interpolation == 'cubic':
            first, weights = self.locate_cubic(points, lower, step, self.S, cap)
            location = self.row_offsets + first
            return np.bincount(
                np.concatenate([(location + k).ravel() for k in range(4)]),
                np.concatenate([(self.settings.node_weights * w).ravel() for w in weights]),
                minlength=self.I * self.T * self.S
            ).reshape(self.I, self.T, self.S)
        index, fraction = self.locate(points, lower, step, self.S, cap)
        location = self.row_offsets + index
        left = self.settings.node_weights * (1 - fraction)
        right = self.settings.node_weights * fraction
        return np.bincount(
            np.r_[location.ravel(), location.ravel() + 1], np.r_[left.ravel(), right.ravel()],
            minlength=self.I * self.T * self.S
        ).reshape(self.I, self.T, self.S)

    def recover_delta(self, path: Array, expected: Array, f_pre: Optional[Array] = None) -> Tuple[Array, Array, Array]:
        """Recover mean utilities from observed sales given the path of inclusive values and expected values of holdings."""
        if self.native:
            return _native.recover_delta(
                self.beta, self.starts, path, expected, self.panel.mu, self.panel.purchase, self.structure.weights,
                self.structure.entrants, self.log_sales, exit_hazard=self.exit_hazard,
                burn_in_periods=self.burn_in, flow_pre_in=f_pre
            )
        logsumexp = scipy.special.logsumexp
        delta = np.empty(self.N)
        flows = np.zeros((self.I, self.H))
        mass = np.zeros_like(flows)
        implied = np.empty_like(path)
        kap = self.exit_hazard
        has_burn = (self.burn_in > 0)
        pre_h = self.N + 1
        if has_burn:
            assert f_pre is not None
            flows[:, pre_h] = f_pre
            ev0_0 = expected[0, :, 0]
            evp_0 = expected[0, :, pre_h] if kap == 0 else ((1.0 - kap) * expected[0, :, pre_h] + kap * ev0_0)
            p0 = 1.0 / (1.0 + np.exp(np.clip(self.beta * ev0_0 - path[0], -700.0, 700.0)))
            pu = 1.0 / (1.0 + np.exp(np.clip(f_pre + self.beta * evp_0 - path[0], -700.0, 700.0)))
            m_out = np.ones(self.I)
            m_car = np.zeros(self.I)
            for _ in range(self.burn_in):
                b_tot = m_out * p0 + m_car * pu
                surv = m_car * (1.0 - pu)
                pre_exit_car = b_tot + surv
                m_out = m_out * (1.0 - p0) + kap * pre_exit_car
                m_car = (1.0 - kap) * pre_exit_car
            s0 = self.structure.weights * self.structure.entrants[0]
            mass[:, 0] = s0 * m_out
            mass[:, pre_h] = s0 * m_car
        else:
            mass[:, 0] = self.structure.weights * self.structure.entrants[0]

        for t, (start, stop) in enumerate(zip(self.starts, self.ends)):
            old = slice(0, start + 1)
            new = slice(start + 1, stop + 1)
            products = slice(start, stop)
            if kap > 0:
                ev0 = expected[t, :, 0:1]
                exp_old = expected[t, :, old] if start == 0 else np.c_[ev0, (1.0 - kap) * expected[t, :, 1:start + 1] + kap * ev0]
                exp_new = (1.0 - kap) * expected[t, :, new] + kap * ev0
            else:
                exp_old = expected[t, :, old]
                exp_new = expected[t, :, new]
            keep = flows[:, old] + self.beta * exp_old
            denominator = np.logaddexp(path[t, :, None], keep)
            scores = np.log(np.maximum(mass[:, old], 1e-300)) - denominator
            mass[:, old] *= np.exp(keep - denominator)
            if has_burn:
                ev_pre = expected[t, :, pre_h] if kap == 0 else ((1.0 - kap) * expected[t, :, pre_h] + kap * expected[t, :, 0])
                keep_pre = flows[:, pre_h] + self.beta * ev_pre
                denom_pre = np.logaddexp(path[t], keep_pre)
                score_pre = np.log(np.maximum(mass[:, pre_h], 1e-300)) - denom_pre
                mass[:, pre_h] *= np.exp(keep_pre - denom_pre)
                scores = np.c_[scores, score_pre]
            log_exposure = logsumexp(scores, axis=1)
            choice = self.panel.mu[products] + self.beta * exp_new.T
            delta[products] = self.log_sales[products] - logsumexp(choice + log_exposure, axis=1)
            choice += delta[products, None]
            implied[t] = logsumexp(choice, axis=0)
            flows[:, new] = (delta[products, None] + self.panel.mu[products] - self.panel.purchase[products]).T
            if has_burn and t == 0:
                flows[:, pre_h] = flows[:, new].mean(axis=1)
            buying = np.exp(path[t] + log_exposure)
            mass[:, new] = (np.exp(choice - implied[t]) * buying).T
            if kap > 0:
                exited = kap * mass[:, 1:stop + 1].sum(axis=1)
                mass[:, 1:stop + 1] *= (1.0 - kap)
                if has_burn:
                    exited = exited + kap * mass[:, pre_h]
                    mass[:, pre_h] *= (1.0 - kap)
                mass[:, 0] += exited
            if t + 1 < self.T:
                mass[:, 0] += self.structure.weights * self.structure.entrants[t + 1]
        return delta, flows, implied

    def evaluate(self, state: Array) -> Array:
        """Evaluate the joint map at a state, and remember the mean utilities recovered there along with the state's
        path, value functions, and grids.
        """
        if not np.isfinite(state).all():
            self.last = None
            return np.full_like(state, np.nan)
        path, f_pre, values = self.unpack(state)
        beliefs, lower, step, grid = self.grids(path)
        cap = self.compute_caps(beliefs[1], self.settings)
        expected = self.compute_expectations(path, values, beliefs, lower, step, cap)
        delta, flows, implied = self.recover_delta(path, expected, f_pre=f_pre)
        self.last = (delta, path, values, lower, step)

        # take one Bellman update of the value functions, and move them to the grids of the implied path (linearly
        #   whatever the interpolation of the Bellman equations: at the solution, the grids are the same)
        transitions = self.build_transitions(grid, lower, step, *beliefs, self.settings, cap)
        ev = values @ transitions.transpose(0, 2, 1)
        if self.exit_hazard > 0:
            kap = self.exit_hazard
            continuation = np.empty_like(ev)
            continuation[:, 0, :] = flows[:, 0, None] + self.beta * ev[:, 0, :]
            continuation[:, 1:, :] = flows[:, 1:, None] + self.beta * ((1.0 - kap) * ev[:, 1:, :] + kap * ev[:, 0:1, :])
        else:
            continuation = flows[:, :, None] + self.beta * ev
        updated = np.logaddexp(grid[:, None, :], continuation)
        _, _, _, implied_grid = self.grids(implied)
        updated = self.interpolate_rows(updated, lower, step, implied_grid[:, None, :])
        if self.burn_in > 0:
            return np.r_[implied.ravel(), flows[:, self.N + 1].ravel(), updated.ravel()]
        return np.r_[implied.ravel(), updated.ravel()]

    def solve(self, delta: Array, path: Optional[Array] = None, warm: Optional[Tuple[Any, ...]] = None) -> JointResults:
        """Solve the joint map from a starting state (see initialize). Inclusive values are weighted in the least
        squares problems of Anderson acceleration so that they count as much as value functions, which have many more
        elements.
        """
        initial = self.initialize(delta, path, warm)
        weights = np.ones(self.size)
        head = self.path_size + self.pre_size
        weights[:head] = np.sqrt((self.size - head) / head)
        state, converged, evaluations, rejections, norm = anderson_accelerate(
            self.evaluate, initial, JOINT_TOL, JOINT_MAX_EVALUATIONS, JOINT_DEPTH, weights
        )

        # the last evaluation was at the last state, so the mean utilities recovered there are those of the state
        if self.last is None or not converged:
            return JointResults(delta, initial[:self.path_size].reshape(self.T, self.I), (None,) * 5, False,
                                evaluations, rejections, norm)
        recovered, path, values, lower, step = self.last
        converged = bool(np.isfinite(recovered).all() and np.isfinite(values).all())
        return JointResults(
            recovered.copy(), path.copy(), (values.copy(), lower, step, None, None), converged, evaluations, rejections,
            norm
        )
