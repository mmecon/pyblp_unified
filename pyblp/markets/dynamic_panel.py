"""Consumers' dynamic problem in one panel of markets (periods) under inclusive value sufficiency.

Two models of Gowrisankaran and Rysman (2012) are implemented.

One-time purchases ('one-time'). Each consumer type i in a panel (for example a country or a municipality observed
over several years) faces, in period t, mean utilities delta_jt and individual deviations mu_ijt. Its logit inclusive
value is

    w_it = log sum_j exp(delta_jt + mu_ijt).

Buying product j gives delta_jt + mu_ijt + epsilon_ijt and the consumer leaves the market. Waiting gives
epsilon_i0t plus the discounted expected value of being in the market next period. Under inclusive value
sufficiency, each type forecasts its inclusive value with an AR(1) estimated on its own path,

    w_i,t+1 = gamma0_i + gamma1_i w_it + nu,    nu ~ N(0, s_i^2),

and its value function solves

    V_i(w) = log(exp(w) + exp(beta E[V_i(w') | w])).

Choice probabilities are P_ijt = exp(delta_jt + mu_ijt) / (exp(w_it) + exp(beta E[V_i(w') | w_it])). The mass of type i
consumers still in the market evolves as N_i0 = omega_i E_0 and N_i,t+1 = N_it (1 - sum_j P_ijt) + omega_i E_t+1, where
E_t is the mass of new potential buyers entering in period t. Predicted market shares are s_jt = sum_i N_it P_ijt / M_t,
where M_t is the market size.

Repeat purchases ('repurchase'), the full model of Gowrisankaran and Rysman (2012). Consumers stay in the market and
get a per-period flow utility from the product they hold (zero for no product). Buying j in t replaces the held
product. Purchase utilities are split into the flow utility of j, f_ijt, and a purchase-only part (typically prices),
-P_ijt, so that delta_jt + mu_ijt = f_ijt - P_ijt. The choice-specific value of buying j is

    delta_ijt = f_ijt - P_ijt + beta E[V_i(f_ijt, x') | x_it],

the state of a consumer who holds a product with flow utility f is (f, x_it), where the inclusive value
x_it = log sum_j exp(delta_ijt) follows a type-specific AR(1), and

    V_i(f, x) = log(exp(x) + exp(f + beta E[V_i(f, x') | x])).

A holder of f buys j with probability exp(delta_ijt) / exp(V_i(f, x_it)). The distribution of holdings of each type
evolves with purchases and with entry of new consumers, who hold no product. For each value of delta, inclusive values
x_it must be consistent with the value functions that they imply, so x_it and delta are solved jointly.

Value functions are computed on uniform grids of inclusive values for each type, with Gauss-Hermite quadrature over
the AR(1) innovation and linear interpolation. Beyond the top of the grid, where buying dominates and values are
nearly linear in the inclusive value, values are extrapolated linearly. Below the bottom, where waiting or keeping
dominates and values are nearly flat, they are held constant, which keeps the weights of the discretized transitions
nonnegative there, so that the Bellman operator remains a contraction. With repeat purchases, they
are solved at the flow utility of each holding by default, or optionally on a grid of flow utilities with bilinear
interpolation. Bellman equations on the grids are solved with Newton's method, which converges quadratically, and
iteration stops only once Newton steps are negligible, so solutions are accurate to about machine precision and do not
depend on starting values. This matters because finite differences of the solutions are used for Jacobians and
gradients.

Linear interpolation makes the solution piecewise smooth in the parameters: the slope of an expected value jumps when
one of its quadrature points crosses a grid point. With interpolation='cubic', values are instead interpolated over
inclusive values with cubic convolution (see locate_cubic), whose slope is continuous, in the Bellman equations, in
expected values and their derivatives, and in the linearization of the model for gradients.
"""

import concurrent.futures
import contextlib
from typing import Any, Callable, ContextManager, Dict, Hashable, List, Optional, Tuple

import numpy as np
import scipy.sparse.linalg
import scipy.special

from . import _native
from .dynamic_factored import FactoredDerivativeError, FactoredGradient
from .dynamic_joint import JointMap
from ..configurations.beliefs import BayesianBeliefs
from . import bayesian_beliefs
from .. import exceptions, options
from ..configurations.iteration import (
    ContractionResults, Iteration, all_finite, squarem_iterator, termination_check
)
from ..utilities.basics import Array, Bounds, Error, NumericalErrorHandler, SolverStats

# with repeat purchases, solved inclusive values and their Jacobian, used to start the next solve
WarmStart = Tuple[Array, Optional[Array]]


# limit on the number of elements in the dense transition matrices built at once (types are processed in chunks)
MAX_TRANSITION_ELEMENTS = 2**23

# floor on the standard deviation of the AR(1) innovation
MIN_INNOVATION_SD = 1e-8

# step for finite-difference Jacobians of the map from inclusive values to the inclusive values that they imply
INCLUSIVE_VALUE_EPSILON = 1e-6

# when the Newton iteration of a block of Bellman equations does not converge, the types whose values do not solve
#   their equations to this relative tolerance are found, and those whose values were extrapolated linearly above the
#   grid are solved again with values bounded at the top of the grid (see compute_caps)
BELLMAN_CHECK_TOL = 1e-8

# the limit on inclusive values at which values are evaluated falls continuously from no limit at
#   beta gamma1 = 1 - CAP_TRANSITION to the top of the grid at beta gamma1 = 1 (see compute_caps)
CAP_TRANSITION = 0.02

# in the compiled Bellman kernel, the factorization of a Newton matrix is reused for the next step as long as each step is
#   at most this fraction of the one before
CHORD_REFACTOR_RATIO = 0.05

# in implicit differentiation of mean utilities, the step of central finite-difference directional derivatives of the
#   share and inclusive value maps (relative to the largest absolute element of each direction in mean utilities and
#   inclusive values, and absolute for parameters)
IMPLICIT_STEP = 1e-5

# in implicit differentiation, the step in each parameter of the central differences of log shares and inclusive values
#   at fixed mean utilities (and of the directional differences of capital delta matrices with a supply side): at
#   fixed mean utilities, a parameter moves inclusive values far more than along the path of solved mean utilities
#   (by about 300 to 500 per unit on the test data), and the Jacobian of mean utilities is a difference of two terms
#   that nearly cancel, so the truncation error of finite_differences_epsilon (1e-4) made the price coefficient's
#   column of the Jacobian of xi wrong by 6e-3 (relative). There is no solve in these differences, so a small step
#   does not divide solver error.
IMPLICIT_THETA_STEP = 1e-6

# relative tolerance of GMRES for the Jacobian of mean utilities (of the true residual, computed at the end of each
#   cycle), the largest number of Jacobian-vector products in a cycle, and the largest number of cycles for each
#   parameter: because products are finite differences, the residual that GMRES updates drifts from the true one
#   after a few products, so a single cycle can stall at a relative residual of about 1e-5, and restarting from the
#   current solution (iterative refinement) brings it to about 1e-9 in a few more products
IMPLICIT_GMRES_TOL = 1e-6
IMPLICIT_GMRES_MAX = 50
IMPLICIT_GMRES_CYCLES = 4

# a Newton step for inclusive values is accepted if it reduces the largest residual at least by this factor
NEWTON_REDUCTION = 0.5

# with repeat purchases, the bound on the absolute log ratio of observed to predicted shares in updates of delta
MAX_LOG_SHARE_STEP = 1.0

# with repeat purchases, inclusive values are solved to this fraction of the last largest absolute log share ratio
INEXACT_INNER_FACTOR = 1e-3

# with repeat purchases, tolerance for inclusive values when choosing between starting values for mean utilities
START_INNER_TOL = 1e-4

# with repeat purchases, a predicted start for mean utilities whose largest absolute log share ratio is at most this is
#   used without also trying the lifetime-logit start (see DynamicPanel.solve): in tests, the lifetime-logit start never
#   fit better than a prediction, and its ratios were 0.96 to 34, while predictions were at 0.001 after steps of 1% in
#   the parameters and at 0.14 to 0.16 after steps of 10%
PREDICTED_START_TOL = 0.5

# width, in grid steps, of the central differences of interpolated value functions with respect to inclusive values that
#   are used for the response of expectations to prices (see DynamicPanel.compute_holding_values)
BELIEF_SLOPE_WINDOW = 1.0

# post-estimation methods compute derivatives at estimated mean utilities, whose predicted shares must match observed
#   shares (in logs) to this tolerance: otherwise, inclusive values have not been found (or differ from those of
#   estimation, with more than one solution), or estimation's mean utilities were not solved
POST_ESTIMATION_SHARE_TOL = 1e-5

# the last inclusive values of estimation are used as they are if the map that they solve changes them by less than this
POST_ESTIMATION_INCLUSIVE_VALUE_TOL = 1e-10

# with repeat purchases, a SQUAREM acceleration step for mean utilities is rejected if it raises the largest absolute
#   log share ratio above this multiple of its value at the start of the major iteration (and above the floor)
SAFEGUARD_FACTOR = 2.0
SAFEGUARD_FLOOR = 1e-8

# with repeat purchases, the minimum SQUAREM step length for mean utilities unless step_min is set explicitly (pyBLP's
#   default is 1.0): if the plain iteration alternates between two points, the scheme 3 step length is 0.5, which lands
#   on their midpoint, but a minimum of 1.0 raises it to 1, at which the acceleration step returns to the start of the
#   major iteration, so the cycle never breaks (evaluation 23 of the BLP example hit 5,000 evaluations in 30 minutes
#   with 1.0, and converged in 54 with 0.1); the lower minimum only changes scheme 3 steps whose second plain step
#   differs from the first by more than the first is long, as when they alternate in sign (if the second is a shrunken
#   copy of the first, the step length is at least one)
REPURCHASE_STEP_MIN = 0.1


def single_threaded_blas() -> ContextManager:
    """Limit BLAS and LAPACK to one thread if threadpoolctl is installed. The Bellman equation is solved with many
    small linear systems, for which multithreading is much slower than a single thread.
    """
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return contextlib.nullcontext()
    return threadpool_limits(1)


# threads that solve chunks of the small linear systems of Newton steps (NumPy releases the GIL while it solves them)
_thread_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None


def map_on_threads(function: Any, arguments: List[Any], threads: int) -> List[Any]:
    """Apply a function to each argument, on up to the specified number of threads."""
    global _thread_pool
    if threads <= 1 or len(arguments) <= 1:
        return [function(a) for a in arguments]
    if _thread_pool is None or _thread_pool._max_workers < threads:
        _thread_pool = concurrent.futures.ThreadPoolExecutor(threads)
    return list(_thread_pool.map(function, arguments))


class DynamicSettings(object):
    """Configuration of the dynamic consumer problem."""

    model: str
    discount_factor: float
    grid_points: int
    flow_grid_points: Optional[int]
    quadrature_nodes: int
    grid_sds: float
    grid_extension: float
    bellman_tol: float
    bellman_max_iterations: int
    inclusive_value_tol: float
    inclusive_value_max_evaluations: int
    finite_differences_epsilon: float
    share_inversion: str = 'nested'
    interpolation: str = 'linear'
    ar1_slope_bound: Optional[float] = None
    exit_hazard: float = 0.
    burn_in_periods: int = 0
    beliefs: Optional[BayesianBeliefs] = None
    factored_derivatives: bool
    nodes: Array
    node_weights: Array

    def __init__(
            self, model: str, discount_factor: float, grid_points: Optional[int], flow_grid_points: Optional[int],
            quadrature_nodes: int, grid_sds: float, grid_extension: float, bellman_tol: float,
            bellman_max_iterations: int, inclusive_value_tol: float, inclusive_value_max_evaluations: int,
            finite_differences_epsilon: float, share_inversion: str = 'joint', interpolation: str = 'linear',
            ar1_slope_bound: Optional[float] = 0.95, exit_hazard: float = 0.0, burn_in_periods: int = 0,
            beliefs: Optional[BayesianBeliefs] = None) -> None:
        """Validate and store the configuration."""
        if model not in {'one-time', 'repurchase'}:
            raise ValueError("model must be 'one-time' or 'repurchase'.")
        if grid_points is None:
            grid_points = 100 if model == 'one-time' else 50
        if not isinstance(discount_factor, (int, float)) or not 0 <= discount_factor < 1:
            raise ValueError("discount_factor must be a float in [0, 1).")
        if not isinstance(grid_points, int) or grid_points < 10:
            raise ValueError("grid_points must be an int of at least 10.")
        if flow_grid_points is not None and (not isinstance(flow_grid_points, int) or flow_grid_points < 2):
            raise ValueError("flow_grid_points must be None or an int of at least 2.")
        if not isinstance(quadrature_nodes, int) or quadrature_nodes < 1:
            raise ValueError("quadrature_nodes must be a positive int.")
        if not isinstance(grid_sds, (int, float)) or grid_sds <= 0:
            raise ValueError("grid_sds must be a positive float.")
        if not isinstance(grid_extension, (int, float)) or grid_extension < 0:
            raise ValueError("grid_extension must be a nonnegative float.")
        if not isinstance(bellman_tol, (int, float)) or bellman_tol <= 0:
            raise ValueError("bellman_tol must be a positive float.")
        if not isinstance(bellman_max_iterations, int) or bellman_max_iterations < 1:
            raise ValueError("bellman_max_iterations must be a positive int.")
        if not isinstance(inclusive_value_tol, (int, float)) or inclusive_value_tol <= 0:
            raise ValueError("inclusive_value_tol must be a positive float.")
        if not isinstance(inclusive_value_max_evaluations, int) or inclusive_value_max_evaluations < 1:
            raise ValueError("inclusive_value_max_evaluations must be a positive int.")
        if not isinstance(finite_differences_epsilon, (int, float)) or finite_differences_epsilon <= 0:
            raise ValueError("finite_differences_epsilon must be a positive float.")
        if share_inversion not in {'joint', 'nested'}:
            raise ValueError("share_inversion must be 'joint' or 'nested'.")
        if interpolation not in {'linear', 'cubic'}:
            raise ValueError("interpolation must be 'linear' or 'cubic'.")
        if interpolation == 'cubic' and flow_grid_points is not None:
            raise ValueError("interpolation='cubic' requires flow_grid_points=None (exact flow utilities).")
        if ar1_slope_bound is not None and (not isinstance(ar1_slope_bound, (int, float)) or not 0 < ar1_slope_bound < 1):
            raise ValueError("ar1_slope_bound must be None or a float in (0, 1).")
        if not isinstance(exit_hazard, (int, float)) or not 0 <= exit_hazard <= 1:
            raise ValueError("exit_hazard must be a float in [0, 1].")
        if not isinstance(burn_in_periods, int) or burn_in_periods < 0:
            raise ValueError("burn_in_periods must be a nonnegative int.")
        if beliefs is not None:
            if not isinstance(beliefs, BayesianBeliefs):
                raise TypeError("beliefs must be a BayesianBeliefs configuration.")
            if interpolation != 'linear':
                raise ValueError("Bayesian belief grids use linear interpolation to preserve transition probabilities.")
        self.beliefs = beliefs
        self.model = model
        self.discount_factor = float(discount_factor)
        self.grid_points = grid_points
        self.flow_grid_points = flow_grid_points
        self.quadrature_nodes = quadrature_nodes
        self.grid_sds = float(grid_sds)
        self.grid_extension = float(grid_extension)
        self.bellman_tol = float(bellman_tol)
        self.bellman_max_iterations = bellman_max_iterations
        self.inclusive_value_tol = float(inclusive_value_tol)
        self.inclusive_value_max_evaluations = inclusive_value_max_evaluations
        self.finite_differences_epsilon = float(finite_differences_epsilon)
        self.share_inversion = share_inversion
        self.interpolation = interpolation
        self.ar1_slope_bound = None if ar1_slope_bound is None else float(ar1_slope_bound)
        self.exit_hazard = float(exit_hazard)
        self.burn_in_periods = int(burn_in_periods)

        # with repeat purchases and value functions at exact flow utilities, implicit derivatives linearize the model
        #   once at the solution (see dynamic_factored.py) unless this is False, in which case (as when that fails) the
        #   products in GMRES are finite differences of the share map
        self.factored_derivatives = beliefs is None and exit_hazard == 0 and burn_in_periods == 0

        # Gauss-Hermite nodes and weights for a standard normal innovation
        nodes, weights = np.polynomial.hermite_e.hermegauss(quadrature_nodes)
        self.nodes = nodes.astype(options.dtype)
        self.node_weights = (weights / weights.sum()).astype(options.dtype)


class PanelStructure(object):
    """Indices and market-level data for one panel of markets, which are ordered by period."""

    market_ids: Array
    product_indices: Array
    starts: Array
    period_index: Array
    market_sizes: Array
    entrants: Array
    weights: Array

    def __init__(
            self, market_ids: Array, product_indices: Array, starts: Array, period_index: Array,
            market_sizes: Array, entrants: Array, weights: Array) -> None:
        """Store the structure."""
        self.market_ids = market_ids
        self.product_indices = product_indices
        self.starts = starts
        self.period_index = period_index
        self.market_sizes = market_sizes
        self.entrants = entrants
        self.weights = weights

    @property
    def T(self) -> int:
        """Number of periods in the panel."""
        return self.market_ids.size


def fit_ar1(w: Array, slope_bound: Optional[float] = None) -> Tuple[Array, Array, Array]:
    """For each type (column of the T x I matrix w), regress w_t+1 on a constant and w_t with OLS. If slope_bound
    is specified (e.g., 0.95), clip gamma1 to [-slope_bound, slope_bound] and refit gamma0 and the residual SD.
    """
    x, y = w[:-1], w[1:]
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    x_deviations = x - x_mean
    sxx = (x_deviations**2).sum(axis=0)
    sxy = (x_deviations * (y - y_mean)).sum(axis=0)
    degenerate = sxx <= 1e-14 * np.maximum(1, (x**2).sum(axis=0))
    gamma1 = np.where(degenerate, 0, sxy / np.where(degenerate, 1, sxx))
    if slope_bound is not None:
        gamma1 = np.clip(gamma1, -slope_bound, slope_bound)
    gamma0 = y_mean - gamma1 * x_mean
    residuals = y - gamma0 - gamma1 * x
    variance = (residuals**2).sum(axis=0) / max(w.shape[0] - 3, 1)
    return gamma0, gamma1, np.sqrt(np.maximum(variance, MIN_INNOVATION_SD**2))


def build_grids(w: Array, gamma0: Array, gamma1: Array, sd: Array, settings: DynamicSettings) -> Tuple[Array, Array]:
    """Choose a uniform grid of inclusive values for each type. Return the lower bounds and steps.

    The grid covers the observed path, its one-step-ahead image, and grid_sds innovation standard deviations beyond
    both. For a stationary AR(1) the grid is extended toward the stationary mean (by up to grid_extension times the
    range of the observed path) so that the value function where the process is headed is computed rather than
    extrapolated. For a nonstationary AR(1), the grid is extended by grid_extension times the range on both sides.
    """
    c, extension = settings.grid_sds, settings.grid_extension
    w_min, w_max = w.min(axis=0), w.max(axis=0)
    image_min = np.minimum(gamma0 + gamma1 * w_min, gamma0 + gamma1 * w_max)
    image_max = np.maximum(gamma0 + gamma1 * w_min, gamma0 + gamma1 * w_max)
    lower = np.minimum(w_min, image_min) - c * sd
    upper = np.maximum(w_max, image_max) + c * sd
    span = np.maximum(w_max - w_min, sd)
    lower_cap = w_min - extension * span
    upper_cap = w_max + extension * span
    stationary = np.abs(gamma1) < 1
    with np.errstate(all='ignore'):
        mean = gamma0 / (1 - gamma1)
        stationary_sd = sd / np.sqrt(1 - gamma1**2)
    lower = np.where(
        stationary, np.minimum(lower, np.maximum(mean - c * stationary_sd, lower_cap)), np.minimum(lower, lower_cap)
    )
    upper = np.where(
        stationary, np.maximum(upper, np.minimum(mean + c * stationary_sd, upper_cap)), np.maximum(upper, upper_cap)
    )
    return lower, (upper - lower) / (settings.grid_points - 1)


def compute_caps(gamma1: Array, settings: DynamicSettings) -> Array:
    """Choose, for each type, the largest position on its grid of inclusive values at which values are evaluated: no
    limit (linear extrapolation above the grid) if beta gamma1 <= 1 - CAP_TRANSITION, the top of the grid if
    beta gamma1 >= 1, and in between a limit that falls continuously from infinity to the top of the grid:
    (S - 1) (1 + (1 - beta gamma1) / (beta gamma1 - 1 + CAP_TRANSITION)) positions, which is one grid width above the
    top halfway through the transition.

    When beta gamma1 >= 1, expected values grow faster than they are discounted, so values are infinite without a
    bound on the inclusive value, and the discretized Bellman operator with linear extrapolation is not a contraction.
    Bounding the inclusive value at the top of the grid keeps the problem well-defined. Near beta gamma1 = 1, values
    with linear extrapolation become very large, and a hard switch to the bound made the map from inclusive values to
    the inclusive values that they imply discontinuous in the AR(1) slope: in a test, a type's fitted slope cycled
    between 0.95 and 1.05 under plain iteration, and the quasi-Newton solver did not converge, while with the
    continuous limit it converged at a slope of 1.003.

    Linear extrapolation can also make the discretized equations unsolvable when beta gamma1 is just below one (in a
    test, 0.9999 failed with 1,000 Newton iterations), so types whose equations are not solved with a limit above the
    top of the grid are solved again with the limit at the top (see BELLMAN_CHECK_TOL).
    """
    S = settings.grid_points
    product = settings.discount_factor * gamma1
    with np.errstate(divide='ignore', invalid='ignore'):
        transition = (S - 1) * (1 + (1 - product) / (product - 1 + CAP_TRANSITION))
    return np.where(product <= 1 - CAP_TRANSITION, np.inf, np.where(product >= 1, S - 1, transition))


def locate(points: Array, lower: Array, step: Array, S: int, cap: Optional[Array] = None) -> Tuple[Array, Array]:
    """Locate points (in an array whose first dimension is C) on C uniform grids of S points with lower bounds and
    steps. Return indices of the left grid points and interpolation fractions, which are zero below the grids (values
    are held constant) and above one above the grids (values are extrapolated linearly), unless positions are capped at
    C positions on the grids.
    """
    shape = (lower.size,) + (1,) * (points.ndim - 1)
    position = (points - lower.reshape(shape)) / step.reshape(shape)
    if cap is not None:
        position = np.minimum(position, cap.reshape(shape))
    index = np.clip(np.floor(position), 0, S - 2).astype(np.int64)
    return index, np.maximum(position - index, 0)


def locate_cubic(
        points: Array, lower: Array, step: Array, S: int, cap: Optional[Array] = None,
        derivative: bool = False) -> Tuple[Array, List[Array]]:
    """Locate points (in an array whose first dimension is C) on C uniform grids of S points with lower bounds and steps
    for cubic convolution (Keys, 1981, with a = -1/2). Return indices of the first of the four consecutive grid points
    that each point's value depends on, and a list of their four weights. If derivative is True, the weights are
    instead those of the derivative of values with respect to points in units of the step.

    Between two grid points, the interpolant is the cubic with the values of the function at both, and slopes equal to
    central differences of the values next to each, so its slope is continuous everywhere, and it reproduces quadratic
    functions. Beyond the grid, values are extrapolated as in locate (constant below it, linear above it, and constant
    above positions capped at C positions on the grids). At the first and last grid points, slopes equal those of the
    extrapolation (zero, and the slope of the last interval), so they are continuous there as well, except that the
    slope is zero above a cap.

    Weights sum to one, but the outer two can be negative (by up to 0.125 in total), unlike linear weights.
    """
    shape = (lower.size,) + (1,) * (points.ndim - 1)
    position = (points - lower.reshape(shape)) / step.reshape(shape)
    capped = None
    if cap is not None:
        bound = cap.reshape(shape)
        capped = position > bound
        position = np.minimum(position, bound)
    index = np.clip(np.floor(position), 0, S - 2).astype(np.int64)
    fraction = position - index
    below, above = fraction < 0, fraction > 1
    t = np.where(below | above, 0, fraction)
    if derivative:
        previous = ((4 - 3 * t) * t - 1) / 2
        left = (9 * t - 10) * t / 2
        right = ((8 - 9 * t) * t + 1) / 2
        following = (3 * t - 2) * t / 2
        outside = (np.zeros_like(t), -np.ones_like(t), np.ones_like(t))
    else:
        previous = ((2 - t) * t - 1) * t / 2
        left = ((3 * t - 5) * t * t + 2) / 2
        right = ((4 - 3 * t) * t + 1) * t / 2
        following = (t - 1) * t * t / 2
        outside = (np.zeros_like(t), 1 - fraction, fraction)
    if above.any():
        previous, left, right = (np.where(above, o, w) for o, w in zip(outside, (previous, left, right)))
        following = np.where(above, 0, following)
    if below.any():
        previous, right, following = (np.where(below, 0, w) for w in (previous, right, following))
        left = np.where(below, 0 if derivative else 1, left)
    if derivative and capped is not None and capped.any():
        previous, left, right, following = (np.where(capped, 0, w) for w in (previous, left, right, following))

    # the points before the first interval and after the last one are beyond the grid: values there mirror those inside
    #   it around the first grid point (so the slope is zero there), and continue those of the last interval
    first, last = index == 0, index == S - 2
    weights = [np.where(first, left, np.where(last, 0, previous)),
               np.where(first, right + previous, np.where(last, previous, left)),
               np.where(first, following, np.where(last, left - following, right)),
               np.where(first, 0, np.where(last, right + 2 * following, following))]
    return np.clip(index - 1, 0, S - 4), weights


def interpolate(
        values: Array, lower: Array, step: Array, points: Array, cap: Optional[Array] = None,
        interpolation: str = 'linear', derivative: bool = False) -> Array:
    """Interpolate the C x S values on uniform grids with C lower bounds and steps at the C x K points, linearly,
    extrapolating as in locate, or with cubic convolution (see locate_cubic). With the latter, derivatives with respect
    to points in units of the step can be computed instead.
    """
    if interpolation == 'cubic':
        first, weights = locate_cubic(points, lower, step, values.shape[1], cap, derivative)
        return sum(w * np.take_along_axis(values, first + k, axis=1) for k, w in enumerate(weights))
    index, fraction = locate(points, lower, step, values.shape[1], cap)
    left = np.take_along_axis(values, index, axis=1)
    right = np.take_along_axis(values, index + 1, axis=1)
    return left + fraction * (right - left)


def interpolate_rows(
        values: Array, lower: Array, step: Array, points: Array, rows: Optional[Array] = None,
        cap: Optional[Array] = None, interpolation: str = 'linear', derivative: bool = False) -> Array:
    """Interpolate the C x H x S values, which are H functions on each of C uniform grids with C lower bounds and
    steps, at points in an array whose first dimension is C and whose second dimension is H or one (or, if rows are
    specified, the number of rows), linearly, extrapolating as in locate, or with cubic convolution (see locate_cubic).
    With the latter, derivatives with respect to points in units of the step can be computed instead. Rows select which
    of the H functions to interpolate in each position of the second dimension. Returns values with the broadcast
    shape.
    """
    C, H, S = values.shape
    if rows is None:
        rows = np.arange(H)
    if interpolation == 'cubic':
        first, weights = locate_cubic(points, lower, step, S, cap, derivative)
        base = first + ((np.arange(C)[:, None] * H + rows[None, :]) * S)[:, :, None]
        flat = values.ravel()
        return sum(w * flat.take(base + k) for k, w in enumerate(weights))
    index, fraction = locate(points, lower, step, S, cap)
    base = index + ((np.arange(C)[:, None] * H + rows[None, :]) * S)[:, :, None]
    flat = values.ravel()
    left = flat.take(base)
    return left + fraction * (flat.take(base + 1) - left)


def build_transitions(
        grid: Array, lower: Array, step: Array, gamma0: Array, gamma1: Array, sd: Array, settings: DynamicSettings,
        cap: Optional[Array] = None) -> Array:
    """Build the C x S x S matrices that map values on the grid to expected values next period at each grid point,
    interpolating and extrapolating as in locate (or locate_cubic).
    """
    C, S = grid.shape
    points = (
        gamma0[:, None, None] + gamma1[:, None, None] * grid[:, :, None] + sd[:, None, None] * settings.nodes
    )
    if settings.interpolation == 'cubic':
        first, weights = locate_cubic(points, lower, step, S, cap)
        flat = (np.arange(C)[:, None, None] * S + np.arange(S)[None, :, None]) * S + first
        return np.bincount(
            np.concatenate([(flat + k).ravel() for k in range(4)]),
            np.concatenate([(settings.node_weights * w).ravel() for w in weights]),
            minlength=C * S * S,
        ).reshape(C, S, S)
    index, fraction = locate(points, lower, step, S, cap)
    flat = (np.arange(C)[:, None, None] * S + np.arange(S)[None, :, None]) * S + index
    left_weights = settings.node_weights * (1 - fraction)
    right_weights = settings.node_weights * fraction
    transitions = np.bincount(
        np.concatenate((flat.ravel(), flat.ravel() + 1)),
        np.concatenate((left_weights.ravel(), right_weights.ravel())),
        minlength=C * S * S,
    )
    return transitions.reshape(C, S, S)


def solve_bellman(
        grid: Array, transitions: Array, initial: Array, settings: DynamicSettings) -> Tuple[Array, int, bool]:
    """Solve V = log(exp(grid) + exp(beta P V)) for each of C types with Newton's method. Iteration stops when the
    largest Newton step is below the tolerance (relative to the largest value), which, because convergence is
    quadratic, makes the returned values accurate to about machine precision, or, without a Newton step, when the
    residual is below the tolerance times one minus the discount factor, which bounds the error by the tolerance.
    (Stopping when the residual is below the tolerance would leave errors of up to the residual divided by one minus
    the discount factor.)
    """
    beta = settings.discount_factor
    V = initial
    identity = np.eye(grid.shape[1], dtype=options.dtype)
    for iteration in range(1, settings.bellman_max_iterations + 1):
        continuation = beta * np.matmul(transitions, V[:, :, None])[:, :, 0]
        updated = np.logaddexp(grid, continuation)
        residual = V - updated
        scale = settings.bellman_tol * max(1, np.abs(updated).max())
        if np.abs(residual).max() < (1 - beta) * scale:
            return updated, iteration, True
        waiting = np.exp(continuation - updated)
        jacobian = identity - beta * waiting[:, :, None] * transitions
        step = np.linalg.solve(jacobian, residual[:, :, None])[:, :, 0]
        V = V - step
        if np.abs(step).max() < scale:
            return V, iteration, True
    return V, settings.bellman_max_iterations, False


def build_flow_grids(flows: Array, settings: DynamicSettings) -> Tuple[Array, Array]:
    """Choose a uniform grid of flow utilities for each type (column of the N_p x I flows) that covers zero (no product)
    and the flow utilities of all products in the panel. Return the lower bounds and steps.
    """
    lower = np.minimum(flows.min(axis=0), 0)
    upper = np.maximum(flows.max(axis=0), 0)
    padding = 1e-6 * np.maximum(upper - lower, 1)
    lower = lower - padding
    upper = upper + padding
    return lower, (upper - lower) / (settings.flow_grid_points - 1)


def interpolate_holdings(
        values: Array, lower: Array, step: Array, flow_lower: Array, flow_step: Array, flows: Array, points: Array,
        slopes: bool = False, cap: Optional[Array] = None) -> Any:
    """Interpolate the C x F x S values on grids of flow utilities and inclusive values at flow utilities and inclusive
    values in arrays whose first dimension is C and whose other dimensions broadcast against each other (for example,
    C x H x 1 flow utilities and C x 1 x L inclusive values give C x H x L values). Interpolation is bilinear, with
    extrapolation in inclusive values as in locate (and linear extrapolation in flow utilities). If slopes is True,
    also return the derivatives of the interpolated values with respect to flow utilities.
    """
    C, F, S = values.shape
    shape = (C,) + (1,) * (flows.ndim - 1)
    flow_position = (flows - flow_lower.reshape(shape)) / flow_step.reshape(shape)
    flow_index = np.clip(np.floor(flow_position), 0, F - 2).astype(np.int64)
    flow_fraction = flow_position - flow_index
    index, fraction = locate(points, lower, step, S, cap)
    base = flow_index * S + index + (np.arange(C) * F * S).reshape(shape)
    flat = values.ravel()
    low = flat.take(base)
    low += fraction * (flat.take(base + 1) - low)
    high = flat.take(base + S)
    high += fraction * (flat.take(base + S + 1) - high)
    interpolated = low + flow_fraction * (high - low)
    if slopes:
        return interpolated, (high - low) / flow_step.reshape(shape)
    return interpolated


def interpolate_flows(
        values: Array, flow_lower: Array, flow_step: Array, flows: Array, periods: Optional[Array] = None,
        widths: Optional[Array] = None) -> Any:
    """Linearly interpolate the C x F x T values, which are functions of flow utilities on C uniform grids, at the
    C x H flow utilities, extrapolating linearly as in interpolate_holdings. If periods are specified, return the C x H
    values in the period of each of the H positions. Otherwise, return a list of T arrays, where array t has the
    C x widths[t] values in period t at the first widths[t] flow utilities.

    Bilinear interpolation is linear in flow utilities with weights that do not depend on inclusive values, so
    expectations over next period's inclusive values can be taken on the grid of flow utilities first, and then
    interpolated with this function. This gives the same expected values as interpolate_holdings at every node
    followed by quadrature, with far fewer interpolations when there are many holdings.
    """
    C, F, T = values.shape
    position = (flows - flow_lower[:, None]) / flow_step[:, None]
    index = np.clip(np.floor(position), 0, F - 2).astype(np.int64)
    fraction = position - index
    if periods is not None:
        types = np.arange(C)[:, None]
        low = values[types, index, periods[None, :]]
        high = values[types, index + 1, periods[None, :]]
        return low + fraction * (high - low)

    # gather from the contiguous values of each period
    assert widths is not None
    by_period = np.ascontiguousarray(values.transpose(2, 0, 1)).reshape(T, C * F)
    low_index = np.arange(C)[:, None] * F + index
    high_index = low_index + 1
    interpolated = []
    for t, width in enumerate(widths):
        low = by_period[t].take(low_index[:, :width])
        high = by_period[t].take(high_index[:, :width])
        interpolated.append(low + fraction[:, :width] * (high - low))
    return interpolated


def find_unsolved_bellman(
        V: Array, grid: Array, transitions: Array, beta: float, flow_nodes: Optional[Array] = None,
        exit_hazard: float = 0.0) -> Array:
    """Find the types (the first dimension of the C x S values of solve_bellman, or of the C x F x S values of
    solve_holdings_bellman with their flow utilities) whose values are not finite or do not solve their Bellman
    equations to BELLMAN_CHECK_TOL, relative to the largest absolute value.
    """
    C = V.shape[0]
    with np.errstate(all='ignore'):
        if flow_nodes is None:
            updated = np.logaddexp(grid, beta * np.matmul(transitions, V[:, :, None])[:, :, 0])
        else:
            ev = np.matmul(V, transitions.transpose(0, 2, 1))
            if exit_hazard > 0 and ev.shape[1] > 1:
                ev = np.concatenate([ev[:, 0:1, :], (1.0 - exit_hazard) * ev[:, 1:, :] + exit_hazard * ev[:, 0:1, :]], axis=1)
            continuation = flow_nodes[:, :, None] + beta * ev
            updated = np.logaddexp(grid[:, None, :], continuation)
        residual = np.abs(V - updated).reshape(C, -1).max(axis=1)
        scale = np.maximum(1, np.abs(updated).reshape(C, -1).max(axis=1))
        return ~(residual <= BELLMAN_CHECK_TOL * scale)


def solve_holdings_bellman(
        grid: Array, flow_nodes: Array, transitions: Array, initial: Array, settings: DynamicSettings,
        slopes: bool = False, threads: int = 1, native: bool = False) -> Tuple[Array, Optional[Array], int, bool]:
    """Solve V_f = log(exp(grid) + exp(f + beta P V_f)) for each of C types and F flow utilities f (C x F) with
    Newton's method, stopping as in solve_bellman. Values are C x F x S. If slopes is True, also return the derivatives
    of the values with respect to f, which solve (I - beta K P) dV_f = K, where K is the diagonal matrix of
    probabilities of keeping the product. The same matrix is factorized for Newton steps, so derivatives are computed
    alongside them.

    The matrices of a Newton step are built and solved in chunks of types, on up to the specified number of threads.
    Each matrix is built and solved exactly as it would be in one batch, so results do not depend on the number of
    threads.

    If native is True and the compiled kernel is available, it is used instead (see solve_holdings_natively).
    """
    kappa = settings.exit_hazard
    if native and _native.get_library() is not None:
        return solve_holdings_natively(grid, flow_nodes, transitions, initial, settings, slopes, threads)
    beta = settings.discount_factor
    C = grid.shape[0]
    V = initial.copy()
    derivatives = None
    transposed = transitions.transpose(0, 2, 1)
    chunks = [slice(c[0], c[-1] + 1) for c in np.array_split(np.arange(C), min(C, 2 * threads)) if c.size > 0]

    def solve_newton_systems(keeping: Array, right: Array, disc: float) -> Array:
        """Solve (I - disc K P) y = right for each type and flow utility."""

        def solve_chunk(c: slice) -> Array:
            jacobian = disc * keeping[c, ..., None] * transitions[c, None]
            np.negative(jacobian, out=jacobian)
            jacobian.reshape(jacobian.shape[:-2] + (-1,))[..., ::jacobian.shape[-1] + 1] += 1
            return np.linalg.solve(jacobian, right[c])

        solutions = map_on_threads(solve_chunk, chunks, threads)
        return solutions[0] if len(solutions) == 1 else np.concatenate(solutions)

    if kappa == 0:
        for iteration in range(1, settings.bellman_max_iterations + 1):
            continuation = flow_nodes[:, :, None] + beta * np.matmul(V, transposed)
            updated = np.logaddexp(grid[:, None, :], continuation)
            residual = V - updated
            keeping = np.exp(continuation - updated)
            scale = settings.bellman_tol * max(1, np.abs(updated).max())
            done = np.abs(residual).max() < (1 - beta) * scale
            if done and not slopes:
                return updated, None, iteration, True
            if done:
                return updated, solve_newton_systems(keeping, keeping[..., None], beta)[..., 0], iteration, True
            if slopes:
                solution = solve_newton_systems(keeping, np.stack([residual, keeping], axis=-1), beta)
                step, derivatives = solution[..., 0], solution[..., 1]
            else:
                step = solve_newton_systems(keeping, residual[..., None], beta)[..., 0]
            V = V - step
            if np.abs(step).max() < scale:
                return V, derivatives, iteration, True
        return V, derivatives, settings.bellman_max_iterations, False

    # Exogenous replacement/exit hazard kappa > 0:
    #   h = 0 (no car): V_0 = log(exp(grid) + exp(beta * P V_0))
    #   h >= 1 (owned car): V_h = log(exp(grid) + exp(f_h + beta*kappa*P V_0 + beta*(1-kappa)*P V_h))
    V0 = V[:, 0:1, :]
    dV0 = None
    it0 = 0
    ok0 = False
    for iteration in range(1, settings.bellman_max_iterations + 1):
        it0 = iteration
        cont0 = flow_nodes[:, 0:1, None] + beta * np.matmul(V0, transposed)
        upd0 = np.logaddexp(grid[:, None, :], cont0)
        res0 = V0 - upd0
        keep0 = np.exp(cont0 - upd0)
        scale0 = settings.bellman_tol * max(1, np.abs(upd0).max())
        if np.abs(res0).max() < (1 - beta) * scale0:
            V0 = upd0
            if slopes:
                dV0 = solve_newton_systems(keep0, keep0[..., None], beta)[..., 0]
            ok0 = True
            break
        if slopes:
            sol0 = solve_newton_systems(keep0, np.stack([res0, keep0], axis=-1), beta)
            step0, dV0 = sol0[..., 0], sol0[..., 1]
        else:
            step0 = solve_newton_systems(keep0, res0[..., None], beta)[..., 0]
        V0 = V0 - step0
        if np.abs(step0).max() < scale0:
            ok0 = True
            break

    V[:, 0:1, :] = V0
    exit_shift = beta * kappa * np.matmul(V0, transposed)  # C x 1 x S
    b_eff = beta * (1.0 - kappa)
    if flow_nodes.shape[1] == 1:
        return V, dV0, it0, ok0

    Vh = V[:, 1:, :]
    dVh = None
    ith = 0
    okh = False
    if b_eff <= 1e-12:
        conth = flow_nodes[:, 1:, None] + exit_shift
        Vh = np.logaddexp(grid[:, None, :], conth)
        if slopes:
            dVh = np.exp(conth - Vh)
        ith = 1
        okh = True
    else:
        for iteration in range(1, settings.bellman_max_iterations + 1):
            ith = iteration
            conth = flow_nodes[:, 1:, None] + exit_shift + b_eff * np.matmul(Vh, transposed)
            updh = np.logaddexp(grid[:, None, :], conth)
            resh = Vh - updh
            keeph = np.exp(conth - updh)
            scaleh = settings.bellman_tol * max(1, np.abs(updh).max())
            if np.abs(resh).max() < (1 - b_eff) * scaleh:
                Vh = updh
                if slopes:
                    dVh = solve_newton_systems(keeph, keeph[..., None], b_eff)[..., 0]
                okh = True
                break
            if slopes:
                solh = solve_newton_systems(keeph, np.stack([resh, keeph], axis=-1), b_eff)
                steph, dVh = solh[..., 0], solh[..., 1]
            else:
                steph = solve_newton_systems(keeph, resh[..., None], b_eff)[..., 0]
            Vh = Vh - steph
            if np.abs(steph).max() < scaleh:
                okh = True
                break
    V[:, 1:, :] = Vh
    if slopes:
        assert dV0 is not None and dVh is not None
        derivatives = np.concatenate([dV0, dVh], axis=1)
    return V, derivatives, max(it0, ith), bool(ok0 and okh)


def solve_holdings_natively(
        grid: Array, flow_nodes: Array, transitions: Array, initial: Array, settings: DynamicSettings, slopes: bool,
        threads: int) -> Tuple[Array, Optional[Array], int, bool]:
    """Solve the Bellman equations of solve_holdings_bellman with the compiled kernel in _bellman.c, which solves each
    holding separately, with the same stopping rules applied to the holding's own residuals and steps, and reuses
    factorizations of Newton matrices while steps shrink quickly (see CHORD_REFACTOR_RATIO). On up to the specified
    number of threads, blocks of types (or, with few types, blocks of one type's holdings) are solved at once. Each
    holding is solved in the same way in any block, so results do not depend on the number of threads.
    """
    C, F, S = initial.shape
    grid = np.ascontiguousarray(grid, np.float64)
    flow_nodes = np.ascontiguousarray(flow_nodes, np.float64)
    transitions = np.ascontiguousarray(transitions, np.float64)
    V = np.array(initial, np.float64, order='C', copy=True)
    derivatives = np.empty_like(V) if slopes else None
    kappa = settings.exit_hazard
    beta = settings.discount_factor
    # For small native systems the scheduling cost can exceed all the LU work.
    # Limit automatic fan-out by the cubic cost of factoring C * F systems of order S.
    accelerated = options.unified_fast_paths and options.dynamic_solver_fast_paths
    if accelerated and options.dynamic_threads is None:
        threads = min(threads, max(1, C * F * S**3 // 2_000_000))
    tasks = 1 if threads <= 1 else 4 * threads

    if kappa == 0.0:
        if accelerated and tasks == 1:
            iterations, failures = _native.solve_holdings(
                grid, flow_nodes, transitions, V, derivatives, beta, settings.bellman_tol,
                settings.bellman_max_iterations, CHORD_REFACTOR_RATIO
            )
            return V, derivatives, iterations, failures == 0
        if tasks <= C:
            blocks = [(slice(b[0], b[-1] + 1), slice(None)) for b in np.array_split(np.arange(C), tasks) if b.size > 0]
        else:
            parts = min(F, -(-tasks // C))
            blocks = [
                (slice(c, c + 1), slice(h[0], h[-1] + 1)) for c in range(C) for h in np.array_split(np.arange(F), parts)
                if h.size > 0
            ]

        def solve_block(block: Tuple[slice, slice]) -> Tuple[int, int]:
            types, holdings = block
            return _native.solve_holdings(
                grid[types], flow_nodes[types, holdings], transitions[types], V[types, holdings],
                None if derivatives is None else derivatives[types, holdings], beta,
                settings.bellman_tol, settings.bellman_max_iterations, CHORD_REFACTOR_RATIO
            )

        outputs = map_on_threads(solve_block, blocks, threads)
        iterations = max(o[0] for o in outputs)
        failures = sum(o[1] for o in outputs)
        return V, derivatives, iterations, failures == 0

    # With exit_hazard kappa > 0: first solve outside holding h=0 (effective beta = beta, no shift)
    V0 = np.ascontiguousarray(V[:, 0:1, :], np.float64)
    dV0 = np.empty_like(V0) if slopes else None
    it0, fail0 = _native.solve_holdings(
        grid, np.ascontiguousarray(flow_nodes[:, 0:1], np.float64), transitions, V0, dV0,
        beta, settings.bellman_tol, settings.bellman_max_iterations, CHORD_REFACTOR_RATIO
    )
    V[:, 0:1, :] = V0
    if derivatives is not None:
        derivatives[:, 0:1, :] = dV0
    if F <= 1:
        return V, derivatives, it0, fail0 == 0

    # Shift for car holdings h >= 1: beta * kappa * (P @ V_0)
    ev0 = np.matmul(transitions, V0[:, 0, :, None])[:, :, 0]  # C x S
    shift = np.ascontiguousarray(beta * kappa * ev0, np.float64)
    beta_eff = beta * (1.0 - kappa)
    Vh = np.ascontiguousarray(V[:, 1:, :], np.float64)
    dVh = np.empty_like(Vh) if slopes else None
    Fh = F - 1
    if accelerated and tasks == 1:
        blocks = [(slice(None), slice(None))]
    elif tasks <= C:
        blocks = [(slice(b[0], b[-1] + 1), slice(None)) for b in np.array_split(np.arange(C), tasks) if b.size > 0]
    else:
        parts = min(Fh, -(-tasks // C))
        blocks = [
            (slice(c, c + 1), slice(h[0], h[-1] + 1)) for c in range(C) for h in np.array_split(np.arange(Fh), parts)
            if h.size > 0
        ]

    def solve_block_h(block: Tuple[slice, slice]) -> Tuple[int, int]:
        types, holdings = block
        return _native.solve_holdings(
            grid[types], flow_nodes[types, 1:][:, holdings], transitions[types], Vh[types, holdings],
            None if dVh is None else dVh[types, holdings], beta_eff,
            settings.bellman_tol, settings.bellman_max_iterations, CHORD_REFACTOR_RATIO, shift=shift[types]
        )

    outputs = map_on_threads(solve_block_h, blocks, threads)
    V[:, 1:, :] = Vh
    if derivatives is not None:
        derivatives[:, 1:, :] = dVh
    iterations = max(it0, max(o[0] for o in outputs))
    failures = fail0 + sum(o[1] for o in outputs)
    return V, derivatives, iterations, failures == 0


def update_jacobian(jacobian: Array, step: Array, change: Array) -> Array:
    """Update the I x T x T Jacobians of the map from each type's T inclusive values to those that they imply with
    Broyden's method, given the T x I step that was taken and the resulting T x I change in residuals (updated minus
    current inclusive values). Types whose step is too small for the secant condition to be informative are skipped.
    """
    s = step.T
    y = change.T + s
    norms = (s**2).sum(axis=1)
    informative = norms > INCLUSIVE_VALUE_EPSILON**2 * 1e-4
    if informative.any():
        correction = (y - np.einsum('itk,ik->it', jacobian, s)) / np.where(informative, norms, 1)[:, None]
        jacobian = jacobian.copy()
        jacobian[informative] += correction[informative][:, :, None] * s[informative][:, None, :]
    return jacobian


def compute_logsumexp(values: Array, starts: Array, period_index: Array) -> Array:
    """Compute log sum exp of the N_p x I values within each period, giving T x I inclusive values."""
    maximum = np.maximum.reduceat(values, starts, axis=0)
    return maximum + np.log(np.add.reduceat(np.exp(values - maximum[period_index]), starts, axis=0))


class PanelInputs(object):
    """Data of one panel that do not depend on parameters. A panel's utilities are computed from them when it is built,
    which with a process pool is in a worker process, so only these compact arrays are sent to workers (instead of
    utilities of every product and agent at every perturbation of the parameters).
    """

    panel_id: Hashable
    structure: PanelStructure
    settings: DynamicSettings
    rc_types: List[str]
    purchase_X1_index: Array
    purchase_X2_index: Array
    X2: List[Array]
    purchase_X1: List[Array]
    nodes: List[Array]
    demographics: List[Array]
    log_shares: Array
    supply: bool
    X1_price_derivatives: List[Array]
    X2_price_derivatives: List[Array]
    firm_codes: List[Optional[Array]]
    ownership: List[Optional[Array]]
    groups: List[Hashable]
    group_indices: List[Array]
    group_weights: List[float]

    def __init__(self, problem: Any, panel_id: Hashable) -> None:
        """Collect the panel's product characteristics, agents, and shares in each period."""
        self.panel_id = panel_id
        self.structure = problem._dynamic_panels[panel_id]
        self.settings = problem._dynamics
        self.rc_types = list(problem.rc_types)
        self.purchase_X1_index = problem._purchase_X1_index
        self.purchase_X2_index = problem._purchase_X2_index
        self.X2 = []
        self.purchase_X1 = []
        self.nodes = []
        self.demographics = []
        for t in self.structure.market_ids:
            product_indices = problem._product_market_indices[t]
            agent_indices = problem._agent_market_indices[t]
            self.X2.append(problem.products.X2[product_indices])
            if problem._purchase_X1 is not None:
                # purchase-only terms in X1 are not absorbed (see DynamicProblem)
                self.purchase_X1.append(problem._purchase_X1[product_indices])
            self.nodes.append(problem.agents.nodes[agent_indices])
            self.demographics.append(problem.agents.demographics[agent_indices])
        self.log_shares = np.log(problem.products.shares[self.structure.product_indices].flatten())

        # with a supply side, derivatives of characteristics with respect to prices, ownership, and pricing groups
        self.supply = problem.K3 > 0
        self.X1_price_derivatives = []
        self.X2_price_derivatives = []
        self.firm_codes = []
        self.ownership = []
        self.groups = []
        self.group_indices = []
        self.group_weights = []
        self.group_sizes: Dict[Hashable, int] = {}
        if self.supply:
            for t in self.structure.market_ids:
                product_indices = problem._product_market_indices[t]
                J_t = product_indices.size
                self.X1_price_derivatives.append(problem._X1_price_derivatives[product_indices])
                self.X2_price_derivatives.append(problem._X2_price_derivatives[product_indices])
                if problem.products.ownership.shape[1] > 0:
                    self.firm_codes.append(None)
                    self.ownership.append(problem.products.ownership[product_indices][:, :J_t].astype(options.dtype))
                else:
                    firm_ids = problem.products.firm_ids[product_indices, 0]
                    self.firm_codes.append(np.unique(firm_ids, return_inverse=True)[1].flatten().astype(np.int64))
                    self.ownership.append(None)
                self.groups.append(problem._supply_market_groups[t])
                self.group_indices.append(problem._supply_indices[product_indices])
                self.group_weights.append(problem._supply_weights[t])
                self.group_sizes[self.groups[-1]] = problem._supply_J[self.groups[-1]]

    def compute_random_coefficients(self, period: int, sigma: Array, pi: Array) -> Array:
        """Compute the K2 x I random coefficients in a period, as Market.compute_random_coefficients does."""
        coefficients = sigma @ self.nodes[period].T
        if self.demographics[period].shape[1] > 0:
            coefficients = coefficients + pi @ self.demographics[period].T
        for k, rc_type in enumerate(self.rc_types):
            if rc_type == 'log':
                coefficients[k] = np.exp(coefficients[k])
            elif rc_type == 'logit':
                coefficients[k] = scipy.special.expit(coefficients[k])
            else:
                assert rc_type == 'linear'
        return coefficients


class DynamicPanel(object):
    """Consumers' dynamic problem in one panel of markets, given the nonlinear parameters."""

    panel_id: Hashable
    structure: PanelStructure
    settings: DynamicSettings
    mu: Array
    purchase: Optional[Array]
    log_shares: Array
    I: int
    bellman_failures: int
    bellman_failed_types: Optional[Array]
    bellman_iterations: int
    threads: int
    native: bool
    price_derivatives: Optional[Array]
    _warm: Optional[Tuple[Array, ...]]

    def __init__(self, inputs: 'PanelInputs', sigma: Array, pi: Array, beta: Optional[Array] = None) -> None:
        """Compute agent-specific utilities in each period of the panel and, with repeat purchases, their
        purchase-only parts.
        """
        self.panel_id = inputs.panel_id
        self.structure = inputs.structure
        self.settings = inputs.settings
        mu_list = []
        purchase_list = []
        derivatives_list = []
        for period in range(self.structure.T):
            with np.errstate(all='ignore'):
                coefficients = inputs.compute_random_coefficients(period, sigma, pi)
            X2 = inputs.X2[period]
            mu_list.append(X2 @ coefficients)
            if inputs.supply and beta is not None:
                # derivatives of utilities with respect to prices, as in Market.compute_utility_derivatives (only
                #   needed for the supply side, which requires the price coefficient)
                derivatives_t = inputs.X1_price_derivatives[period] @ np.nan_to_num(beta)
                derivatives_list.append(derivatives_t + inputs.X2_price_derivatives[period] @ coefficients)
            if self.settings.model == 'repurchase':
                purchase_t = np.zeros_like(mu_list[-1])
                if inputs.purchase_X1_index.any():
                    # raw values of purchase-only terms, not the absorbed ones in X1
                    assert beta is not None and np.isfinite(beta[inputs.purchase_X1_index]).all()
                    purchase_t += inputs.purchase_X1[period] @ beta[inputs.purchase_X1_index]
                if inputs.purchase_X2_index.any():
                    purchase_t += X2[:, inputs.purchase_X2_index] @ coefficients[inputs.purchase_X2_index]
                purchase_list.append(purchase_t)
        self.mu = np.vstack(mu_list)
        self.purchase = np.vstack(purchase_list) if purchase_list else None
        self.price_derivatives = np.vstack(derivatives_list) if derivatives_list else None
        self.I = self.mu.shape[1]
        self.log_shares = inputs.log_shares
        self.bellman_failures = 0
        self.bellman_failed_types = None
        self.bellman_iterations = 0
        self.threads = 1
        self.native = bool(options.dynamic_native)
        self._warm = None

    def set_price_derivatives(
            self, inputs: 'PanelInputs', sigma: Array, pi: Array, beta: Array, X1_derivatives: List[Array],
            X2_derivatives: List[Array]) -> None:
        """Compute derivatives of utilities with respect to prices, as in __init__, from derivatives of X1 and X2 in
        each period, for post-estimation methods (which also need them without a supply side).
        """
        derivatives_list = []
        for period in range(self.structure.T):
            with np.errstate(all='ignore'):
                coefficients = inputs.compute_random_coefficients(period, sigma, pi)
            derivatives_t = X1_derivatives[period] @ np.nan_to_num(beta)
            derivatives_list.append(derivatives_t + X2_derivatives[period] @ coefficients)
        self.price_derivatives = np.vstack(derivatives_list)

    def compute_inclusive_values(self, delta: Array) -> Tuple[Array, Array]:
        """Compute the N_p x I utilities and the T x I logit inclusive values."""
        utilities = delta[:, None] + self.mu
        return utilities, compute_logsumexp(utilities, self.structure.starts, self.structure.period_index)

    def compute_expected_values(self, w: Array, belief_slopes: bool = False) -> Tuple[Array, Dict[str, Array]]:
        """Solve each type's value function given its T x I path of inclusive values and return the T x I expected
        values E[V_i(w') | w_it] along with the AR(1) parameters. If belief_slopes is True, also return their T x I
        derivatives with respect to w_it in the details (see compute_holding_values).
        """
        settings = self.settings
        if getattr(settings, 'beliefs', None) is not None:
            return bayesian_beliefs.one_time_values(self, w, belief_slopes)
        T, I = w.shape
        S = settings.grid_points
        gamma0, gamma1, sd = fit_ar1(w, settings.ar1_slope_bound)
        lower, step = build_grids(w, gamma0, gamma1, sd, settings)
        grid = lower[:, None] + step[:, None] * np.arange(S)
        cap = compute_caps(gamma1, settings)

        # start from the last solution, interpolated onto the new grids
        if self._warm is None:
            initial = np.logaddexp(grid, 0)
        else:
            initial = interpolate(*self._warm, grid)

        # solve the Bellman equation type by type in chunks that limit memory use (types whose equations cannot be
        #   solved with values extrapolated above the grid are solved again with values bounded at its top)
        failed = False
        self.bellman_failed_types = np.zeros(I, np.bool_)
        V = np.empty_like(grid)
        chunk = max(1, MAX_TRANSITION_ELEMENTS // (S * S))
        for begin in range(0, I, chunk):
            c = slice(begin, min(begin + chunk, I))
            transitions = build_transitions(
                grid[c], lower[c], step[c], gamma0[c], gamma1[c], sd[c], settings, cap[c]
            )
            V[c], iterations, converged = solve_bellman(grid[c], transitions, initial[c], settings)
            self.bellman_iterations = max(self.bellman_iterations, iterations)
            if not converged:
                unsolved = find_unsolved_bellman(V[c], grid[c], transitions, settings.discount_factor)
                if not unsolved.any():
                    unsolved[:] = True
                retry = begin + np.flatnonzero(unsolved & (cap[c] > S - 1))
                if retry.size > 0:
                    cap[retry] = S - 1
                    retry_transitions = build_transitions(
                        grid[retry], lower[retry], step[retry], gamma0[retry], gamma1[retry], sd[retry], settings,
                        cap[retry]
                    )
                    V[retry], iterations, converged = solve_bellman(
                        grid[retry], retry_transitions, np.logaddexp(grid[retry], 0), settings
                    )
                    self.bellman_iterations = max(self.bellman_iterations, iterations)
                    unsolved[retry - begin] = find_unsolved_bellman(
                        V[retry], grid[retry], retry_transitions, settings.discount_factor
                    )
                if unsolved.any():
                    self.bellman_failures += 1
                    self.bellman_failed_types[begin + np.flatnonzero(unsolved)] = True
                    failed = True
        if not failed:
            self._warm = (V, lower, step)

        # expected values at the observed inclusive values
        points = (gamma0 + gamma1 * w)[:, :, None] + sd[None, :, None] * settings.nodes  # T x I x Q
        points = points.transpose(1, 0, 2).reshape(I, -1)
        values = interpolate(V, lower, step, points, cap, settings.interpolation).reshape(I, T, -1)
        expected = (values * settings.node_weights).sum(axis=2).T
        details = {
            'gamma0': gamma0, 'gamma1': gamma1, 'innovation_sd': sd, 'grid_lower': lower, 'grid_upper': grid[:, -1],
        }
        if belief_slopes and settings.interpolation == 'cubic':
            slopes = interpolate(V, lower, step, points, cap, settings.interpolation, derivative=True).reshape(I, T, -1)
            details['belief_slopes'] = (slopes * settings.node_weights).sum(axis=2).T * (gamma1 / step)[None, :]
        elif belief_slopes:
            window = BELIEF_SLOPE_WINDOW * step
            shifted = [
                interpolate(V, lower, step, points + sign * window[:, None] / 2, cap).reshape(I, T, -1)
                for sign in (1, -1)
            ]
            differences = ((shifted[0] - shifted[1]) * settings.node_weights).sum(axis=2).T
            details['belief_slopes'] = differences * (gamma1 / window)[None, :]
        return expected, details

    def compute_holding_values(
            self, x: Array, flows: Array, own_only: bool = False, types: Optional[Array] = None,
            belief_slopes: bool = False) -> Tuple[
                Array, Optional[Array], Optional[List[Array]], Dict[str, Array]]:
        """With repeat purchases, solve each type's value function given its T x I path of inclusive values x and the
        N_p x I flow utilities of products. Expected values E[V_i(f_h, x') | x_it] are for holdings h = 0 (no product,
        f = 0) and h = 1 + p (product p, ordered as in the panel). Return four things:

        - The N_p x I expected values of holding each product from the period in which it is sold, E[V_i(f_ijt, x') |
          x_it], which are all that is needed to update inclusive values.
        - Their derivatives with respect to flow utilities.
        - A list of T arrays, where array t has the I x (1 + s_t) expected values in period t of the holdings that
          consumers can have when period t starts: no product and the s_t products sold in earlier periods. Other
          holdings have no mass in period t, so their values are not needed.
        - The AR(1) parameters.

        If own_only is True, the second and third are None, and derivatives are not computed.

        Without a grid of flow utilities (flow_grid_points is None), value functions are solved at the flow utility of
        each holding, so values are only interpolated over inclusive values. Otherwise, they are solved on a grid of
        flow utilities and interpolated bilinearly.

        If types are specified (indices of a subset of types), x and flows only have columns for these types, and only
        their value functions are solved (starting from, and updating, their last solutions).

        If belief_slopes is True (and own_only is False), the details also have the derivatives of the first and third
        outputs with respect to the inclusive value x_it in the period of each value, holding value functions and the
        parameters of beliefs fixed: x_it moves next period's expected inclusive values by gamma1, so the derivatives
        are gamma1 times expected derivatives of value functions in inclusive values. With linear interpolation, the
        derivatives of interpolated value functions are central differences over one grid step, which are continuous in
        inclusive values (the exact derivatives of linear interpolation jump at grid points). With cubic convolution,
        they are exact derivatives. These are 'own_belief_slopes' (N_p x I) and 'held_belief_slopes' (a list like the
        third output).
        """
        settings = self.settings
        beta = settings.discount_factor
        if getattr(settings, 'beliefs', None) is not None:
            return bayesian_beliefs.holding_values(self, x, flows, own_only, belief_slopes)
        T, I = x.shape
        S = settings.grid_points
        gamma0, gamma1, sd = fit_ar1(x, settings.ar1_slope_bound)
        lower, step = build_grids(x, gamma0, gamma1, sd, settings)
        grid = lower[:, None] + step[:, None] * np.arange(S)
        cap = compute_caps(gamma1, settings)
        has_burn = (settings.burn_in_periods > 0)
        if has_burn:
            end0 = int(self.structure.starts[1]) if T > 1 else flows.shape[0]
            f_pre = flows[:end0].mean(axis=0)
            holding_flows = np.column_stack((np.zeros(I), flows.T, f_pre))
            pre_row = flows.shape[0] + 1
        else:
            holding_flows = np.column_stack((np.zeros(I), flows.T))
            pre_row = -1
        exact = settings.flow_grid_points is None
        flow_lower: Optional[Array] = None
        flow_step: Optional[Array] = None
        if exact:
            flow_nodes = holding_flows
        else:
            flow_lower, flow_step = build_flow_grids(flows, settings)
            flow_nodes = flow_lower[:, None] + flow_step[:, None] * np.arange(settings.flow_grid_points)

        # start from the last solution, interpolated onto the new grids, or from keeping the held product forever
        warm = self._warm
        if warm is not None and types is not None:
            warm = tuple(None if a is None else a[types] for a in warm)
        if warm is None or warm[0].shape[:2] != flow_nodes.shape:
            initial = np.logaddexp(grid[:, None, :], flow_nodes[:, :, None] / (1 - beta))
        elif exact:
            initial = interpolate_rows(warm[0], warm[1], warm[2], grid[:, None, :])
        else:
            initial = interpolate_holdings(*warm, flow_nodes[:, :, None], grid[:, None, :])

        # solve the Bellman equations type by type in chunks that limit memory use (types whose equations cannot be
        #   solved with values extrapolated above the grid, which can happen when beta gamma1 is just below one, are
        #   solved again with values bounded at its top, as when beta gamma1 >= 1)
        failed = False
        self.bellman_failed_types = np.zeros(I, np.bool_)
        V = np.empty_like(initial)
        derivatives = None if own_only else np.empty_like(initial)
        native = self.native and _native.get_library() is not None
        chunk = I if native else max(1, MAX_TRANSITION_ELEMENTS // (flow_nodes.shape[1] * S * S))
        for begin in range(0, I, chunk):
            c = slice(begin, min(begin + chunk, I))
            transitions = build_transitions(
                grid[c], lower[c], step[c], gamma0[c], gamma1[c], sd[c], settings, cap[c]
            )
            V[c], derivatives_c, iterations, converged = solve_holdings_bellman(
                grid[c], flow_nodes[c], transitions, initial[c], settings, slopes=not own_only, threads=self.threads,
                native=native
            )
            if derivatives is not None:
                derivatives[c] = derivatives_c
            self.bellman_iterations = max(self.bellman_iterations, iterations)
            if not converged:
                unsolved = find_unsolved_bellman(V[c], grid[c], transitions, beta, flow_nodes[c], settings.exit_hazard)
                if not unsolved.any():
                    unsolved[:] = True
                retry = begin + np.flatnonzero(unsolved & (cap[c] > S - 1))
                if retry.size > 0:
                    cap[retry] = S - 1
                    retry_transitions = build_transitions(
                        grid[retry], lower[retry], step[retry], gamma0[retry], gamma1[retry], sd[retry], settings,
                        cap[retry]
                    )
                    V[retry], derivatives_r, iterations, converged = solve_holdings_bellman(
                        grid[retry], flow_nodes[retry], retry_transitions,
                        np.logaddexp(grid[retry][:, None, :], flow_nodes[retry][:, :, None] / (1 - beta)), settings,
                        slopes=not own_only, threads=self.threads, native=native
                    )
                    if derivatives is not None:
                        derivatives[retry] = derivatives_r
                    self.bellman_iterations = max(self.bellman_iterations, iterations)
                    unsolved[retry - begin] = find_unsolved_bellman(
                        V[retry], grid[retry], retry_transitions, beta, flow_nodes[retry]
                    )
                if unsolved.any():
                    self.bellman_failures += 1
                    self.bellman_failed_types[begin + np.flatnonzero(unsolved)] = True
                    failed = True
        if not failed:
            solution = (V, lower, step, flow_lower, flow_step)
            if types is None:
                self._warm = solution
            elif self._warm is not None and self._warm[0].shape[1:] == V.shape[1:]:
                updated_warm = []
                for last, new in zip(self._warm, solution):
                    if last is not None and new is not None:
                        last = last.copy()
                        last[types] = new
                    updated_warm.append(last)
                self._warm = tuple(updated_warm)
        details = {
            'gamma0': gamma0, 'gamma1': gamma1, 'innovation_sd': sd, 'grid_lower': lower, 'grid_upper': grid[:, -1],
        }
        if not exact:
            details.update({'flow_grid_lower': flow_lower, 'flow_grid_upper': flow_nodes[:, -1]})

        # inclusive values next period at the quadrature nodes, T x I x Q
        points = (gamma0 + gamma1 * x)[:, :, None] + sd[None, :, None] * settings.nodes
        period_index = self.structure.period_index
        widths = 1 + self.structure.starts

        def compute_belief_slopes() -> Dict[str, Any]:
            """Differentiate expected values with respect to this period's inclusive values (see above)."""
            if settings.interpolation == 'cubic':
                own_points = points[period_index].transpose(1, 0, 2)
                own_rows = 1 + np.arange(flows.shape[0])
                own_slopes = interpolate_rows(
                    V, lower, step, own_points, rows=own_rows, cap=cap, interpolation='cubic', derivative=True
                ) @ settings.node_weights
                held_slopes = [
                    interpolate_rows(
                        V, lower, step, points[t][:, None], rows=np.arange(width), cap=cap, interpolation='cubic',
                        derivative=True
                    ) @ settings.node_weights for t, width in enumerate(widths)
                ]
                scale = gamma1 / step
                out_bs = {
                    'own_belief_slopes': own_slopes.T * scale[None, :],
                    'held_belief_slopes': [s * scale[:, None] for s in held_slopes],
                }
                if has_burn:
                    pre_pts = points.transpose(1, 0, 2)
                    pre_sl = interpolate_rows(
                        V, lower, step, pre_pts, rows=np.full(T, pre_row, np.int64), cap=cap,
                        interpolation='cubic', derivative=True
                    ) @ settings.node_weights
                    out_bs['pre_belief_slopes'] = pre_sl.T * scale[None, :]
                return out_bs
            window = BELIEF_SLOPE_WINDOW * step
            own_values = []
            held_values = []
            pre_values = []
            for sign in (1, -1):
                shifted = points + sign * window[None, :, None] / 2
                if exact:
                    shifted_own = shifted[period_index].transpose(1, 0, 2)
                    rows = 1 + np.arange(flows.shape[0])
                    own_values.append(
                        (interpolate_rows(V, lower, step, shifted_own, rows=rows, cap=cap) @ settings.node_weights).T
                    )
                    held_values.append([
                        interpolate_rows(V, lower, step, shifted[t][:, None], rows=np.arange(w), cap=cap)
                        @ settings.node_weights for t, w in enumerate(widths)
                    ])
                    if has_burn:
                        sh_pre = shifted.transpose(1, 0, 2)
                        pre_values.append(
                            (interpolate_rows(V, lower, step, sh_pre, rows=np.full(T, pre_row, np.int64), cap=cap)
                             @ settings.node_weights).T
                        )
                else:
                    assert flow_lower is not None and flow_step is not None
                    shifted_grid = shifted.transpose(1, 0, 2).reshape(I, 1, -1)
                    expected = interpolate_rows(V, lower, step, shifted_grid, cap=cap)
                    expected = expected.reshape(I, flow_nodes.shape[1], T, -1) @ settings.node_weights
                    own_values.append(interpolate_flows(expected, flow_lower, flow_step, flows.T, period_index).T)
                    held_values.append(interpolate_flows(expected, flow_lower, flow_step, holding_flows, widths=widths))
            scale = gamma1 / window
            out_bs = {
                'own_belief_slopes': (own_values[0] - own_values[1]) * scale[None, :],
                'held_belief_slopes': [(p - m) * scale[:, None] for p, m in zip(held_values[0], held_values[1])],
            }
            if has_burn and exact:
                out_bs['pre_belief_slopes'] = (pre_values[0] - pre_values[1]) * scale[None, :]
            return out_bs

        if not exact:
            # with a grid of flow utilities, take expectations on the grid (I x F x T) and then interpolate them at the
            # flow utilities of holdings (see interpolate_flows)
            assert flow_lower is not None and flow_step is not None
            F = flow_nodes.shape[1]
            grid_points = points.transpose(1, 0, 2).reshape(I, 1, -1)
            grid_expected = interpolate_rows(V, lower, step, grid_points, cap=cap).reshape(I, F, T, -1)
            grid_expected = grid_expected @ settings.node_weights
            own = interpolate_flows(grid_expected, flow_lower, flow_step, flows.T, period_index).T
            if own_only:
                return own, None, None, details
            assert derivatives is not None
            grid_slopes = interpolate_rows(derivatives, lower, step, grid_points, cap=cap).reshape(I, F, T, -1)
            grid_slopes = grid_slopes @ settings.node_weights
            own_slopes = interpolate_flows(grid_slopes, flow_lower, flow_step, flows.T, period_index).T
            held = interpolate_flows(grid_expected, flow_lower, flow_step, holding_flows, widths=widths)
            if belief_slopes:
                details.update(compute_belief_slopes())
            return own, own_slopes, held, details

        # expected values of holding each product from the period in which it is sold
        own_points = points[period_index].transpose(1, 0, 2)  # I x N_p x Q
        own_rows = 1 + np.arange(flows.shape[0])
        kind = settings.interpolation
        own = interpolate_rows(V, lower, step, own_points, rows=own_rows, cap=cap, interpolation=kind)
        own = (own @ settings.node_weights).T
        if settings.exit_hazard > 0:
            ev0_pts = points.transpose(1, 0, 2)  # I x T x Q
            ev0 = interpolate_rows(V, lower, step, ev0_pts, rows=np.zeros(T, np.int64), cap=cap, interpolation=kind)
            details['ev0_by_t'] = (ev0 @ settings.node_weights).T
        if own_only:
            return own, None, None, details

        # their derivatives, and expected values of the holdings in each period
        assert derivatives is not None
        own_slopes = interpolate_rows(
            derivatives, lower, step, own_points, rows=own_rows, cap=cap, interpolation=kind
        )
        own_slopes = (own_slopes @ settings.node_weights).T
        held = []
        for t, width in enumerate(widths):
            values = interpolate_rows(
                V, lower, step, points[t][:, None], rows=np.arange(width), cap=cap, interpolation=kind
            )
            held.append(values @ settings.node_weights)
        if has_burn:
            pre_pts = points.transpose(1, 0, 2)
            pre_vals = interpolate_rows(
                V, lower, step, pre_pts, rows=np.full(T, pre_row, np.int64), cap=cap, interpolation=kind
            )
            details['pre_expected'] = (pre_vals @ settings.node_weights).T  # T x I
        if belief_slopes:
            details.update(compute_belief_slopes())
        return own, own_slopes, held, details

    def compute_shares(
            self, delta: Array, keep_details: bool = False, inclusive_values: Optional[Array] = None) -> Tuple[
                Array, Dict[str, Array]]:
        """Compute predicted market shares (sales divided by market size) for all products in the panel. With repeat
        purchases, inclusive values are solved for at the given delta unless they are specified.
        """
        if self.settings.model == 'one-time':
            return self.compute_one_time_shares(delta, keep_details)
        if inclusive_values is None:
            reuse = bayesian_beliefs.accelerated() and getattr(self.settings, 'beliefs', None) is not None
            inclusive_values, converged, _, outputs = self.solve_inclusive_values(
                delta, keep_details=keep_details and reuse
            )
            if not converged:
                raise exceptions.DeltaConvergenceError()
            if reuse:
                return outputs[0], outputs[3]
        shares, _, _, details = self.compute_repurchase_shares(delta, inclusive_values, keep_details)
        return shares, details

    def compute_one_time_shares(
            self, delta: Array, keep_details: bool = False, price_factors: bool = False) -> Tuple[
                Array, Dict[str, Any]]:
        """Compute one-time shares and optionally the factors of within-period price derivatives."""
        utilities, w = self.compute_inclusive_values(delta)
        if self.settings.discount_factor > 0:
            expected, details = self.compute_expected_values(w, belief_slopes=price_factors)
        else:
            expected, details = np.zeros_like(w), {}
        return self._one_time_outcomes(utilities, w, expected, details, keep_details, price_factors)

    def _one_time_outcomes(self, utilities, w, expected, details, keep_details, price_factors, potential=None):
        """Apply continuation values, optionally conditioning on a fixed incoming buyer mass."""
        structure = self.structure
        beta = self.settings.discount_factor
        period_index = structure.period_index
        continuation = beta * expected
        denominators = np.logaddexp(w, continuation)
        probabilities = np.exp(utilities - denominators[period_index])
        waiting = np.exp(continuation - denominators)

        # track the mass of each type that is still in the market
        if potential is None:
            potential = np.empty_like(w)
            potential[0] = structure.weights * structure.entrants[0]
            for t in range(1, structure.T):
                potential[t] = potential[t - 1] * waiting[t - 1] + structure.weights * structure.entrants[t]
        sales = (probabilities * potential[period_index]).sum(axis=1)
        shares = sales / structure.market_sizes[period_index]

        # derivatives of shares with respect to prices: a price changes the inclusive value w_it, which changes the
        #   value of buying relative to waiting, also through expectations of future inclusive values
        if price_factors:
            assert self.price_derivatives is not None
            slopes = details.pop('belief_slopes', None)
            buying = np.exp(w - denominators)
            responses = buying if slopes is None else buying + (1 - buying) * beta * slopes
            factors = []
            ends = np.r_[structure.starts[1:], structure.period_index.size]
            for t in range(structure.T):
                rows = slice(structure.starts[t], ends[t])
                bought = probabilities[rows] * potential[t]
                derivatives = self.price_derivatives[rows]
                size = structure.market_sizes[t]
                within = np.exp(utilities[rows] - w[t])
                factors.append((
                    (bought * derivatives).sum(axis=1) / size, -bought * responses[t] / size, within * derivatives
                ))
            details['price_factors'] = factors

        if keep_details:
            details.update({
                'inclusive_values': w,
                'expected_values': expected,
                'waiting_probabilities': waiting,
                'potential_buyers': potential,
                'probabilities': probabilities,
            })
        return shares, details

    def compute_repurchase_shares(
            self, delta: Array, x: Array, keep_details: bool = False, price_factors: bool = False) -> Tuple[
                Array, Array, Array, Dict[str, Any]]:
        """Compute predicted market shares with repeat purchases given the T x I inclusive values x that consumers use
        to form expectations. Also return the inclusive values implied by the resulting choice-specific values, which
        equal x at a solution, and an approximation to the derivative of each product's log share with respect to its
        own mean utility, which is one plus the discounted derivative of the expected value of holding the product with
        respect to its flow utility (averaged over buyers). A change in mean utility changes flow utility in every
        period that the product is held, so this derivative is far above one when consumers hold products for a long
        time, and it is used to scale updates of the mean utility.

        If price_factors is True, the details also have the derivatives of shares with respect to prices in each period
        (see compute_price_factors).
        """
        assert self.purchase is not None
        structure = self.structure
        beta = self.settings.discount_factor
        exit_hazard = self.settings.exit_hazard
        burn_in = self.settings.burn_in_periods
        starts, period_index = structure.starts, structure.period_index
        N, I, T = delta.size, self.I, structure.T
        utilities = delta[:, None] + self.mu
        flows = utilities - self.purchase
        details: Dict[str, Array] = {}
        held_expected: Optional[List[Array]] = None
        own_belief_slopes: Optional[Array] = None
        held_belief_slopes: Optional[List[Array]] = None
        pre_expected: Optional[Array] = None
        pre_belief_slopes: Optional[Array] = None
        if beta > 0:
            own_expected, own_slopes, held_expected, details = self.compute_holding_values(
                x, flows, belief_slopes=price_factors
            )
            own_belief_slopes = details.pop('own_belief_slopes', None)
            held_belief_slopes = details.pop('held_belief_slopes', None)
            pre_expected = details.pop('pre_expected', None)
            pre_belief_slopes = details.pop('pre_belief_slopes', None)
            assert own_slopes is not None and held_expected is not None
            if exit_hazard > 0:
                ev0_by_t = np.vstack([h[:, 0] for h in held_expected])  # T x I
                own_expected = (1.0 - exit_hazard) * own_expected + exit_hazard * ev0_by_t[period_index]
                own_slopes = (1.0 - exit_hazard) * own_slopes
                held_expected = [
                    np.c_[h[:, 0:1], (1.0 - exit_hazard) * h[:, 1:] + exit_hazard * h[:, 0:1]]
                    if h.shape[1] > 1 else h
                    for h in held_expected
                ]
                if pre_expected is not None:
                    pre_expected = (1.0 - exit_hazard) * pre_expected + exit_hazard * ev0_by_t
                if own_belief_slopes is not None and held_belief_slopes is not None:
                    bs0_by_t = np.vstack([hs[:, 0] for hs in held_belief_slopes])
                    own_belief_slopes = (1.0 - exit_hazard) * own_belief_slopes + exit_hazard * bs0_by_t[period_index]
                    held_belief_slopes = [
                        np.c_[hs[:, 0:1], (1.0 - exit_hazard) * hs[:, 1:] + exit_hazard * hs[:, 0:1]]
                        if hs.shape[1] > 1 else hs
                        for hs in held_belief_slopes
                    ]
                    if pre_belief_slopes is not None:
                        pre_belief_slopes = (1.0 - exit_hazard) * pre_belief_slopes + exit_hazard * bs0_by_t
            values = utilities + beta * own_expected
            own_sensitivities = 1 + beta * own_slopes
        else:
            values = utilities
            own_sensitivities = np.ones_like(utilities)
        x_new = compute_logsumexp(values, starts, period_index)

        # track the distribution of holdings of each type: h = 0 is no product and h = 1 + p is product p
        holding_flows = np.column_stack((np.zeros(I), flows.T))
        masses = np.zeros((I, N + 1), options.dtype)
        masses[:, 0] = structure.weights * structure.entrants[0]
        sales = np.zeros(N, options.dtype)
        sensitivities = np.ones(N, options.dtype)
        holdings = np.zeros((T, I, N + 1), options.dtype) if keep_details else None
        purchase_probabilities = np.zeros((T, I), options.dtype)
        buying_by_period = np.zeros((T, I), options.dtype)
        mass_exited = np.zeros(I, options.dtype)
        age_num_exited = np.zeros(I, options.dtype)
        # Pre-2012 stationary burn-in stock (burn_in_periods > 0, matching Gate D3 n_burn = 18)
        f_pre = np.zeros(I, options.dtype)
        burn_masses = np.zeros((I, max(burn_in, 1)), options.dtype)
        burn_ages = np.arange(1, max(burn_in, 1) + 1, dtype=options.dtype)
        mass_pre = np.zeros(I, options.dtype)
        if burn_in > 0:
            end0 = int(starts[1]) if T > 1 else N
            f_pre = flows[:end0].mean(axis=0)
            k0_init = (beta * held_expected[0][:, 0]) if held_expected is not None else np.zeros(I, options.dtype)
            kp_init = f_pre + (beta * pre_expected[0] if pre_expected is not None else 0.0)
            p0_init = 1.0 / (1.0 + np.exp(np.clip(k0_init - x_new[0], -700.0, 700.0)))
            pu_init = 1.0 / (1.0 + np.exp(np.clip(kp_init - x_new[0], -700.0, 700.0)))
            m_never = np.ones(I, options.dtype)
            m_ex = np.zeros(I, options.dtype)
            a_ex = np.zeros(I, options.dtype)
            b_m = np.zeros((I, burn_in), options.dtype)
            for _ in range(burn_in):
                b_tot = (m_never + m_ex) * p0_init + (b_m * pu_init[:, None]).sum(axis=1)
                m_never *= (1.0 - p0_init)
                m_ex *= (1.0 - p0_init)
                a_ex *= (1.0 - p0_init)
                surv = b_m * (1.0 - pu_init[:, None])
                nb = np.zeros_like(b_m)
                nb[:, 0] = b_tot
                if burn_in > 1:
                    nb[:, 1:-1] = surv[:, :-2]
                    nb[:, -1] = surv[:, -2] + surv[:, -1]
                else:
                    nb[:, 0] += surv[:, 0]
                m_ex += exit_hazard * nb.sum(axis=1)
                a_ex += exit_hazard * (nb * burn_ages[None, :]).sum(axis=1)
                b_m = (1.0 - exit_hazard) * nb
            scale0 = structure.weights * structure.entrants[0]
            masses[:, 0] = scale0 * (m_never + m_ex)
            mass_exited = scale0 * m_ex
            age_num_exited = scale0 * a_ex
            burn_masses = b_m * scale0[:, None]
            mass_pre = burn_masses.sum(axis=1)

        holding_months_by_period = np.full(T, np.nan, options.dtype)
        repeat_buyer_share_by_period = np.zeros(T, options.dtype)
        factors: List[Tuple[Array, Array, Array]] = []
        responses_converged = True
        ends = np.r_[starts[1:], N]
        for t in range(T):
            if holdings is not None:
                holdings[t] = masses
            rows = slice(starts[t], ends[t])
            width = 1 + starts[t]
            held = masses[:, :width]
            keep_values = holding_flows[:, :width]
            if held_expected is not None:
                keep_values = keep_values + beta * held_expected[t]

            differences = keep_values - x_new[t][:, None]
            worse = np.exp(-np.abs(differences))
            better_probabilities = 1 / (1 + worse)
            worse_probabilities = worse * better_probabilities
            keeping = differences >= 0
            keep_probabilities = np.where(keeping, better_probabilities, worse_probabilities)
            buy_probabilities = np.where(keeping, worse_probabilities, better_probabilities)

            buying = np.einsum('ih,ih->i', held, buy_probabilities)
            buy_pre = np.zeros(I, options.dtype)
            keep_pre_prob = np.zeros(I, options.dtype)
            buy_pre_prob = np.zeros(I, options.dtype)
            if burn_in > 0:
                kv_pre = f_pre + (beta * pre_expected[t] if pre_expected is not None else 0.0)
                diff_pre = kv_pre - x_new[t]
                w_pre = np.exp(-np.abs(diff_pre))
                bp_pre = 1.0 / (1.0 + w_pre)
                wp_pre = w_pre * bp_pre
                keep_pre_prob = np.where(diff_pre >= 0, bp_pre, wp_pre)
                buy_pre_prob = np.where(diff_pre >= 0, wp_pre, bp_pre)
                buy_pre = mass_pre * buy_pre_prob
                buying = buying + buy_pre

            if keep_details:
                tot_mass_t = held.sum(axis=1) + (mass_pre if burn_in > 0 else 0.0)
                buying_by_period[t] = buying
                purchase_probabilities[t] = buying / np.maximum(tot_mass_t, 1e-300)
                b_ex = mass_exited * buy_probabilities[:, 0]
                mean_age_ex = np.where(mass_exited > 1e-30, age_num_exited / np.maximum(mass_exited, 1e-30), 0.0)
                if width > 1:
                    ages_yr = (t - period_index[:starts[t]]).astype(options.dtype)
                    b_upg_mat = held[:, 1:] * buy_probabilities[:, 1:]
                    b_upg = b_upg_mat.sum(axis=1)
                    age_upg_num = (b_upg_mat * ages_yr[None, :]).sum(axis=1)
                else:
                    b_upg = np.zeros(I, options.dtype)
                    age_upg_num = np.zeros(I, options.dtype)
                if burn_in > 0:
                    b_upg = b_upg + buy_pre
                    age_upg_num = age_upg_num + (burn_masses * buy_pre_prob[:, None] * (burn_ages + t)[None, :]).sum(axis=1)
                tot_repeat = float((b_ex + b_upg).sum())
                tot_buy = float(buying.sum())
                repeat_buyer_share_by_period[t] = tot_repeat / max(tot_buy, 1e-300)
                if tot_repeat > 1e-30:
                    holding_months_by_period[t] = 12.0 * float((b_ex * mean_age_ex + age_upg_num).sum()) / tot_repeat

            choice = np.exp(values[rows] - x_new[t])
            bought = choice * buying
            sales[rows] = bought.sum(axis=1)
            sensitivities[rows] = (bought * own_sensitivities[rows]).sum(axis=1) / np.maximum(sales[rows], 1e-300)
            if price_factors:
                assert self.price_derivatives is not None
                derivatives = self.price_derivatives[rows]
                own_belief = 0 if own_belief_slopes is None else beta * own_belief_slopes[rows]
                held_belief = 0 if held_belief_slopes is None else beta * held_belief_slopes[t]
                kappa = 1 / (1 - (choice * own_belief).sum(axis=0))
                responses_converged &= bool(np.all(np.isfinite(kappa)) and np.all(kappa > 0))
                switching = (held * buy_probabilities * keep_probabilities * (1 - held_belief)).sum(axis=1)
                if burn_in > 0:
                    pre_bel = 0.0 if pre_belief_slopes is None else beta * pre_belief_slopes[t]
                    switching = switching + mass_pre * buy_pre_prob * keep_pre_prob * (1.0 - pre_bel)
                size = structure.market_sizes[t]
                factors.append((
                    (bought * derivatives).sum(axis=1) / size,
                    (bought * (own_belief - 1) + choice * switching) / size,
                    kappa * choice * derivatives,
                ))
            held *= keep_probabilities
            if keep_details:
                mass_exited *= keep_probabilities[:, 0]
                age_num_exited *= keep_probabilities[:, 0]
            if burn_in > 0:
                burn_masses *= keep_pre_prob[:, None]
                mass_pre = burn_masses.sum(axis=1)
            masses[:, 1 + rows.start:1 + rows.stop] += bought.T
            if exit_hazard > 0:
                stop_h = 1 + rows.stop
                if keep_details and stop_h > 1:
                    end_ages_yr = (t + 1 - period_index[:rows.stop]).astype(options.dtype)
                    ex_mass_i = exit_hazard * masses[:, 1:stop_h].sum(axis=1)
                    ex_age_i = exit_hazard * (masses[:, 1:stop_h] * end_ages_yr[None, :]).sum(axis=1)
                    mass_exited += ex_mass_i
                    age_num_exited += ex_age_i
                if exit_hazard >= 1.0:
                    masses[:, 0] += masses[:, 1:stop_h].sum(axis=1)
                    masses[:, 1:stop_h] = 0.0
                else:
                    masses[:, 0] += exit_hazard * masses[:, 1:stop_h].sum(axis=1)
                    masses[:, 1:stop_h] *= (1.0 - exit_hazard)
                if burn_in > 0:
                    if keep_details:
                        mass_exited += exit_hazard * mass_pre
                        age_num_exited += exit_hazard * (burn_masses * (burn_ages + t + 1)[None, :]).sum(axis=1)
                    masses[:, 0] += exit_hazard * mass_pre
                    burn_masses *= (1.0 - exit_hazard)
                    mass_pre = burn_masses.sum(axis=1)
            if t + 1 < T:
                masses[:, 0] += structure.weights * structure.entrants[t + 1]
        shares = sales / structure.market_sizes[period_index]

        if keep_details:
            details.update({
                'inclusive_values': x_new,
                'choice_values': values,
                'flow_utilities': flows,
                'purchase_probabilities': purchase_probabilities,
                'buying': buying_by_period,
                'holdings': holdings,
                'holding_months_by_period': holding_months_by_period,
                'repeat_buyer_share_by_period': repeat_buyer_share_by_period,
                'pre_2012_mass_final': mass_pre if burn_in > 0 else np.zeros(I, options.dtype),
            })
        if price_factors:
            details['price_factors'] = factors
            details['price_responses_converged'] = responses_converged
        return shares, x_new, np.maximum(sensitivities, 1), details

    def compute_price_factors(self, delta: Array, x: Optional[Array]) -> Tuple[List[Tuple[Array, Array, Array]], bool]:
        """Compute the derivatives of market shares with respect to prices of products sold in the same period, under
        period-by-period Bertrand pricing: holdings when the period starts, value functions, and the parameters of
        beliefs are fixed, but expectations of future inclusive values respond to this period's inclusive value through
        the AR(1) belief rule. For each period, return (d, L, R) such that the J_t x J_t matrix of derivatives of shares
        with respect to prices is ds_j / dp_k = d_j 1{j = k} + sum_i L_ji R_ki. Also return whether the response of
        inclusive values to prices is well-defined (kappa_i > 0 for all types, with repeat purchases).

        With repeat purchases, let q_ij be the probability of choosing product j when buying, a_ij the derivative of
        utility with respect to its price, c'_ij the derivative of the expected value of holding it with respect to
        x_it, b_ih the probability that a type-i consumer with holding h buys, and m_ih the mass of such consumers. Then
        dx_it = kappa_i sum_k q_ik a_ik dp_k with kappa_i = 1 / (1 - beta sum_j q_ij c'_ij), and

            ds_j / dp_k = [1{j = k} sum_i B_i q_ij a_ij
                           + sum_i (B_i q_ij (beta c'_ij - 1) + q_ij D_i) kappa_i q_ik a_ik] / M_t,

        in which B_i = sum_h m_ih b_ih is the mass of buyers and D_i = sum_h m_ih b_ih (1 - b_ih) (1 - beta c'_ih) is
        the derivative of B_i with respect to x_it (c'_ih for held products). With beta = 0 and one period, this is the
        static logit derivative.
        """
        if self.settings.model == 'one-time':
            details = self.compute_one_time_shares(delta, price_factors=True)[1]
            return details['price_factors'], True
        assert x is not None
        details = self.compute_repurchase_shares(delta, x, price_factors=True)[3]
        return details['price_factors'], details['price_responses_converged']

    def update_inclusive_values(self, delta: Array, x: Array, types: Optional[Array] = None) -> Array:
        """With repeat purchases, compute the T x I inclusive values implied by the value functions that consumers
        compute given the T x I inclusive values x. If types are specified, x only has columns for these types, and
        only their inclusive values are computed.
        """
        assert self.purchase is not None
        mu = self.mu if types is None else self.mu[:, types]
        purchase = self.purchase if types is None else self.purchase[:, types]
        utilities = delta[:, None] + mu
        if self.settings.discount_factor == 0:
            return compute_logsumexp(utilities, self.structure.starts, self.structure.period_index)
        expected, _, _, det = self.compute_holding_values(x, utilities - purchase, own_only=True, types=types)
        kap = self.settings.exit_hazard
        if kap > 0:
            expected = (1.0 - kap) * expected + kap * det['ev0_by_t'][self.structure.period_index]
        values = utilities + self.settings.discount_factor * expected
        return compute_logsumexp(values, self.structure.starts, self.structure.period_index)

    def compute_inclusive_value_jacobian(
            self, delta: Array, x: Array, updated: Array, types: Optional[Array] = None,
            project: Optional[Callable] = None) -> Array:
        """Compute the I x T x T Jacobians of the map from each type's inclusive values to those that they imply, given
        the updated inclusive values at x, with forward finite differences. Types are independent given delta, so
        perturbing the inclusive values of all types in one period at a time gives all Jacobians with T evaluations.
        If types are specified, x and updated only have columns for these types, and only their Jacobians are computed.
        """
        T, I = x.shape
        jacobian = np.empty((I, T, T), options.dtype)
        batch = None if project is None else project(x, types, INCLUSIVE_VALUE_EPSILON)
        for t in range(T):
            if batch is None:
                perturbed = x.copy()
                perturbed[t] += INCLUSIVE_VALUE_EPSILON
                implied = self.update_inclusive_values(delta, perturbed, types)
            else:
                implied = compute_logsumexp(batch[t], self.structure.starts, self.structure.period_index)
            jacobian[:, :, t] = ((implied - updated) / INCLUSIVE_VALUE_EPSILON).T
        return jacobian

    def initialize_delta(self) -> Array:
        """With repeat purchases, choose starting values for the mean utilities when there is no earlier solution. The
        logit inversion log s_jt - log s_0t is interpreted as the lifetime value of buying j relative to not buying,
        as if buyers kept the product forever, f_j / (1 - beta) - P_j, which gives the flow utility f_j and the mean
        utility f_j - P_j, where P_j is the average purchase-only part. (The logit inversion itself would be far off,
        since a change in mean utilities changes flow utilities in every period, so it has a large effect on values.)
        """
        structure = self.structure
        beta = self.settings.discount_factor
        shares = np.exp(self.log_shares)
        outside = 1 - np.add.reduceat(shares, structure.starts)[structure.period_index]
        logit = self.log_shares - np.log(np.maximum(outside, 1e-12))
        purchase = self.compute_average_purchase()
        return ((1 - beta) * (logit - purchase) + purchase)[:, None]

    def compute_average_purchase(self) -> Array:
        """With repeat purchases, compute the purchase-only part of utility of each product, averaged over types."""
        assert self.purchase is not None
        return self.purchase @ (self.structure.weights / self.structure.weights.sum())

    def initialize_inclusive_values(self, delta: Array) -> Array:
        """Choose starting values for the inclusive values of consumers who can repeat purchases: those of consumers
        who would keep each product forever after buying it.
        """
        assert self.purchase is not None
        utilities = delta[:, None] + self.mu
        flows = utilities - self.purchase
        values = utilities + self.settings.discount_factor * flows / (1 - self.settings.discount_factor)
        return compute_logsumexp(values, self.structure.starts, self.structure.period_index)

    def solve_inclusive_values(
            self, delta: Array, initial: Optional[Array] = None, jacobian: Optional[Array] = None,
            tol: Optional[float] = None, *, keep_details: bool = False, price_factors: bool = False
    ) -> Tuple[Array, bool, Optional[Array], Tuple[Any, ...]]:
        """With repeat purchases, solve for inclusive values that are consistent with the value functions they imply
        at fixed delta, starting from initial values if specified (or, for each type, from those of consumers who keep
        products forever, if these are closer to consistent).

        Plain iteration converges slowly (a shift in inclusive values passes almost fully through the option value of
        upgrading when the discount factor is close to one), so a quasi-Newton method is used: it starts from the
        block-diagonal finite-difference Jacobian of compute_inclusive_value_jacobian (or one passed from an earlier
        solve at nearby parameters) and updates it with Broyden's method after each step.

        Given delta, each type's implied inclusive values only depend on its own inclusive values, so types are solved
        separately (but evaluated together): a type's step is halved up to twice if it does not reduce that type's
        largest residual enough, and only types that have not converged are evaluated. After two consecutive failed
        steps of a type, its Jacobian is recomputed, and if its steps fail even with a fresh Jacobian (far from the
        solution, where the map is strongly nonlinear), it takes a few SQUAREM iterations before trying Newton steps
        again. (Solving all types at once let a single difficult type hold back all others, and every evaluation
        computed all types.)

        The tolerance is inclusive_value_tol unless a looser one is specified. Return the inclusive values, whether
        they converged, the last Jacobian, and the output of compute_repurchase_shares at the returned inclusive
        values.
        """
        settings = self.settings
        T, I = self.structure.T, self.I
        max_evaluations = settings.inclusive_value_max_evaluations
        tol = settings.inclusive_value_tol if tol is None else max(tol, settings.inclusive_value_tol)
        if jacobian is not None and jacobian.shape != (I, T, T):
            jacobian = None
        evaluations = 0
        initial_failures = self.bellman_failures
        with np.errstate(all='ignore'):
            project = bayesian_beliefs.prepare_inclusive(self, delta)

        def update(x: Array, types: Optional[Array] = None) -> Array:
            """Update the inclusive values of all types (or the specified ones, whose inclusive values are the columns
            of x), returning non-finite values for the types whose Bellman equations could not be solved.
            """
            nonlocal evaluations
            evaluations += 1
            failures = self.bellman_failures
            with np.errstate(all='ignore'):
                if project is not None:
                    return compute_logsumexp(project(x, types)[0], self.structure.starts, self.structure.period_index)
                updated = self.update_inclusive_values(delta, x, types)
            if self.bellman_failures > failures:
                failed_types = self.bellman_failed_types
                if failed_types is None or failed_types.shape != (updated.shape[1],):
                    updated = np.full_like(updated, np.nan)
                else:
                    updated[:, failed_types] = np.nan
            return updated

        def evaluate(x: Array, types: Optional[Array] = None) -> Tuple[Array, Array]:
            """Compute the residuals of all types (or the specified ones) at x and their largest absolute values
            (infinite where the residuals are not finite).
            """
            with np.errstate(invalid='ignore'):
                residual = update(x, types) - x
                norms = np.abs(residual).max(axis=0)
            norms[~np.isfinite(norms)] = np.inf
            return residual, norms

        def squarem(x: Array, types: Array, budget: int, target: float) -> Array:
            """Take SQUAREM iterations for the specified types (whose inclusive values are the columns of x) until
            their residual is below the target or the budget is used.

            Extrapolation is safeguarded: an extrapolated step (alpha < -1) is kept only if the residual at its end is
            no larger than at the start of its iteration. Otherwise iteration goes back to that iteration's second
            plain update, and alpha is limited to -1 (plain iteration), with the limit doubling after each iteration
            that does not increase the residual. Plain updates are always kept, since plain iteration converges but
            not monotonically in the largest residual. Without the safeguard, one step jumped from inclusive values of
            about 18 to about -2,400, where nobody upgrades, so the map returned the inclusive values of keeping
            products forever, which are the starting values, and the solver cycled through the same points until its
            budget was used.
            """
            used = 0
            alpha_max = np.inf
            check = None
            while used + 3 <= budget:
                x1 = update(x, types)
                used += 1
                r = x1 - x
                finite = np.isfinite(r).all()
                norm = np.abs(r).max() if finite else np.inf
                if norm < target:
                    return x1
                if check is not None:
                    start_norm, fallback = check
                    check = None
                    if norm > start_norm:
                        x = fallback
                        alpha_max = 1.0
                        continue
                    alpha_max *= 2
                if not finite:
                    return x
                x2 = update(x1, types)
                used += 1
                v = x2 - 2 * x1 + x
                if not np.isfinite(v).all():
                    return x1
                alpha = -min(max(np.sqrt((r**2).sum() / max((v**2).sum(), 1e-300)), 1.0), alpha_max)
                x3 = update(x - 2 * alpha * r + alpha**2 * v, types)
                used += 1
                if not np.isfinite(x3).all():
                    x = x2
                else:
                    x = x3
                    if alpha < -1:
                        check = (norm, x2)
            return x if check is None else check[1]

        # start from the given values or, for each type, from those of keeping products forever, whichever are closer
        #   to consistent
        x = initial
        if x is None or x.shape != (T, I) or not np.isfinite(x).all():
            x = self.initialize_inclusive_values(delta)
            residual, norms = evaluate(x)
        else:
            x = x.copy()
            residual, norms = evaluate(x)
            if norms.max() > 1:
                alternative = self.initialize_inclusive_values(delta)
                alternative_residual, alternative_norms = evaluate(alternative)
                better = alternative_norms < norms
                x[:, better] = alternative[:, better]
                residual[:, better] = alternative_residual[:, better]
                norms[better] = alternative_norms[better]

        identity = np.eye(T, dtype=options.dtype)
        fresh = np.zeros(I, np.bool_)
        rejections = np.zeros(I, np.int64)
        stale = np.zeros(I, np.bool_)
        if jacobian is None:
            stale[:] = True
        else:
            jacobian = jacobian.copy()
        while norms.max() > tol and evaluations < max_evaluations:
            active = norms > tol

            # compute Jacobians that are needed (all of them if there are none)
            recompute = stale & active if jacobian is not None else stale
            if recompute.any():
                types = np.flatnonzero(recompute)
                computed = self.compute_inclusive_value_jacobian(
                    delta, x[:, types], x[:, types] + residual[:, types], types, project
                )
                evaluations += T
                if jacobian is None:
                    jacobian = computed
                else:
                    jacobian[types] = computed
                fresh[types] = True
                rejections[types] = 0
                stale[types] = False
            try:
                step = np.linalg.solve(identity - jacobian, residual.T[:, :, None])[:, :, 0].T
            except np.linalg.LinAlgError:
                step = np.full_like(x, np.nan)

            # take the Newton step of each type that has not converged, halving it up to twice if it does not reduce
            #   the type's residual enough
            pending = active & np.isfinite(step).all(axis=0)
            accepted = np.zeros(I, np.bool_)
            for scale in [1.0, 0.5, 0.25]:
                if not pending.any() or evaluations >= max_evaluations:
                    break
                types = np.flatnonzero(pending)
                scaled_step = scale * step[:, types]
                candidate = x[:, types] + scaled_step
                candidate_residual, candidate_norms = evaluate(candidate, types)
                finite = np.isfinite(candidate_norms)
                if finite.any():
                    informative = types[finite]
                    jacobian[informative] = update_jacobian(
                        jacobian[informative], scaled_step[:, finite],
                        candidate_residual[:, finite] - residual[:, informative]
                    )
                required = np.maximum((1 - (1 - NEWTON_REDUCTION) * scale) * norms[types], tol)
                good = finite & (
                    (candidate_norms <= required) | (fresh[types] & (scale == 1) & (candidate_norms < norms[types]))
                )
                improved = types[good]
                x[:, improved] = candidate[:, good]
                residual[:, improved] = candidate_residual[:, good]
                norms[improved] = candidate_norms[good]
                accepted[improved] = True
                pending[improved] = False

            # count failures, and recompute Jacobians or take SQUAREM iterations for types that keep failing
            failed = active & ~accepted
            fresh[accepted] = False
            rejections[accepted] = 0
            rejections[failed & ~fresh] += 1
            hopeless = failed & fresh
            if hopeless.any():
                budget = min(60, max_evaluations - evaluations - 1)
                if budget < 3:
                    break
                types = np.flatnonzero(hopeless)
                x[:, types] = squarem(x[:, types], types, budget, max(tol, 0.1 * norms[types].max()))
                residual[:, types], norms[types] = evaluate(x[:, types], types)
                stale[types] = True

                # a type whose map cannot be evaluated at its inclusive values (because its Bellman equations cannot
                #   be solved there) cannot take any step, so iteration stops instead of using up the budget
                if not np.isfinite(norms[types]).all():
                    break
            stale |= active & (rejections > 1)

        # compute shares at the solution
        converged = norms.max() <= tol
        failures = self.bellman_failures
        with np.errstate(all='ignore'):
            outputs = self.compute_repurchase_shares(delta, x, keep_details=keep_details, price_factors=price_factors)
        if self.bellman_failures > failures or not np.isfinite(outputs[1]).all():
            converged = False

        # Bellman failures at rejected trial values do not matter, and a failure at the returned values means that
        #   inclusive values did not converge
        self.bellman_failures = initial_failures
        return x, converged, jacobian, outputs

    def differentiate(
            self, delta: Array, x: Optional[Array], perturbed: List[Tuple['DynamicPanel', 'DynamicPanel']],
            theta_step: float, initial_jacobian: Optional[Array] = None,
            directions: Optional[Array] = None) -> Tuple[Optional[Array], Optional[Array], int, List[Error]]:
        """Compute the N_p x P Jacobian of solved mean utilities with respect to the P parameters by implicit
        differentiation of the share equations F(delta, theta) = log s(delta, theta) - log S = 0, which gives the
        Jacobian as -F_delta^-1 F_theta, instead of solving for mean utilities at perturbed parameters.

        F_delta is not formed. Its products with vectors are central finite differences of the share map along the
        vector, and each column of the Jacobian is solved for with GMRES, preconditioned by the sensitivities of log
        shares to own mean utilities that also scale updates in the contraction, with restarts until the true relative
        residual is below IMPLICIT_GMRES_TOL (see the comment there). Columns start at the Jacobian of the last
        solution if it is specified.

        With repeat purchases, shares also depend on the inclusive values x that consumers use to form expectations,
        which solve x = G(delta, x) (see update_inclusive_values). Instead of solving for them again at every
        perturbed delta, this condition is linearized: a direction v in delta moves x by w = (I - G_x)^-1 G_delta v,
        so F_delta v is the directional derivative of the share map along (v, w), and similarly for parameters. G_x
        is block diagonal over types, with T x T blocks computed with central differences. Every evaluation is of the
        maps at given inclusive values, so there is no noise from solving for them, and each product needs four
        evaluations of value functions (two for G and two for the share map).

        The panels in perturbed are pairs of panels at parameters plus and minus theta_step / 2 in each of the P
        directions. Return the Jacobian, the T x I x P derivatives of inclusive values with respect to parameters
        (with repeat purchases), the number of products with F_delta, and errors.

        With repeat purchases, directions (N_p x P, if specified) are the changes in the purchase-only terms of X1
        per unit change in each parameter (nonzero for a price coefficient in theta). Parameters are differentiated
        with delta moving along these directions, so that flow utilities stay fixed, which gives the Jacobian of
        delta net of the directions (the Jacobian of xi, up to the other linear parameters in theta), and the
        directions are added back to the returned Jacobian. At fixed delta, a price coefficient changes flow
        utilities and inclusive values by much more than along the solution, and delta changes almost one-for-one
        with the purchase terms, so the Jacobian of xi is a small difference of large terms. Differentiating it
        directly avoids that loss of precision. On the small repeat-purchase test data, relative to finite differences
        at a step of 1e-5, the error of the price coefficient's column of the Jacobian of xi went from 7e-5 to 5e-7,
        that of the total derivatives of inclusive values (which the supply side uses) from 8e-5 to 4e-7, and that of
        the column of the Jacobian of omega from 2e-4 to 1e-6.
        """
        errors: List[Error] = []
        repurchase = self.settings.model == 'repurchase'
        if (repurchase and x is not None and getattr(self.settings, 'factored_derivatives', True)
                and self.settings.discount_factor > 0 and self.settings.flow_grid_points is None
                and self.settings.burn_in_periods == 0 and self.settings.exit_hazard == 0):
            factored_failures = self.bellman_failures
            factored_warm = self._warm
            try:
                with np.errstate(all='ignore'):
                    factored = FactoredGradient(self, delta.flatten(), x).differentiate(
                        perturbed, theta_step, directions, initial_jacobian
                    )
                if all(np.isfinite(a).all() for a in factored[:2]):
                    self.bellman_failures = factored_failures
                    return (*factored, errors)
            except (FactoredDerivativeError, ValueError, ArithmeticError, np.linalg.LinAlgError, MemoryError):
                pass
            self.bellman_failures = factored_failures
            self._warm = factored_warm
        step = IMPLICIT_STEP
        initial_failures = self.bellman_failures
        P = len(perturbed)
        N = delta.size
        identity: Optional[Array] = None
        inner_jacobian: Optional[Array] = None

        def residuals(panel: 'DynamicPanel', delta_value: Array, x_value: Optional[Array]) -> Tuple[Array, Array]:
            """Compute log share ratios F, and with repeat purchases, the sensitivities of log shares to own mean
            utilities, at given inclusive values.
            """
            with np.errstate(all='ignore'):
                if repurchase:
                    shares, _, sensitivities, _ = panel.compute_repurchase_shares(delta_value, x_value)
                else:
                    shares = panel.compute_one_time_shares(delta_value)[0]
                    sensitivities = np.ones_like(shares)
                return np.log(shares) - self.log_shares, sensitivities

        def implied(panel: 'DynamicPanel', delta_value: Array, x_value: Array) -> Array:
            """Compute the implied inclusive values G."""
            with np.errstate(all='ignore'):
                return panel.update_inclusive_values(delta_value, x_value)

        def solve_inner(right: Array) -> Array:
            """Solve (I - G_x) w = right for each type."""
            assert identity is not None and inner_jacobian is not None
            return np.linalg.solve(identity - inner_jacobian, right.T[:, :, None])[:, :, 0].T

        def failed() -> bool:
            """Whether a Bellman equation could not be solved."""
            return self.bellman_failures > initial_failures or any(
                p.bellman_failures > 0 for pair in perturbed for p in pair
            )

        # the preconditioner and, with repeat purchases, the Jacobian of implied inclusive values
        _, sensitivities = residuals(self, delta, x)
        if repurchase:
            assert x is not None
            T, I = x.shape
            identity = np.eye(T, dtype=options.dtype)
            inner_jacobian = np.empty((I, T, T), options.dtype)
            for t in range(T):
                plus = x.copy()
                minus = x.copy()
                plus[t] += step
                minus[t] -= step
                inner_jacobian[:, :, t] = ((implied(self, delta, plus) - implied(self, delta, minus)) / (2 * step)).T

        # derivatives of log share ratios with respect to parameters at fixed delta (with repeat purchases, inclusive
        #   values move with the parameters)
        right = np.zeros((N, P), options.dtype)
        theta_tangents = None if not repurchase else np.zeros((*x.shape, P), options.dtype)
        if directions is not None and (not repurchase or directions.shape != (N, P) or not np.any(directions)):
            directions = None
        for p, (plus_panel, minus_panel) in enumerate(perturbed):
            if repurchase:
                shift = 0 if directions is None else theta_step / 2 * directions[:, p]
                plus_delta = delta + shift
                minus_delta = delta - shift
                w = solve_inner(
                    (implied(plus_panel, plus_delta, x) - implied(minus_panel, minus_delta, x)) / theta_step
                )
                theta_tangents[..., p] = w
                plus_value = residuals(plus_panel, plus_delta, x + theta_step / 2 * w)[0]
                minus_value = residuals(minus_panel, minus_delta, x - theta_step / 2 * w)[0]
            else:
                plus_value = residuals(plus_panel, delta, None)[0]
                minus_value = residuals(minus_panel, delta, None)[0]
            right[:, p] = (plus_value - minus_value) / theta_step

        def tangent(v: Array) -> Tuple[float, Optional[Array]]:
            """Choose the step along a direction in delta and compute the direction of inclusive values."""
            h = step / max(np.abs(v).max(), 1e-300)
            if not repurchase:
                return h, None
            return h, solve_inner((implied(self, delta + h * v, x) - implied(self, delta - h * v, x)) / (2 * h))

        products = 0

        def apply(v: Array) -> Array:
            """Compute the product of F_delta with a vector."""
            nonlocal products
            products += 1
            v = np.asarray(v, options.dtype).flatten()
            if not np.any(v):
                return np.zeros_like(v)
            h, w = tangent(v)
            plus_x = None if w is None else x + h * w
            minus_x = None if w is None else x - h * w
            plus_value = residuals(self, delta + h * v, plus_x)[0]
            minus_value = residuals(self, delta - h * v, minus_x)[0]
            return (plus_value - minus_value) / (2 * h)

        if failed() or not np.isfinite(right).all() or not np.isfinite(sensitivities).all():
            self.bellman_failures = initial_failures
            return None, None, products, [exceptions.DynamicJacobianConvergenceError()]

        operator = scipy.sparse.linalg.LinearOperator((N, N), matvec=apply, dtype=options.dtype)
        preconditioner = scipy.sparse.linalg.LinearOperator(
            (N, N), matvec=lambda v: np.asarray(v).flatten() / sensitivities, dtype=options.dtype
        )
        jacobian = np.zeros((N, P), options.dtype)
        converged = True
        for p in range(P):
            initial = None
            if initial_jacobian is not None and initial_jacobian.shape == (N, P):
                initial = initial_jacobian[:, p] - (0 if directions is None else directions[:, p])
            if not np.any(right[:, p]):
                continue
            solution, info = scipy.sparse.linalg.gmres(
                operator, -right[:, p], x0=initial, rtol=IMPLICIT_GMRES_TOL, atol=0, restart=IMPLICIT_GMRES_MAX,
                maxiter=IMPLICIT_GMRES_CYCLES, M=preconditioner
            )
            jacobian[:, p] = solution
            converged &= info == 0 and np.isfinite(solution).all()

        # with repeat purchases, derivatives of inclusive values with respect to parameters, including through delta
        #   (net of the directions, along which the parameter derivatives were taken), and the Jacobian with the
        #   directions added back
        if repurchase and converged:
            for p in range(P):
                h, w = tangent(jacobian[:, p]) if np.any(jacobian[:, p]) else (0.0, np.zeros_like(x))
                theta_tangents[..., p] += w
        if directions is not None:
            jacobian += directions

        if not converged or failed():
            errors.append(exceptions.DynamicJacobianConvergenceError())
        self.bellman_failures = initial_failures
        return jacobian, theta_tangents, products, errors

    def solve(
            self, initial_delta: Optional[Array], iteration: Iteration, shares_bounds: Bounds,
            warm: Optional[WarmStart] = None, check_initial: bool = False) -> Tuple[
                Array, Array, SolverStats, Optional[WarmStart], List[Error]]:
        """Solve for the mean utilities in the panel that equate predicted and observed market shares.

        With repeat purchases, mean utilities start from initialize_delta if initial_delta is None. If check_initial is
        True, they start from whichever of initial_delta and initialize_delta has the smaller largest absolute log
        share ratio, with inclusive values solved to START_INNER_TOL (initialize_delta is not tried if the ratios of
        initial_delta are at most PREDICTED_START_TOL), and with the value functions solved at that start. Inclusive
        values are solved for at each value of the mean utilities, starting from the last solution (initially, the one
        in warm, if specified). If mean utilities converged, the solved inclusive values and their Jacobian are
        returned as the last element before errors, to start the next solve.

        With repeat purchases, value functions at exact flow utilities, and share_inversion 'joint', mean utilities,
        inclusive values, and value functions are first solved jointly (see dynamic_joint.py), starting from the
        inclusive values in warm and the last value functions if there are any (or else from initial_delta, or
        initialize_delta). The iteration above then starts from the solution, which it only polishes to its tolerances
        (in tests, with a few evaluations). If the joint mapping does not converge, it starts as it would without it.
        Reported evaluations and iterations include those of the joint mapping.
        """
        errors: List[Error] = []
        N = self.log_shares.size
        clipped_shares = np.zeros((N, 1), np.bool_)
        lower_bound, upper_bound = shares_bounds

        def clip(shares: Array) -> Array:
            """Clip shares and remember which ones were clipped."""
            nonlocal clipped_shares
            clipped_shares = ((shares < lower_bound) | (shares > upper_bound))[:, None]
            return np.clip(shares, lower_bound, upper_bound)

        solved: Optional[WarmStart] = None
        joint_evaluations = 0
        with single_threaded_blas():
            if self.settings.model == 'one-time':
                def contraction(x: Array, iterations: int, evaluations: int) -> ContractionResults:
                    """Update mean utilities by the log ratio of observed to predicted shares. If a Bellman equation
                    could not be solved, stop iterating by returning non-finite values (this typically happens when
                    mean utilities diverge because shares cannot be matched at the current parameters).
                    """
                    failures = self.bellman_failures
                    shares = clip(self.compute_one_time_shares(x.flatten())[0])
                    if self.bellman_failures > failures:
                        return np.full_like(x, np.nan), None, None
                    return x + (self.log_shares - np.log(shares))[:, None], None, None

                assert initial_delta is not None
                delta, stats = iteration._iterate(initial_delta, contraction)
            else:
                inclusive_values, jacobian = warm if warm is not None else (None, None)
                polishing = False
                if getattr(self.settings, 'share_inversion', 'joint') == 'joint' and JointMap.applies(self):
                    start_warm = self._warm
                    joint_delta = self.initialize_delta() if initial_delta is None else initial_delta
                    joint = JointMap(self).solve(joint_delta.flatten(), inclusive_values, start_warm)
                    joint_evaluations = joint.evaluations
                    if joint.converged:
                        initial_delta = joint.delta[:, None]
                        inclusive_values = joint.path
                        self._warm = joint.warm
                        check_initial = False
                        polishing = True
                    else:
                        self._warm = start_warm
                if initial_delta is None:
                    initial_delta = self.initialize_delta()
                elif check_initial:
                    # each start begins with the same value functions, and those of the chosen start are kept (solving
                    #   at the other start would otherwise leave its value functions as the starting point of Newton's
                    #   method in the delta iteration), and a predicted start that fits well is used without trying the
                    #   lifetime-logit start
                    best = np.inf
                    start_warm = self._warm
                    for candidate_delta in [initial_delta, None]:
                        if candidate_delta is None:
                            if best <= PREDICTED_START_TOL:
                                break
                            candidate_delta = self.initialize_delta()
                        self._warm = start_warm
                        candidate, converged, candidate_jacobian, outputs = self.solve_inclusive_values(
                            candidate_delta.flatten(), inclusive_values, jacobian, START_INNER_TOL
                        )
                        if not converged or not np.isfinite(candidate_delta).all():
                            continue
                        shares = np.clip(outputs[0], lower_bound, upper_bound)
                        candidate_error = np.abs(self.log_shares - np.log(shares)).max()
                        if candidate_error < best:
                            best = candidate_error
                            chosen = (candidate_delta, candidate, candidate_jacobian, self._warm)
                    if np.isfinite(best):
                        initial_delta, inclusive_values, jacobian, self._warm = chosen
                    else:
                        initial_delta = self.initialize_delta()
                        self._warm = start_warm
                # far from the solution, inclusive values are solved loosely at first, but after the joint mapping,
                #   they are solved to inclusive_value_tol from the first evaluation
                inner_failures = 0
                last_error = 0.0 if polishing else np.inf

                def contraction(x: Array, iterations: int, evaluations: int) -> ContractionResults:
                    """Solve for inclusive values at the current mean utilities, starting from the last solution, and
                    update mean utilities by the log ratio of observed to predicted shares (bounded in absolute value,
                    which keeps steps far from the solution from overshooting), scaled by the sensitivity of each log
                    share to its mean utility. Far from the solution, inclusive values are only solved to a tolerance
                    proportional to the last largest absolute log ratio, which tightens to inclusive_value_tol as mean
                    utilities converge. If inclusive values or a Bellman equation could not be solved, stop iterating
                    by returning non-finite values.
                    """
                    nonlocal inclusive_values, jacobian, inner_failures, last_error
                    candidate, converged, candidate_jacobian, outputs = self.solve_inclusive_values(
                        x.flatten(), inclusive_values, jacobian, INEXACT_INNER_FACTOR * last_error
                    )
                    if not converged:
                        inner_failures += 1
                        return np.full_like(x, np.nan), None, None
                    inclusive_values, jacobian = candidate, candidate_jacobian
                    shares, _, sensitivities, _ = outputs
                    shares = clip(shares)
                    log_ratios = self.log_shares - np.log(shares)
                    last_error = np.abs(log_ratios).max()
                    log_ratios = np.clip(log_ratios, -MAX_LOG_SHARE_STEP, MAX_LOG_SHARE_STEP)
                    return x + (log_ratios / sensitivities)[:, None], None, None

                def safeguarded_squarem(
                        initial: Array, wrapped: Any, iteration_callback: Any, max_evaluations: int, atol: float,
                        rtol: float, norm: Any, scheme: int, step_min: float, step_max: float,
                        step_factor: float) -> Tuple[Array, bool]:
                    """SQUAREM as in pyBLP's squarem_iterator, except that an acceleration step is rejected if it more
                    than doubles the largest absolute log share ratio of the major iteration's starting values, or if
                    shares cannot be computed there. Iteration then continues from the second plain step, with the
                    inclusive values that were solved before the acceleration step, and the bound on step lengths is
                    reset. Without this safeguard, the growing bound allowed steps of many times the bounded update
                    (log share ratios jumped from 8 to more than 100 on the BLP automobile data).
                    """
                    nonlocal inclusive_values, jacobian, inner_failures, last_error
                    initial_step_max = step_max
                    x = initial
                    evaluations = 0
                    while True:
                        x0, (x, weights) = x, wrapped(x)[:2]
                        if not all_finite(x, weights):
                            return x0, False
                        reference_error = last_error
                        g0 = x - x0
                        evaluations += 1
                        if evaluations >= max_evaluations or termination_check(x, g0, weights, atol, rtol, norm):
                            break
                        x1, (x, weights) = x, wrapped(x)[:2]
                        if not all_finite(x, weights):
                            return x1, False
                        g1 = x - x1
                        evaluations += 1
                        if evaluations >= max_evaluations or termination_check(x, g1, weights, atol, rtol, norm):
                            break

                        # compute and bound the step length as in squarem_iterator
                        r = g0
                        v = g1 - g0
                        with np.errstate(divide='ignore', invalid='ignore'):
                            if scheme == 1:
                                alpha = np.squeeze((r.T @ v) / (v.T @ v))
                            elif scheme == 2:
                                alpha = np.squeeze((r.T @ r) / (r.T @ v))
                            else:
                                alpha = -np.squeeze(np.sqrt((r.T @ r) / (v.T @ v)))
                        alpha = -np.maximum(step_min, np.minimum(step_max, -alpha))
                        if -alpha == step_max:
                            step_max *= step_factor
                        if -alpha == step_min and step_min < 0:
                            step_min *= step_factor

                        # take the acceleration step unless it makes shares fit much worse
                        x2 = x
                        saved = (inclusive_values, jacobian, inner_failures, last_error)
                        x3 = x0 - 2 * alpha * r + alpha**2 * v
                        x, weights = wrapped(x3)[:2]
                        evaluations += 1
                        iteration_callback()
                        threshold = max(SAFEGUARD_FACTOR * reference_error, SAFEGUARD_FLOOR)
                        if not all_finite(x, weights) or last_error > threshold:
                            inclusive_values, jacobian, inner_failures, last_error = saved
                            x = x2
                            step_max = initial_step_max
                            if evaluations >= max_evaluations:
                                break
                            continue
                        if evaluations >= max_evaluations or termination_check(x, x - x3, weights, atol, rtol, norm):
                            break
                    return x, evaluations < max_evaluations

                # pyBLP's SQUAREM (the default) is replaced with the safeguarded version, with the same options, except
                #   that the minimum step length is lowered unless it was set explicitly
                if getattr(iteration._iterator, 'func', None) is squarem_iterator:
                    options = dict(iteration._method_options)
                    if 'step_min' not in getattr(iteration, '_explicit_options', ()):
                        options['step_min'] = REPURCHASE_STEP_MIN
                    iteration = Iteration(safeguarded_squarem, options)
                delta, stats = iteration._iterate(initial_delta, contraction)
                if inner_failures > 0:
                    errors.append(exceptions.DeltaConvergenceError())
                elif (stats.converged and self.bellman_failures == 0 and inclusive_values is not None
                        and np.isfinite(delta).all() and np.isfinite(inclusive_values).all()):
                    solved = (inclusive_values, jacobian)
        if joint_evaluations > 0:
            stats = SolverStats(
                stats.converged, stats.iterations + joint_evaluations, stats.evaluations + joint_evaluations
            )
        if not stats.converged:
            errors.append(exceptions.DeltaConvergenceError())
        if self.bellman_failures > 0:
            errors.append(exceptions.BellmanConvergenceError())
        return delta, clipped_shares, stats, solved, errors

    @NumericalErrorHandler(exceptions.XiByThetaJacobianNumericalError)
    def safely_differentiate(
            self, delta: Array, x: Optional[Array], perturbed: List[Tuple['DynamicPanel', 'DynamicPanel']],
            theta_step: float, initial_jacobian: Optional[Array] = None,
            directions: Optional[Array] = None) -> Tuple[Optional[Array], Optional[Array], int, List[Error]]:
        """Differentiate mean utilities with respect to parameters, handling any numerical errors."""
        return self.differentiate(delta, x, perturbed, theta_step, initial_jacobian, directions)

    @NumericalErrorHandler(exceptions.DeltaNumericalError)
    def safely_solve(
            self, initial_delta: Optional[Array], iteration: Iteration, shares_bounds: Bounds,
            warm: Optional[WarmStart] = None, check_initial: bool = False) -> Tuple[
                Array, Array, SolverStats, Optional[WarmStart], List[Error]]:
        """Solve for the mean utilities in the panel, handling any numerical errors."""
        return self.solve(initial_delta, iteration, shares_bounds, warm, check_initial)


# parameters of a panel: sigma, pi, and beta
PanelParameters = Tuple[Array, Array, Optional[Array]]


class PanelTask(object):
    """Work on one panel at given parameters, done where it is run (in a worker process when there is a process pool):
    build the panel from its inputs, solve for its mean utilities, and optionally differentiate them with respect to
    the parameters (see DynamicPanel.differentiate).
    """

    inputs: PanelInputs
    parameters: PanelParameters
    threads: int
    perturbations: Optional[List[Tuple[PanelParameters, PanelParameters]]]
    theta_step: float
    initial_jacobian: Optional[Array]

    def __init__(
            self, inputs: PanelInputs, parameters: PanelParameters, threads: int,
            perturbations: Optional[List[Tuple[PanelParameters, PanelParameters]]] = None, theta_step: float = 0.0,
            initial_jacobian: Optional[Array] = None) -> None:
        """Store the work."""
        self.inputs = inputs
        self.parameters = parameters
        self.threads = threads
        self.perturbations = perturbations
        self.theta_step = theta_step
        self.initial_jacobian = initial_jacobian

    def build(self, parameters: PanelParameters) -> DynamicPanel:
        """Build the panel at the given parameters."""
        panel = DynamicPanel(self.inputs, *parameters)
        panel.threads = self.threads
        return panel

    def compute_purchase_directions(self) -> Optional[Array]:
        """With repeat purchases, compute the N_p x P changes in the purchase-only terms of X1 per unit change in each
        parameter, from the values of beta at the perturbations (see DynamicPanel.differentiate). Return None if
        there are none.
        """
        inputs = self.inputs
        index = inputs.purchase_X1_index
        if self.perturbations is None or inputs.settings.model != 'repurchase' or not index.any():
            return None
        X = np.vstack(inputs.purchase_X1)
        directions = np.zeros((X.shape[0], len(self.perturbations)), options.dtype)
        for p, ((_, _, beta_plus), (_, _, beta_minus)) in enumerate(self.perturbations):
            if beta_plus is None or beta_minus is None:
                continue
            change = (np.asarray(beta_plus)[index] - np.asarray(beta_minus)[index]).flatten() / self.theta_step
            if np.isfinite(change).all():
                directions[:, p] = X @ change
        return directions if np.any(directions) else None

    def solve(
            self, initial_delta: Optional[Array], iteration: Iteration, shares_bounds: Bounds,
            warm: Optional[WarmStart] = None, check_initial: bool = False,
            supply_aggregates: Optional[Dict[Hashable, Array]] = None) -> Tuple[
                Array, Array, SolverStats, Optional[WarmStart], List[Error], Optional[Array], Optional[Array]]:
        """Solve for the panel's mean utilities and, if there are perturbations, their Jacobian with respect to
        parameters and the derivatives of inclusive values. Panels at perturbed parameters start their value
        functions at those of the solution. If supply_aggregates are specified, add the panel's capital delta matrices
        at the solution to them by pricing group (see PanelBatch.solve).
        """
        panel = self.build(self.parameters)
        delta, clipped_shares, stats, solved, errors = panel.safely_solve(
            initial_delta, iteration, shares_bounds, warm, check_initial
        )
        jacobian = tangents = None
        if self.perturbations is not None:
            repurchase = panel.settings.model == 'repurchase'
            if stats.converged and np.isfinite(delta).all() and (solved is not None or not repurchase):
                pairs = []
                for plus, minus in self.perturbations:
                    pair = (self.build(plus), self.build(minus))
                    for perturbed in pair:
                        perturbed._warm = panel._warm
                    pairs.append(pair)
                with single_threaded_blas():
                    jacobian, tangents, _, jacobian_errors = panel.safely_differentiate(
                        delta.flatten(), None if solved is None else solved[0], pairs, self.theta_step,
                        self.initial_jacobian, self.compute_purchase_directions()
                    )
                errors.extend(jacobian_errors)
            else:
                errors.append(exceptions.DynamicJacobianConvergenceError())
        self.supply_added = False
        converged = stats.converged and np.isfinite(delta).all() and (
            solved is not None or panel.settings.model != 'repurchase'
        )
        if supply_aggregates is not None and converged:
            failures = panel.bellman_failures
            with single_threaded_blas():
                factors, responses_converged = panel.compute_price_factors(
                    delta.flatten(), None if solved is None else solved[0]
                )
            if not responses_converged or panel.bellman_failures > failures:
                errors.append(exceptions.DynamicPriceDerivativesError())
            else:
                self.add_capital_deltas(supply_aggregates, factors)
                self.supply_added = True
        return delta, clipped_shares, stats, solved, errors, jacobian, tangents

    def compute_price_derivatives(
            self, delta: Array, x: Optional[Array], X1_derivatives: List[Array], X2_derivatives: List[Array]) -> Tuple[
                Optional[List[Tuple[Array, Array, Array]]], List[Error]]:
        """Compute the factors of the derivatives of shares with respect to prices in each period (see
        DynamicPanel.compute_price_factors) at mean utilities that solve the share equations, for post-estimation
        methods. With repeat purchases, inclusive values are solved for, starting at x if it is specified (the solution
        of estimation, if it was the last one solved), and otherwise, or if they do not give observed shares, at the
        usual starting values. Factors are None if inclusive values that give observed shares were not found or if
        derivatives could not be computed.
        """
        sigma, pi, beta = self.parameters
        panel = self.build(self.parameters)
        panel.set_price_derivatives(self.inputs, sigma, pi, beta, X1_derivatives, X2_derivatives)
        repurchase = panel.settings.model == 'repurchase'
        starts: List[Optional[Array]] = [None]
        if repurchase and x is not None and x.shape == (panel.structure.T, panel.I):
            starts.insert(0, x)
        with single_threaded_blas(), np.errstate(all='ignore'):
            for start in starts:
                failures = panel.bellman_failures
                if repurchase:
                    # the last solution of estimation usually is the solution, which only takes one evaluation to verify
                    outputs = None
                    if start is not None:
                        outputs = panel.compute_repurchase_shares(delta, start, price_factors=True)
                        if not np.abs(outputs[1] - start).max() < POST_ESTIMATION_INCLUSIVE_VALUE_TOL:
                            outputs = None
                    if outputs is None:
                        x_solved, converged, _, _ = panel.solve_inclusive_values(delta, start)
                        if not converged:
                            continue
                        outputs = panel.compute_repurchase_shares(delta, x_solved, price_factors=True)
                    shares, details = outputs[0], outputs[3]
                    if not details['price_responses_converged']:
                        continue
                else:
                    shares, details = panel.compute_one_time_shares(delta, price_factors=True)
                mismatch = np.abs(np.log(shares) - panel.log_shares).max() if np.all(shares > 0) else np.inf
                if panel.bellman_failures > failures or not mismatch < POST_ESTIMATION_SHARE_TOL:
                    continue
                factors = details['price_factors']
                if all(np.isfinite(f).all() for factors_t in factors for f in factors_t):
                    return factors, []
        return None, [exceptions.DynamicPostEstimationError()]

    def add_capital_deltas(
            self, aggregates: Dict[Hashable, Array], factors: List[Tuple[Array, Array, Array]],
            vectors: Optional[Dict[Hashable, Array]] = None, column: int = 0, columns: int = 1,
            scale: float = 1.0) -> None:
        """Add the panel's weighted capital delta matrices (or, if vectors are specified, their products with the
        vectors of their pricing groups, in a column of J_g x columns aggregates) to aggregates by pricing group.
        Groups without vectors are skipped.
        """
        inputs = self.inputs
        for t, factors_t in enumerate(factors):
            g = inputs.groups[t]
            if vectors is not None and g not in vectors:
                continue
            indices = inputs.group_indices[t]
            weight = scale * inputs.group_weights[t]
            if vectors is None:
                matrix = compute_capital_delta(factors_t, inputs.firm_codes[t], inputs.ownership[t])
                if g not in aggregates:
                    J_g = int(inputs.group_sizes[g])
                    aggregates[g] = np.zeros((J_g, J_g), options.dtype)
                aggregates[g][np.ix_(indices, indices)] += weight * matrix
            else:
                product = multiply_capital_delta(
                    factors_t, inputs.firm_codes[t], inputs.ownership[t], vectors[g][indices]
                )
                if g not in aggregates:
                    aggregates[g] = np.zeros((int(inputs.group_sizes[g]), columns), options.dtype)
                aggregates[g][indices, column] += weight * product

    def differentiate_capital_deltas(
            self, aggregates: Dict[Hashable, Array], delta: Array, x: Optional[Array], jacobian: Array,
            tangents: Optional[Array], etas: Dict[Hashable, Array]) -> bool:
        """Add the products of the tangents of the panel's capital delta matrices with respect to each parameter
        (total derivatives, through mean utilities and, with repeat purchases, inclusive values) with the markups of
        their pricing groups to J_g x P aggregates by pricing group. Return whether this succeeded.

        Tangents are central differences along (e_p, d delta / d theta_p, d x / d theta_p), with the step of the
        perturbations. Without derivatives of inclusive values, inclusive values are solved for at each perturbation.
        Value functions at perturbations start from those at the solution.
        """
        assert self.perturbations is not None
        P = len(self.perturbations)
        base = self.build(self.parameters)
        repurchase = base.settings.model == 'repurchase'
        with single_threaded_blas():
            if repurchase:
                base.update_inclusive_values(delta, x)
            else:
                base.compute_one_time_shares(delta)
            for p, pair in enumerate(self.perturbations):
                if not np.any(jacobian[:, p]) and all(np.array_equal(a, b, equal_nan=True) for a, b in zip(*pair)):
                    continue
                for sign, parameters in zip((1, -1), pair):
                    panel = self.build(parameters)
                    panel._warm = base._warm
                    delta_p = delta + sign * self.theta_step / 2 * jacobian[:, p]
                    x_p = None
                    if repurchase:
                        if tangents is not None:
                            x_p = x + sign * self.theta_step / 2 * tangents[..., p]
                        else:
                            x_p, converged, _, _ = panel.solve_inclusive_values(delta_p, x)
                            if not converged:
                                return False
                    factors, converged = panel.compute_price_factors(delta_p, x_p)
                    if not converged or panel.bellman_failures > 0:
                        return False
                    self.add_capital_deltas(aggregates, factors, etas, p, P, sign / self.theta_step)
        return True


def compute_capital_delta(
        factors: Tuple[Array, Array, Array], firm_codes: Optional[Array], ownership: Optional[Array]) -> Array:
    """Compute the J_t x J_t matrix -O * (ds / dp)' (as in Market.compute_eta) from the factors of a period's price
    derivatives (see DynamicPanel.compute_price_factors): (ds / dp)' = diag(d) + R L'.
    """
    d, L, R = factors
    matrix = R @ L.T
    if ownership is not None:
        matrix *= ownership
    else:
        assert firm_codes is not None
        matrix *= firm_codes[:, None] == firm_codes[None, :]
    np.einsum('jj->j', matrix)[...] += d
    return -matrix


def multiply_capital_delta(
        factors: Tuple[Array, Array, Array], firm_codes: Optional[Array], ownership: Optional[Array],
        vector: Array) -> Array:
    """Multiply the matrix of compute_capital_delta by a vector without forming it: with firm IDs, the ownership mask
    sums over products of the same firm, which only takes O(J_t I) operations.
    """
    d, L, R = factors
    weighted = L * vector[:, None]
    if ownership is not None:
        product = (R * (ownership @ weighted)).sum(axis=1)
    else:
        assert firm_codes is not None
        sums = np.zeros((int(firm_codes.max()) + 1, L.shape[1]), options.dtype)
        np.add.at(sums, firm_codes, weighted)
        product = (R * sums[firm_codes]).sum(axis=1)
    return -(d * vector + product)


class PanelBatch(object):
    """Panel tasks done one after another in one worker, which aggregate their contributions to the first-order
    conditions of each pricing group, so that only one J_g x J_g matrix per group is returned from each batch instead
    of one per market.
    """

    tasks: List['PanelTask']

    def __init__(self, tasks: List['PanelTask']) -> None:
        """Store the tasks."""
        self.tasks = tasks

    def solve(
            self, initial_deltas: List[Optional[Array]], iteration: Iteration, shares_bounds: Bounds,
            warms: List[Optional[WarmStart]], check_initial: bool) -> Tuple[
                List[Tuple[Any, ...]], Dict[Hashable, Array], List[bool]]:
        """Solve each panel (see PanelTask.solve) and aggregate the capital delta matrices of its periods by pricing
        group: the sum over markets m in group g of w_m P_m' capital_delta_m P_m. Also return whether each panel's
        matrices were added (they are not if its mean utilities did not converge or its price derivatives failed).
        """
        outputs = []
        aggregates: Dict[Hashable, Array] = {}
        added = []
        for task, initial_delta, warm in zip(self.tasks, initial_deltas, warms):
            outputs.append(task.solve(initial_delta, iteration, shares_bounds, warm, check_initial, aggregates))
            added.append(task.supply_added)
        return outputs, aggregates, added

    def differentiate_supply(
            self, states: List[Tuple[Array, Optional[Array], Array, Optional[Array]]],
            etas: Dict[Hashable, Array]) -> Tuple[Dict[Hashable, Array], List[bool]]:
        """For each panel, compute the products of the tangents of its capital delta matrices with respect to
        parameters with the markups of their pricing groups (see PanelTask.differentiate_capital_deltas), and aggregate
        them by pricing group. Also return whether each panel succeeded (if not, its contributions may be partial).
        """
        aggregates: Dict[Hashable, Array] = {}
        succeeded = []
        for task, state in zip(self.tasks, states):
            succeeded.append(task.differentiate_capital_deltas(aggregates, *state, etas))
        return aggregates, succeeded
