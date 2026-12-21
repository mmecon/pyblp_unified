"""Dynamic demand for durable goods under inclusive value sufficiency (Gowrisankaran and Rysman, 2012)."""

import collections.abc
import inspect
import os
from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .problem import ProblemEconomy, Problem
from .. import exceptions, options
from ..configurations.formulation import Formulation
from ..configurations.integration import Integration
from ..configurations.iteration import Iteration
from ..configurations.beliefs import BayesianBeliefs
from ..markets import _native
from ..markets.dynamic_panel import (
    IMPLICIT_THETA_STEP, DynamicPanel, DynamicSettings, PanelBatch, PanelInputs, PanelParameters, PanelStructure,
    PanelTask, WarmStart, compute_capital_delta, single_threaded_blas
)
from ..markets.pricing_group import solve_eta
from ..parameters import GammaParameter, Parameters
from ..results.dynamic_problem_results import DynamicProblemResults
from ..results.problem_results import ProblemResults
from ..utilities import basics
from ..utilities.basics import (
    Array, Bounds, Error, SolverStats, extract_matrix, format_number, format_table, generate_items, output
)


class DynamicProblem(Problem):
    r"""A dynamic demand problem for durable goods under inclusive value sufficiency.

    This class estimates the dynamic demand models of :ref:`references:Gowrisankaran and Rysman (2012)`: a model of
    one-time purchases, in which consumers who have not yet bought a product can buy one of the products available in
    a period or wait, and buyers leave the market, and the full model with repeat purchases, in which consumers hold
    at most one product at a time and can replace it with a new one in any period. Consumers form expectations about
    future products and prices through their logit inclusive value, which, under inclusive value sufficiency, follows
    a type-specific AR(1) process.

    Markets (``market_ids``) are periods of panels (``panel_ids``), such as years of a country or of a municipality.
    Each consumer type :math:`i` in a panel is the same consumer in every period of the panel, so the integration
    nodes and weights must be the same in all periods of a panel. Mean utilities
    :math:`\delta_{jt} = x_{jt}\beta + \xi_{jt}` and individual deviations :math:`\mu_{ijt}` are formulated as in
    :class:`Problem`.

    **One-time purchases** (``model='one-time'``). In period :math:`t`, type :math:`i` has the logit inclusive value

    .. math:: w_{it} = \log\sum_{j \in J_t} \exp(\delta_{jt} + \mu_{ijt}).

    Buying :math:`j` gives :math:`\delta_{jt} + \mu_{ijt} + \epsilon_{ijt}`, which is interpreted as the lifetime
    value of owning the product net of its price. Waiting gives :math:`\epsilon_{i0t}` plus the discounted expected
    value of being in the market next period. Each type forecasts its inclusive value with an AR(1) estimated with OLS
    on its own path in the panel,

    .. math:: w_{i,t+1} = \gamma_{0i} + \gamma_{1i} w_{it} + \nu_{i,t+1}, \quad \nu \sim N(0, s_i^2),

    and its value function solves

    .. math:: V_i(w) = \log\left(\exp(w) + \exp\left(\beta E[V_i(w') \mid w]\right)\right).

    Choice probabilities are

    .. math:: P_{ijt} = \frac{\exp(\delta_{jt} + \mu_{ijt})}{\exp(w_{it}) + \exp(\beta E[V_i(w') \mid w_{it}])}.

    The mass of type :math:`i` consumers still in the market is :math:`N_{i0} = \omega_i E_0` in the first period
    and :math:`N_{i,t+1} = N_{it}(1 - \sum_j P_{ijt}) + \omega_i E_{t+1}` afterwards, where :math:`\omega_i` are the
    integration weights and :math:`E_t` is the mass of new potential buyers entering in period :math:`t`. Observed
    market shares are sales divided by the market size :math:`M_t`:

    .. math:: s_{jt} = \frac{1}{M_t}\sum_i N_{it} P_{ijt}.

    **Repeat purchases** (``model='repurchase'``). A consumer who holds a product gets its flow utility in every
    period until it is replaced, and a consumer who holds no product gets zero. The characteristics named in
    ``purchase_characteristics`` (by default, prices) matter only at the time of purchase, and all others give flow
    utility. That is, :math:`\delta_{jt} + \mu_{ijt} = f_{ijt} - P_{ijt}`, where the purchase-only part
    :math:`-P_{ijt}` collects the terms of :math:`X_1` and :math:`X_2` that involve purchase characteristics and the
    flow utility :math:`f_{ijt}` (including :math:`\xi_{jt}`) collects all other terms. The choice-specific value of
    buying :math:`j` is

    .. math:: \delta_{ijt} = f_{ijt} - P_{ijt} + \beta E[V_i(f_{ijt}, x') \mid x_{it}],

    where the inclusive value :math:`x_{it} = \log\sum_j \exp(\delta_{ijt})` follows a type-specific AR(1) as above,
    and the value of holding a product with flow utility :math:`f` solves

    .. math:: V_i(f, x) = \log\left(\exp(x) + \exp\left(f + \beta E[V_i(f, x') \mid x]\right)\right).

    A holder of :math:`f` buys :math:`j` with probability :math:`\exp(\delta_{ijt} - V_i(f, x_{it}))`. The
    distribution of holdings of each type starts with :math:`\omega_i E_0` consumers who hold no product, evolves with
    purchases, and grows with the entry of :math:`\omega_i E_t` new consumers, who hold no product. Shares are sales
    divided by market sizes. Because the linear parameters on purchase characteristics enter the value functions
    differently from those on flow characteristics, they cannot be concentrated out: their entries in ``beta`` must be
    given initial values when solving the problem (for example, ``beta=[np.nan, np.nan, -1]`` with
    ``X1 = [1, x, prices]``), which makes them nonlinear parameters.

    Flow coefficients are per period, so they are about :math:`1 - \beta` times their lifetime values, while
    coefficients on purchase characteristics apply once. With :math:`\beta` near one, their very different scales can
    make gradient-based optimizers take poor first steps. For example, BFGS may move a small random coefficient on a
    flow characteristic to a value where the model is very slow to solve. Entering flow characteristics as, say,
    ``I(0.01 * x)`` when :math:`\beta = 0.99` puts all coefficients in lifetime units.

    **Computation.** For each value of the nonlinear parameters, the mean utilities of all periods in a panel are
    solved jointly with the fixed point :math:`\delta \leftarrow \delta + (\log s - \log s(\delta)) / D`, where
    :math:`D = 1` with one-time purchases. With repeat purchases, a change in :math:`\delta_{jt}` changes flow utility
    in every period that the product is held, and :math:`D` is one plus the discounted derivative of the expected value
    of holding the product with respect to its flow utility, averaged over its buyers. Each evaluation of
    :math:`s(\delta)` re-estimates the AR(1) processes and re-solves the value functions. With repeat purchases, it
    also solves for the inclusive values :math:`x` that are consistent with the value functions that they imply, with
    a quasi-Newton method that uses the block-diagonal (by type) finite-difference Jacobian of this map, Broyden
    updates, and warm starts. Value functions are computed on uniform grids of inclusive values with Gauss-Hermite
    quadrature over the AR(1) innovation and linear interpolation (or cubic convolution; see ``interpolation``) (with
    repeat purchases, at the flow utility of each holding, or optionally on a grid of flow utilities; see
    ``flow_grid_points``), and Bellman equations on the grids
    are solved with Newton's method. Values are extrapolated linearly above the grid and held constant below it. If a
    type's estimated AR(1) has :math:`\beta\gamma_{1i} \geq 1`, expected values grow faster than they are discounted,
    so values are infinite unless inclusive values are bounded; for such types, values are held constant above the grid
    as well, which bounds inclusive values at the top of the grid. If a Bellman equation cannot be solved during the
    solution for mean utilities (which typically happens when mean utilities diverge because shares cannot be matched
    at the current parameters), iteration stops and a :class:`exceptions.BellmanConvergenceError` is reported, which
    the optimization handles like other numerical errors.

    With repeat purchases, pyBLP's starting values for mean utilities (by default, the logit inversion) are far from
    the solution, so ``delta`` and ``delta_behavior`` are not used. Each panel starts from whichever of two candidates
    fits shares better, with inclusive values solved roughly. One is a first-order prediction from the last solution
    and its finite-difference Jacobian; the other is the logit inversion interpreted as the lifetime value of keeping
    the product forever. Without an earlier solution, only the latter is used.

    Linear parameters (other than those on purchase characteristics) are concentrated out and the GMM objective is
    formed exactly as in :class:`Problem`. The Jacobian of :math:`\xi` with respect to the nonlinear parameters is
    computed by implicit differentiation of the share equations (or with central finite differences of the solved
    mean utilities; see ``gradient_method``), so :meth:`DynamicProblem.solve` always uses ``finite_differences=True``
    (pyBLP's analytic market-level derivatives of the static model are not used).

    **Supply side.** With a formulation for :math:`X_3` (and ``firm_ids`` or ``ownership``), firms set prices period by
    period: in each period, they play Bertrand-Nash given the holdings (or the potential buyers) with which consumers
    enter the period. When markets are finer than the level at which prices are set, for example municipality-years
    when firms set national prices each year, ``pricing_ids`` group markets (here, years), the first column of
    ``product_ids`` matches products across the markets of a group, and firms' first-order conditions are aggregated
    within each group with weights proportional to ``market_sizes``, as in :class:`Problem`:

    .. math:: \eta_g = \Delta_g^{-1} Q_g, \quad \Delta_g = \sum_{m \in g} w_m P_m' \Delta_m P_m, \quad
       Q_g = \sum_{m \in g} w_m P_m' s_m,

    in which :math:`\Delta_m = -\mathscr{H}_m \odot (\partial s_m / \partial p_m)'` and marginal costs are
    :math:`c_{jm} = p_{jm} - \eta_{g(m), j}`. Without ``pricing_ids``, each market is its own group. Supply moments are
    formed with every product-market row, as in :class:`Problem`, so consider clustering standard errors at least at
    the pricing group-product level.

    In the derivatives of shares with respect to prices, consumers' expectations respond to prices: a price changes the
    current inclusive value of each type, directly and through its AR(1) belief rule (expected inclusive values next
    period move by :math:`\gamma_{1i}` times the change), while the parameters of beliefs, value functions, and the
    holdings with which consumers enter the period stay fixed. Firms do not internalize how prices change future
    holdings or the parameters of beliefs. With repeat purchases (in which prices must be purchase characteristics),
    let :math:`q_{ij}` be the probability of choosing :math:`j` when buying, :math:`a_{ij}` the derivative of utility
    with respect to its price, :math:`c'_{ij}` the derivative of the expected value of holding :math:`j` with respect
    to :math:`x_{it}` (and :math:`c'_{ih}` for held products), :math:`b_{ih}` the probability that a holder of
    :math:`h` buys, and :math:`m_{ih}` the mass of such holders. Then
    :math:`dx_{it} = \kappa_i \sum_k q_{ik} a_{ik} dp_k` with :math:`\kappa_i = 1 / (1 - \beta \sum_j q_{ij} c'_{ij})`,
    and

    .. math:: \frac{\partial s_j}{\partial p_k} = \frac{1}{M_t}\left[1\{j = k\} \sum_i B_i q_{ij} a_{ij}
       + \sum_i \left(B_i q_{ij} (\beta c'_{ij} - 1) + q_{ij} D_i\right) \kappa_i q_{ik} a_{ik}\right],

    with :math:`B_i = \sum_h m_{ih} b_{ih}` buyers and
    :math:`D_i = \sum_h m_{ih} b_{ih}(1 - b_{ih})(1 - \beta c'_{ih})`.
    With one-time purchases, the waiting value responds similarly. With :math:`\beta = 0` and one period, these are the
    static logit derivatives. Derivatives of interpolated value functions with respect to inclusive values are central
    differences over one grid step, which are continuous in inclusive values (the exact derivatives of linear
    interpolation jump at grid points). The Jacobian of :math:`\omega` uses
    :math:`d\eta_g / d\theta = -\Delta_g^{-1} (d\Delta_g / d\theta) \eta_g` (observed shares do not depend on
    :math:`\theta`), with :math:`(d\Delta_g / d\theta_p) \eta_g` computed from directional differences along
    :math:`\theta_p` and the implied changes in solved mean utilities and inclusive values. Panels are solved in
    batches (twice as many as processes) that each aggregate first-order conditions by group, so that only one
    :math:`J_g \times J_g` matrix per group and batch is returned from worker processes.

    Nesting, micro moments, and post-estimation methods of :class:`ProblemResults` that compute market-level outputs
    of the static model (counterfactual prices, consumer surplus, and so on) are not supported, except for those of
    :class:`DynamicProblemResults`, which compute demand derivatives, elasticities, diversion ratios, marginal costs,
    markups, and profits with the dynamic model. Also, :meth:`DynamicProblem.compute_shares` and
    :meth:`DynamicProblem.compute_dynamics` compute the shares and other outputs of the dynamic model at given mean
    utilities and parameters.

    Parameters
    ----------
    product_formulations : `Formulation or sequence of Formulation`
        :class:`Formulation` configuration or a sequence of up to three configurations for the linear (:math:`X_1`)
        and nonlinear (:math:`X_2`) product characteristics and the cost characteristics (:math:`X_3`), as in
        :class:`Problem`. A supply side is described above.
    product_data : `structured array-like`
        Product data as in :class:`Problem`, without ``nesting_ids``. The following additional fields are used, and
        each must be constant within a market:

            - **panel_ids** (`object, optional`) - IDs of the panel to which each market belongs. By default, all
              markets are periods of a single panel.

            - **periods** (`numeric, optional`) - The time period of each market, which orders the markets within a
              panel. The AR(1) forecasts assume that consecutive markets in a panel are equally spaced periods. By
              default, markets are ordered by their ``market_ids``.

            - **market_sizes** (`numeric, optional`) - Market sizes :math:`M_t`, for example the number of households.
              Shares are sales divided by market sizes. By default, market sizes are one.

            - **entrants** (`numeric, optional`) - The mass of new consumers in each period, :math:`E_t`, in the same
              units as market sizes. By default, the first period of a panel has :math:`E_0 = M_0` and later periods
              have :math:`E_t = \max(M_t - M_{t-1}, 0)`, so all households in the first period are in the market, and
              growth in the market size adds new consumers, who have not bought a product. With one-time purchases and
              constant market sizes, the pool of potential buyers is only depleted by purchases.

    agent_formulation : `Formulation, optional`
        :class:`Formulation` configuration for demographics, as in :class:`Problem`.
    agent_data : `structured array-like, optional`
        Agent data as in :class:`Problem`. Within a panel, each market must have the same number of agents, and
        agent :math:`i` in one period is the same consumer as agent :math:`i` in every other period. Unless
        ``integration`` is specified, nodes and weights must be identical across the periods of a panel. Demographics
        may change over time.
    integration : `Integration, optional`
        :class:`Integration` configuration for how to build nodes and weights. Nodes and weights are built for the
        first period of each panel and used in all periods of the panel, so different panels have different draws.
    discount_factor : `float, optional`
        The discount factor :math:`\beta`, which is ``0.99`` by default. With ``0``, consumers are myopic, and with
        one-time purchases and single-period panels the model is the static model of :class:`Problem`.
    model : `str, optional`
        The dynamic model: ``'one-time'`` (the default), in which consumers buy at most once and then leave the
        market, or ``'repurchase'``, in which consumers can replace the product that they hold.
    purchase_characteristics : `sequence of str, optional`
        With repeat purchases, the names of the variables in :math:`X_1` and :math:`X_2` that only matter at the time
        of purchase. Formulation terms that involve any of these variables (for example, ``prices`` or
        ``I(prices / income)``) are purchase-only terms. By default, only ``prices``.
    grid_points : `int, optional`
        Number of points in each type's grid of inclusive values. By default, ``100`` with one-time purchases and
        ``50`` with repeat purchases.
    flow_grid_points : `int, optional`
        With repeat purchases, how value functions depend on the flow utility of the held product. By default
        (``None``), the Bellman equation is solved separately at the flow utility of each product in the panel (and at
        zero, for consumers who hold no product), so values are exact in the flow utility and are only interpolated
        over inclusive values. This costs one Bellman equation per product for each consumer type. Value functions are
        steep and curved in flow utilities (a change in flow utility of the order of one minus the discount factor
        changes the value of keeping a product by about one), so with an integer, the Bellman equation is solved on a
        grid of this many flow utilities that covers zero and the flow utilities of all products in the panel and is
        interpolated bilinearly, which is faster with many products but less accurate unless the grid is fine.
    quadrature_nodes : `int, optional`
        Number of Gauss-Hermite nodes for the AR(1) innovation. By default, ``15``.
    grid_sds : `float, optional`
        Number of innovation standard deviations by which the grid extends beyond the observed inclusive values and
        their one-step-ahead forecasts. By default, ``4``.
    grid_extension : `float, optional`
        The grid also extends toward the stationary mean of the AR(1), by up to this multiple of the range of the
        observed inclusive values. By default, ``1``.
    bellman_tol : `float, optional`
        Tolerance for Newton's method on the Bellman equations: iteration stops when the largest Newton step (or a
        bound on the error of the current values) is below this tolerance times the largest absolute value. Because
        Newton's method converges quadratically, solutions are accurate to about machine precision. By default,
        ``1e-12``.
    bellman_max_iterations : `int, optional`
        Maximum number of Newton iterations for the Bellman equations. By default, ``100``.
    inclusive_value_tol : `float, optional`
        With repeat purchases, tolerance on the largest absolute difference between the inclusive values that
        consumers use to form expectations and those that their value functions imply. By default, ``1e-12``.
    inclusive_value_max_evaluations : `int, optional`
        With repeat purchases, maximum number of evaluations of the map from inclusive values to the inclusive values
        that they imply, each time that they are solved for. By default, ``5000``.
    finite_differences_epsilon : `float, optional`
        Step size of the central finite differences used to compute the Jacobian of the mean utilities with respect
        to the nonlinear parameters. By default, ``1e-4``, which is much larger than
        ``options.finite_differences_epsilon`` because differences divide numerical error in the solved mean
        utilities (about ``1e-13`` with the default iteration) by the step size, while truncation error of central
        differences is of the order of the squared step size. On the test data, a step of ``1e-6`` made the gradient
        noisy by about ``5e-4`` near the optimum, so BFGS stopped short of ``gtol=1e-5``. Steps of ``1e-4`` and
        ``1e-3`` changed the gradient by about ``2e-5`` and ``1e-6`` between repeated evaluations at the same
        parameters (with mean utilities solved to ``atol=1e-12``). At ``1e-3``, the truncation error was about
        ``2.5e-4``. If parameters are on a much smaller scale than one, the step should be smaller.

        The perturbed fixed points of all parameters and panels are solved in one batch, so under
        :func:`parallel`, they are distributed across processes even when there is only one panel.

        With ``gradient_method='implicit'``, this step is only used for panels that fall back to finite differences.
        Implicit differentiation takes central differences of the share map with respect to parameters at fixed mean
        utilities, which need no fixed points to be solved, with a step of ``1e-6`` (see the comment on
        ``IMPLICIT_THETA_STEP`` in ``markets/dynamic_panel.py``).
    gradient_method : `str, optional`
        How the Jacobian of mean utilities with respect to the nonlinear parameters is computed for gradients:

            - ``'implicit'`` (default) - Implicit differentiation of the share equations at the solution,
              :math:`\partial\delta / \partial\theta = -F_\delta^{-1} F_\theta` with
              :math:`F = \log s(\delta, \theta) - \log S`. Each column is solved for with GMRES, with products
              :math:`F_\delta v` computed as central differences of the share map along :math:`v`, and preconditioned
              by the sensitivities of log shares to own mean utilities. With repeat purchases, the fixed point of
              inclusive values is linearized instead of being solved again (see
              :meth:`DynamicPanel.differentiate`). Each panel is solved and differentiated in the same task, so under
              :func:`parallel`, work is distributed across panels. On the small repeat-purchase test data, one
              evaluation needed less than half as many value-function solves as with ``'finite_differences'``
              (including those of the solve itself). The Jacobians agreed to about ``1e-5`` (relative) with finite
              differences at a step of ``1e-5``, and were more accurate than those at the default step of ``1e-4``,
              whose truncation error was about ``1e-3`` in the column of a random coefficient. If GMRES fails for a
              panel whose mean utilities converged, finite differences are used for that panel.

              With repeat purchases and value functions at exact flow utilities, the model is instead linearized once
              at the solution (see ``pyblp/markets/dynamic_factored.py``): each holding's Bellman equations are
              factorized once and solved against derivatives with respect to flow utilities and inclusive values, so
              products with the Jacobian of shares need no Bellman solves. On a 12-period panel with 20 types, this
              replaced 251 solves of all value functions with one (13.4 s to 0.17 s), and it agreed with fully
              converged finite differences to about ``6e-6`` in GMM gradients on four such panels. If the
              linearization does not apply at a solution (for example, after a Bellman solve failed), the products
              are finite differences as above.

            - ``'finite_differences'`` - Central differences of mean utilities solved at perturbed parameters (with
              the step ``finite_differences_epsilon``).
    beliefs : `BayesianBeliefs, optional`
        With Bayesian beliefs, consumers filter a persistent Gaussian AR(1) regime and anticipate future learning.
        The default fits an AR(1) by OLS to each type's panel. Both purchase models support Bayesian learning.
        Select linear interpolation on the posterior and inclusive-value grids. Repurchase uses nested inversion.
    rc_types : `sequence of str, optional`
        Random coefficient types, as in :class:`Problem`.
    add_exogenous : `bool, optional`
        Whether to add exogenous characteristics to the instruments, as in :class:`Problem`.
    share_inversion : `str, optional`
        With repeat purchases and value functions solved at exact flow utilities (``flow_grid_points=None``), how mean
        utilities are solved for in each panel:

            - ``'joint'`` (default) - Mean utilities, inclusive values, and value functions are first solved jointly
              with the mapping of Fukasawa (2025) adapted to this model (see ``pyblp/markets/dynamic_joint.py``):
              given inclusive values and value functions, mean utilities follow from observed shares period by period,
              and each step takes one Bellman update, with Anderson acceleration. The nested iteration then polishes
              the solution to its tolerances, and it is used from the usual starting values if the joint mapping does
              not converge.

            - ``'nested'`` - Only the nested iteration: at each value of the mean utilities, inclusive values are
              solved for with Newton's method on the Bellman equations.

        With a flow grid, or with one-time purchases, only the nested iteration is used.
    interpolation : `str, optional`
        How value functions are interpolated between the points of each type's grid of inclusive values:

            - ``'linear'`` (default) - Linear interpolation. The slope of an interpolated value jumps at grid points, so
              mean utilities and the GMM objective are only piecewise smooth in the parameters: they have small kinks
              where an expected value's quadrature point crosses a grid point. If an optimizer's path ends on such a
              kink, gradients do not vanish there, and gradient-based optimizers can report that they failed to
              converge.

            - ``'cubic'`` - Cubic convolution, whose slope is continuous, so there are no such kinks. It uses the same
              grids and the same dense transition matrices, so Bellman equations are solved at the same cost. It
              requires ``flow_grid_points=None``. Results differ slightly from those with linear interpolation, because
              the discretization error does.

        Both hold values constant below the grid and extrapolate them linearly above it.

    """

    _results_class = DynamicProblemResults
    _dynamics: DynamicSettings
    _dynamic_panels: Dict[Hashable, PanelStructure]
    _dynamic_panel_ids: Array

    def __init__(
            self,
            product_formulations: Union[Formulation, Sequence[Optional[Formulation]]],
            product_data: Mapping,
            agent_formulation: Optional[Formulation] = None,
            agent_data: Optional[Mapping] = None,
            integration: Optional[Integration] = None,
            discount_factor: float = 0.99,
            model: str = 'one-time',
            purchase_characteristics: Sequence[str] = ('prices',),
            grid_points: Optional[int] = None,
            flow_grid_points: Optional[int] = None,
            quadrature_nodes: int = 15,
            grid_sds: float = 4.0,
            grid_extension: float = 1.0,
            bellman_tol: float = 1e-12,
            bellman_max_iterations: int = 100,
            inclusive_value_tol: float = 1e-12,
            inclusive_value_max_evaluations: int = 5000,
            finite_differences_epsilon: float = 1e-4,
            gradient_method: str = 'implicit',
            rc_types: Optional[Sequence[str]] = None,
            costs_type: str = 'log',
            allow_linear_costs: bool = False,
            add_exogenous: bool = True,
            share_inversion: str = 'joint',
            interpolation: str = 'linear',
            ar1_slope_bound: Optional[float] = 0.95,
            exit_hazard: float = 0.0,
            burn_in_periods: int = 0, beliefs: Optional[BayesianBeliefs] = None) -> None:
        """Validate the dynamic configuration, initialize the problem, and structure the panels."""
        # Earlier dynamic constructors put add_exogenous directly after rc_types.
        if isinstance(costs_type, (bool, np.bool_)):
            if isinstance(add_exogenous, str):
                interpolation = add_exogenous
            if isinstance(allow_linear_costs, str):
                share_inversion = allow_linear_costs
            add_exogenous, costs_type, allow_linear_costs = bool(costs_type), 'linear', True
            ar1_slope_bound = None
        settings = DynamicSettings(
            model, discount_factor, grid_points, flow_grid_points, quadrature_nodes, grid_sds, grid_extension,
            bellman_tol, bellman_max_iterations, inclusive_value_tol, inclusive_value_max_evaluations,
            finite_differences_epsilon, share_inversion, interpolation, ar1_slope_bound, exit_hazard, burn_in_periods, beliefs
        )
        if gradient_method not in {'implicit', 'finite_differences'}:
            raise ValueError("gradient_method must be 'implicit' or 'finite_differences'.")
        if isinstance(purchase_characteristics, str) or not all(isinstance(c, str) for c in purchase_characteristics):
            raise TypeError("purchase_characteristics must be a sequence of variable names.")
        if extract_matrix(product_data, 'nesting_ids') is not None:
            raise NotImplementedError("DynamicProblem does not support nesting_ids.")

        self._dynamics = settings
        self._dynamic_gradient_method = gradient_method
        self._allow_linear_costs = bool(allow_linear_costs)
        super().__init__(
            product_formulations, product_data, agent_formulation, agent_data, integration, rc_types,
            costs_type=costs_type, add_exogenous=add_exogenous
        )
        if self.K3 > 0 and self.costs_type != 'log' and not self._allow_linear_costs:
            raise AssertionError(
                f"DynamicProblem supply side requires costs_type='log' (got '{self.costs_type}'). "
                "Silent fallback to linear costs is forbidden; pass allow_linear_costs=True explicitly to override."
            )
        if self.agents.availability.size > 0:
            raise NotImplementedError("DynamicProblem does not support agent-specific product availability.")
        if len(self.agents.demographics.shape) == 3:
            raise NotImplementedError("DynamicProblem does not support product-specific demographics.")
        # with repeat purchases, identify the columns of X1 and X2 that only matter at the time of purchase
        purchase_names = set(purchase_characteristics)
        self._purchase_X1_index = np.array([bool(f.names & purchase_names) for f in self._X1_formulations])
        self._purchase_X2_index = np.array([bool(f.names & purchase_names) for f in self._X2_formulations], np.bool_)
        # purchase-only terms in X1 enter utility with their raw values (X1 itself is replaced by its absorbed version
        #   when there are demand-side fixed effects, which is only right for the linear IV regression)
        self._purchase_X1: Optional[Array] = None
        if self._purchase_X1_index.any():
            self._purchase_X1 = self._compute_true_X1(index=self._purchase_X1_index)
        if self.K3 > 0:
            self._initialize_dynamic_supply(purchase_names)
        self._dynamic_panels = self._structure_panels(product_data, integration is not None)
        self._dynamic_panel_ids = np.array(list(self._dynamic_panels), np.object_)
        self._dynamic_inputs = {p: PanelInputs(self, p) for p in self._dynamic_panel_ids}
        self._dynamic_warm: Dict[Hashable, WarmStart] = {}
        self._dynamic_predictor: Optional[Tuple[Tuple, Array, Array, Array]] = None
        self._dynamic_differences_converged = True
        self._dynamic_jacobians: Dict[Hashable, Tuple[Tuple, Array]] = {}
        output("")
        output(self._format_dynamics())
        if self._dynamics.model == 'repurchase' and beliefs is None and options.dynamic_native and _native.get_library() is None:
            output(
                f"The compiled kernel for Bellman equations could not be built ({_native.get_problem()}), so they are "
                f"solved with NumPy, which is slower. Set pyblp.options.dynamic_native = False to skip this attempt."
            )

    def _initialize_dynamic_supply(self, purchase_names: set) -> None:
        """Validate the supply side and collect what panels need to compute their contributions to firms' first-order
        conditions (see _initialize_price_derivatives and _initialize_supply_groups).
        """
        if self._dynamics.model == 'repurchase' and 'prices' not in purchase_names:
            raise NotImplementedError(
                "With repeat purchases and a supply side, prices must be among purchase_characteristics, so that "
                "prices only enter utility at the time of purchase."
            )
        if self.products.ownership.shape[1] == 0 and self.products.firm_ids.shape[1] == 0:
            raise KeyError("A supply side requires firm_ids or ownership in product_data.")
        self._initialize_price_derivatives()
        self._initialize_supply_groups()

    def _initialize_price_derivatives(self) -> None:
        """Compute derivatives of X1 and X2 with respect to prices, if they have not been computed yet."""
        if getattr(self, '_X1_price_derivatives', None) is not None:
            return
        purchase_only = True
        for formulations, purchase_index in [
                (self._X1_formulations, self._purchase_X1_index), (self._X2_formulations, self._purchase_X2_index)]:
            for formulation, purchase in zip(formulations, purchase_index):
                purchase_only &= 'prices' not in formulation.names or bool(purchase)
        if self._dynamics.model == 'repurchase' and not purchase_only:
            raise NotImplementedError(
                "With repeat purchases, derivatives of demand with respect to prices require all terms of X1 and X2 "
                "with prices to be among purchase_characteristics, so that prices only enter utility at the time of "
                "purchase."
            )

        def compute_derivatives(formulations: Sequence[Any]) -> Array:
            """Compute derivatives of the columns of a matrix of characteristics with respect to prices."""
            derivatives = np.zeros((self.N, len(formulations)), options.dtype)
            for index, formulation in enumerate(formulations):
                if 'prices' in formulation.names:
                    derivatives[:, [index]] = formulation.evaluate_derivative('prices', self.products)
            return derivatives

        self._X2_price_derivatives = compute_derivatives(self._X2_formulations)
        self._X1_price_derivatives = compute_derivatives(self._X1_formulations)

    def _initialize_supply_groups(self) -> None:
        """Collect the pricing group of each market (each market is its own group without pricing_ids), its weight in
        the group, and the index of each product in its group, if they have not been collected yet.
        """
        if getattr(self, '_supply_market_groups', None) is not None:
            return
        self._supply_market_groups: Dict[Hashable, Hashable] = {}
        self._supply_J: Dict[Hashable, int] = {}
        self._supply_weights: Dict[Hashable, float] = {}
        self._supply_rows: Dict[Hashable, Array] = {}
        self._supply_group_markets: Dict[Hashable, int] = {}
        self._supply_indices = np.zeros(self.N, np.int64)
        if self.G > 0:
            self._supply_market_groups = dict(self._market_pricing_ids)
            self._supply_J = dict(self._pricing_J)
            self._supply_weights = dict(self._market_weights)
            self._supply_rows = dict(self._product_pricing_indices)
            self._supply_indices = self._pricing_product_indices.copy()
        else:
            for t, indices_t in self._product_market_indices.items():
                self._supply_market_groups[t] = t
                self._supply_J[t] = indices_t.size
                self._supply_weights[t] = 1.0
                self._supply_rows[t] = indices_t
                self._supply_indices[indices_t] = np.arange(indices_t.size)
        for g in self._supply_market_groups.values():
            self._supply_group_markets[g] = self._supply_group_markets.get(g, 0) + 1
        self._supply_row_weights = np.zeros(self.N, options.dtype)
        for t, indices_t in self._product_market_indices.items():
            self._supply_row_weights[indices_t] = self._supply_weights[t]

    def _structure_panels(self, product_data: Mapping, replace_agents: bool) -> Dict[Hashable, PanelStructure]:
        """Order markets within panels, validate market-level data and agents, and structure panel indices."""
        unique_market_ids = list(self.unique_market_ids)

        def load(name: str, numeric: bool) -> Optional[Dict[Hashable, Any]]:
            """Load a field that must be constant within markets as a mapping from market IDs to values."""
            values = extract_matrix(product_data, name)
            if values is None:
                return None
            if values.shape != (self.N, 1):
                raise ValueError(f"The {name} field of product_data must be one-dimensional with one row per product.")
            if numeric:
                try:
                    values = values.astype(options.dtype)
                except (TypeError, ValueError) as exception:
                    raise ValueError(f"The {name} field of product_data must be numeric.") from exception
                if not np.isfinite(values).all():
                    raise ValueError(f"The {name} field of product_data must be finite.")
            mapping = {}
            for t in unique_market_ids:
                market_values = values[self._product_market_indices[t]].flatten()
                if any(v != market_values[0] for v in market_values[1:]):
                    raise ValueError(f"The {name} field of product_data must be constant within each market.")
                mapping[t] = market_values[0]
            return mapping

        panel_mapping = load('panel_ids', numeric=False) or {t: 0 for t in unique_market_ids}
        period_mapping = load('periods', numeric=True) or {t: i for i, t in enumerate(unique_market_ids)}
        size_mapping = load('market_sizes', numeric=True) or {t: 1.0 for t in unique_market_ids}
        entrants_mapping = load('entrants', numeric=True)
        if any(v <= 0 for v in size_mapping.values()):
            raise ValueError("The market_sizes field of product_data must be positive.")
        if entrants_mapping is not None and any(v < 0 for v in entrants_mapping.values()):
            raise ValueError("The entrants field of product_data must be nonnegative.")

        # group markets into panels and order them by period
        panel_markets: Dict[Hashable, List[Hashable]] = {}
        for t in unique_market_ids:
            panel_markets.setdefault(panel_mapping[t], []).append(t)

        panels: Dict[Hashable, PanelStructure] = {}
        for panel_id, markets in panel_markets.items():
            markets = sorted(markets, key=lambda t: period_mapping[t])
            periods = [period_mapping[t] for t in markets]
            if len(set(periods)) != len(periods):
                raise ValueError(f"Panel {panel_id} has more than one market in the same period.")
            if self._dynamics.discount_factor > 0 and self._dynamics.beliefs is None and len(markets) < 3:
                raise ValueError(
                    f"Panel {panel_id} has {len(markets)} periods, but at least 3 are needed to estimate the AR(1) "
                    f"forecasts of inclusive values when discount_factor > 0."
                )

            # market sizes and entrants
            sizes = np.array([size_mapping[t] for t in markets], options.dtype)
            if entrants_mapping is not None:
                entrants = np.array([entrants_mapping[t] for t in markets], options.dtype)
            else:
                entrants = np.r_[sizes[0], np.maximum(np.diff(sizes), 0)]

            # product indices ordered by period
            index_list = [self._product_market_indices[t] for t in markets]
            product_indices = np.concatenate(index_list)
            counts = np.array([i.size for i in index_list])
            starts = np.r_[0, np.cumsum(counts)[:-1]]
            period_index = np.repeat(np.arange(len(markets)), counts)

            # with one-time purchases, cumulative sales cannot exceed cumulative entry, and with repeat purchases,
            #   sales in a period cannot exceed the number of consumers who have entered
            sales = np.array([self.products.shares[i].sum() for i in index_list]) * sizes
            if self._dynamics.model == 'one-time':
                pool = np.cumsum(entrants) - np.cumsum(sales)
                description = "cumulative sales through"
            else:
                pool = np.cumsum(entrants) - sales
                description = "sales in"
            if (pool <= 0).any():
                t = markets[int(np.flatnonzero(pool <= 0)[0])]
                raise ValueError(
                    f"In panel {panel_id}, {description} market {t} are at least as large as cumulative entry of "
                    f"potential buyers, which is inconsistent with the {self._dynamics.model} model. Check shares, "
                    f"market_sizes, and entrants."
                )

            # agents must be the same consumers in every period of the panel
            first = self._agent_market_indices[markets[0]]
            weights = self.agents.weights[first].flatten()
            nodes = self.agents.nodes[first]
            for t in markets[1:]:
                indices = self._agent_market_indices[t]
                if indices.size != first.size:
                    raise ValueError(
                        f"In panel {panel_id}, market {t} has {indices.size} agents but market {markets[0]} has "
                        f"{first.size}. Agents must be the same consumers in every period of a panel."
                    )
                if replace_agents:
                    self.agents.nodes[indices] = nodes
                    self.agents.weights[indices] = self.agents.weights[first]
                elif not np.allclose(self.agents.weights[indices].flatten(), weights, rtol=0, atol=1e-14) or (
                        not np.allclose(self.agents.nodes[indices], nodes, rtol=0, atol=1e-14)):
                    raise ValueError(
                        f"In panel {panel_id}, the nodes or weights of market {t} differ from those of market "
                        f"{markets[0]}. Agents must be the same consumers in every period of a panel, so use the same "
                        f"nodes and weights in all periods of a panel, or specify integration."
                    )

            panels[panel_id] = PanelStructure(
                np.array(markets, np.object_), product_indices, starts, period_index, sizes, entrants, weights
            )
        return panels

    def _format_dynamics(self) -> str:
        """Format information about the dynamic configuration as a string."""
        settings = self._dynamics
        periods = [p.T for p in self._dynamic_panels.values()]
        period_counts = str(min(periods)) if min(periods) == max(periods) else f"{min(periods)}-{max(periods)}"
        header = [
            "Model", "Discount Factor", "Panels", "Periods", "Grid Points", "Quadrature Nodes", "Grid SDs",
            "Grid Extension"
        ]
        values = [
            settings.model, format_number(settings.discount_factor).strip(), str(len(periods)), period_counts,
            str(settings.grid_points), str(settings.quadrature_nodes), format_number(settings.grid_sds).strip(),
            format_number(settings.grid_extension).strip()
        ]
        if settings.interpolation != 'linear':
            header.append("Interpolation")
            values.append(settings.interpolation)
        if settings.beliefs is not None:
            header.append("Beliefs")
            values.append(f"Bayesian ({settings.beliefs.belief_points} posterior nodes)")
        elif settings.ar1_slope_bound is not None:
            header.append("AR(1) Bound")
            values.append(format_number(settings.ar1_slope_bound).strip())
        if settings.exit_hazard > 0:
            header.append("Exit Hazard")
            values.append(format_number(settings.exit_hazard).strip())
        if settings.model == 'repurchase':
            header.insert(5, "Flow Grid Points")
            values.insert(5, "Exact" if settings.flow_grid_points is None else str(settings.flow_grid_points))
            purchase = [str(f) for f, p in zip(self._X1_formulations, self._purchase_X1_index) if p]
            purchase += [str(f) for f, p in zip(self._X2_formulations, self._purchase_X2_index) if p]
            header.append("Purchase-Only Terms")
            values.append(", ".join(sorted(set(purchase))) or "None")
        return format_table(header, values, title="Dynamic Demand")

    def __str__(self) -> str:
        """Format problem information as a string."""
        string = super().__str__()
        if hasattr(self, '_dynamic_panels'):
            string = "\n\n".join([string, self._format_dynamics()])
        return string

    def solve(self, *args: Any, **kwargs: Any) -> ProblemResults:
        r"""Solve the problem.

        Arguments are the same as for :meth:`Problem.solve`, with the following differences:

            - Gradients are computed by implicit differentiation of the share equations or with central finite
              differences of the solved mean utilities, depending on ``gradient_method`` of
              :class:`DynamicProblem`, so ``finite_differences`` cannot be ``False``. Since finite differences divide
              numerical error in the mean utilities by the step size, the fixed point tolerance should be tight.

            - By default, ``iteration`` is ``Iteration('squarem', {'atol': 1e-13})``. This is about as tight as
              mean utilities can be solved in double precision (``1e-14`` often fails to converge), which keeps
              noise in finite-difference gradients small. Iteration routines that need a Jacobian are not supported.
              With repeat purchases, ``'squarem'`` is safeguarded: an acceleration step is rejected if it more than
              doubles the largest absolute log share ratio, and iteration continues from the preceding plain step.
              Its minimum step length is also ``0.1`` unless ``step_min`` is set (pyBLP's default is ``1.0``): the
              plain update of mean utilities can alternate between two points, and step lengths of at least one
              return SQUAREM's extrapolation to the cycle, while the step length of one half that scheme 3 then
              chooses lands on its midpoint. In the BLP automobile example, the solve at one parameter vector hit
              the limit of 5,000 evaluations with ``1.0`` and converged in 54 evaluations with ``0.1``.

            - By default, ``check_optimality`` is ``'gradient'``, since the Hessian is computed with finite differences
              of finite-difference gradients, which requires :math:`2P(2P + 1)` additional solutions of the model for
              :math:`P` unknown nonlinear parameters. Use ``check_optimality='both'`` to compute it.

            - ``rho``, ``phi``, ``micro_moments``, and ``resample_agent_data`` are not supported, and
              ``fp_type`` must be ``'safe_linear'`` or ``'linear'``.

        """
        arguments = inspect.signature(ProblemEconomy.solve).bind(self, *args, **kwargs).arguments
        arguments.pop('self')
        if self.K3 > 0 and self.costs_type != 'log' and not getattr(self, '_allow_linear_costs', True):
            raise AssertionError(
                f"DynamicProblem.solve supply side requires costs_type='log' (got '{self.costs_type}')."
            )
        if arguments.get('finite_differences') is False:
            raise ValueError("DynamicProblem computes gradients with finite differences, so it requires "
                             "finite_differences=True.")
        for name in ['rho', 'phi', 'resample_agent_data']:
            if arguments.get(name) is not None:
                raise NotImplementedError(f"DynamicProblem does not support {name}.")
        if arguments.get('micro_moments'):
            raise NotImplementedError("DynamicProblem does not support micro_moments.")
        if arguments.get('fp_type', 'safe_linear') not in {'safe_linear', 'linear'}:
            raise ValueError("DynamicProblem requires fp_type to be 'safe_linear' or 'linear'.")
        iteration = arguments.get('iteration')
        if iteration is None:
            iteration = Iteration('squarem', {'atol': 1e-13})
        elif not isinstance(iteration, Iteration):
            raise TypeError("iteration must be None or an Iteration instance.")
        if iteration._compute_jacobian:
            raise ValueError("DynamicProblem does not support iteration routines that use a Jacobian.")
        if self._dynamics.model == 'repurchase' and self._purchase_X1_index.any():
            beta = arguments.get('beta')
            beta_values = None if beta is None else np.asarray(beta, options.dtype).flatten()
            if (beta_values is None or beta_values.size != self.K1
                    or np.isnan(beta_values[self._purchase_X1_index]).any()):
                names = [str(f) for f, p in zip(self._X1_formulations, self._purchase_X1_index) if p]
                raise ValueError(
                    f"With repeat purchases, the coefficients on the purchase-only terms in X1, {names}, separate flow "
                    f"utilities from purchase utilities, so they cannot be concentrated out. Specify beta with one "
                    f"value for each of the {self.K1} terms in X1: np.nan for terms to concentrate out and starting "
                    f"values for {names}."
                )
        arguments['iteration'] = iteration
        arguments['finite_differences'] = True
        arguments.setdefault('check_optimality', 'gradient')
        return super().solve(**arguments)

    def _get_dynamic_perturbations(
            self, parameters: Parameters, theta: Array, epsilon: float) -> Tuple[
                List[Tuple[PanelParameters, PanelParameters]], List[Array]]:
        """Compute panel parameters at plus and minus half of a step epsilon in each direction of theta, and the
        derivatives of beta with respect to each element of theta.
        """
        perturbations: List[Tuple[PanelParameters, PanelParameters]] = []
        beta_derivatives: List[Array] = []
        for p in range(theta.size):
            pair = []
            for sign in (1, -1):
                perturbed_theta = theta.copy()
                perturbed_theta[p] += sign * epsilon / 2
                sigma_p, pi_p, _, _, beta_p, _ = parameters.expand(perturbed_theta)
                pair.append((sigma_p, pi_p, beta_p))
            perturbations.append((pair[0], pair[1]))
            beta_derivatives.append((pair[0][2] - pair[1][2]) / epsilon)
        return perturbations, beta_derivatives

    def _get_dynamic_batches(self, compute_supply: bool) -> List[Array]:
        """Split panels into batches that are each solved by one task: one panel per batch without a supply side, and
        otherwise, panels are spread over twice as many batches as there are processes (one batch without a process
        pool), so that few aggregated matrices are returned.
        """
        panel_ids = self._dynamic_panel_ids
        if not compute_supply:
            return [panel_ids[[i]] for i in range(panel_ids.size)]
        processes = 0 if basics.pool is None else max(1, getattr(basics.pool, '_processes', 1))
        batches = 1 if processes == 0 else min(panel_ids.size, 2 * processes)
        return [b for b in np.array_split(panel_ids, batches) if b.size > 0]

    def _compute_dynamic_delta(
            self, parameters: Parameters, sigma: Array, pi: Array, rho: Array, beta: Array, initial_delta: Array,
            iteration: Iteration, shares_bounds: Bounds, theta: Optional[Array] = None, perturbed: bool = False,
            compute_jacobian: bool = False, compute_supply: bool = False) -> Tuple[
                Array, Array, Dict[Hashable, SolverStats], List[Error], Optional[Array], Optional[Dict[str, Any]]]:
        """Solve for mean utilities panel by panel. If compute_jacobian is True, also differentiate them implicitly
        with respect to theta in the same task (see DynamicPanel.differentiate) and return the Jacobian of mean
        utilities net of any linear parameters in theta. Panels are built where they are solved (in worker processes
        when there is a process pool) from their inputs.

        If compute_supply is True, panels are solved in batches (see PanelBatch), which also aggregate the capital
        delta matrices of their markets by pricing group, and what _compute_dynamic_supply needs is returned.

        With repeat purchases, pyBLP's starting values (by default, the logit inversion) are far from the solution, so
        they are only used for the perturbed fixed points of finite differences, which start at the solved delta.
        Otherwise, mean utilities start from a first-order prediction based on the last solution and its Jacobian, if
        there is one, or from the lifetime logit inversion (see DynamicPanel.initialize_delta), whichever fits shares
        better.

        If implicit differentiation fails for a panel whose mean utilities converged, its rows of the Jacobian are
        computed with finite differences instead. Rows of panels whose mean utilities did not converge are not finite,
        and the failure to converge is reported.

        At non-finite parameters (which optimizers can try after a rejected evaluation, see
        DynamicEvaluationRejectedError), no panel is solved: mean utilities and Jacobians are not finite, and the
        failure is reported.
        """
        if theta is not None and not np.isfinite(theta).all():
            iteration_stats = {t: SolverStats(False, 0, 0) for t in self.unique_market_ids}
            nonfinite = np.full((self.N, 1), np.nan, options.dtype)
            supply = None
            if compute_supply:
                supply = {
                    'capital_deltas': {}, 'added': {}, 'states': {}, 'theta': theta, 'sigma': sigma, 'pi': pi,
                    'beta': beta,
                }
            jacobian = np.full((self.N, np.size(theta)), np.nan, options.dtype) if compute_jacobian else None
            return (
                nonfinite, np.zeros((self.N, 1), np.bool_), iteration_stats, [exceptions.DeltaConvergenceError()],
                jacobian, supply
            )

        check_initial = False
        if self._dynamics.model == 'repurchase' and not perturbed:
            initial_delta = self._predict_dynamic_delta(parameters, theta, beta)
            check_initial = initial_delta is not None

        # with implicit differentiation, parameters at plus and minus half a step in each direction of theta (see
        #   IMPLICIT_THETA_STEP)
        epsilon = IMPLICIT_THETA_STEP
        perturbations: Optional[List[Tuple[PanelParameters, PanelParameters]]] = None
        beta_derivatives: List[Array] = []
        key = self._get_predictor_key(parameters)
        if compute_jacobian:
            assert theta is not None
            theta = np.asarray(theta, options.dtype).flatten()
            perturbations, beta_derivatives = self._get_dynamic_perturbations(parameters, theta, epsilon)

        errors: List[Error] = []
        delta = np.zeros((self.N, 1), options.dtype)
        clipped_shares = np.zeros((self.N, 1), np.bool_)
        raw_jacobian = np.full((self.N, 0 if theta is None else np.size(theta)), np.nan, options.dtype)
        iteration_stats: Dict[Hashable, SolverStats] = {}
        threads = self._get_dynamic_threads(len(self._dynamic_panel_ids))

        def build_task(panel_id: Hashable) -> PanelTask:
            """Describe the work on a panel."""
            initial_jacobian = None
            last = self._dynamic_jacobians.get(panel_id)
            if compute_jacobian and last is not None and last[0] == key:
                initial_jacobian = last[1]
            return PanelTask(
                self._dynamic_inputs[panel_id], (sigma, pi, beta), threads, perturbations, epsilon, initial_jacobian
            )

        def get_initial(panel_id: Hashable) -> Optional[Array]:
            """Get the starting values of a panel's mean utilities."""
            if initial_delta is None:
                return None
            return initial_delta[self._dynamic_panels[panel_id].product_indices]

        def batch_factory(batch: Array) -> Tuple[
                PanelBatch, List[Optional[Array]], Iteration, Bounds, List[Optional[WarmStart]], bool]:
            """Describe the work on a batch of panels along with arguments used to compute their mean utilities."""
            return (
                PanelBatch([build_task(p) for p in batch]), [get_initial(p) for p in batch], iteration, shares_bounds,
                [self._dynamic_warm.get(p) for p in batch], check_initial
            )

        def task_factory(panel_id: Hashable) -> Tuple[
                PanelTask, Optional[Array], Iteration, Bounds, Optional[WarmStart], bool]:
            """Describe the work on a panel along with arguments used to compute its mean utilities."""
            return (
                build_task(panel_id), get_initial(panel_id), iteration, shares_bounds,
                self._dynamic_warm.get(panel_id), check_initial
            )

        # solve panels, one per task without a supply side and in batches with one
        capital_deltas: Dict[Hashable, Array] = {}
        supply_added: Dict[Hashable, bool] = {}
        generated: List[Tuple[Hashable, Tuple[Any, ...]]] = []
        if compute_supply:
            batches = self._get_dynamic_batches(compute_supply)
            for batch, (outputs, aggregates, added) in generate_items(batches, batch_factory, PanelBatch.solve):
                generated.extend(zip(batch, outputs))
                supply_added.update(zip(batch, added))
                for g, matrix in aggregates.items():
                    if g in capital_deltas:
                        capital_deltas[g] += matrix
                    else:
                        capital_deltas[g] = matrix
        else:
            generated = list(generate_items(self._dynamic_panel_ids, task_factory, PanelTask.solve))

        fallback_ids = []
        states: Dict[Hashable, List[Any]] = {}
        for panel_id, (delta_p, clipped_shares_p, stats_p, warm_p, errors_p, jacobian_p, tangents_p) in generated:
            structure = self._dynamic_panels[panel_id]
            if warm_p is not None:
                self._dynamic_warm[panel_id] = warm_p
            delta[structure.product_indices] = delta_p
            clipped_shares[structure.product_indices] = clipped_shares_p
            for index, t in enumerate(structure.market_ids):
                iteration_stats[t] = stats_p if index == 0 else SolverStats(stats_p.converged, 0, 0)
            states[panel_id] = [delta_p.flatten(), None if warm_p is None else warm_p[0], None, None]
            if compute_jacobian:
                jacobian_failed = any(isinstance(e, exceptions.DynamicJacobianConvergenceError) for e in errors_p)
                errors_p = [e for e in errors_p if not isinstance(e, exceptions.DynamicJacobianConvergenceError)]
                converged_p = stats_p.converged and np.isfinite(delta_p).all()
                if jacobian_p is not None and not jacobian_failed:
                    raw_jacobian[structure.product_indices] = jacobian_p
                    self._dynamic_jacobians[panel_id] = (key, jacobian_p)
                    states[panel_id][3] = tangents_p
                elif converged_p:
                    fallback_ids.append(panel_id)
            errors.extend(errors_p)

        supply = None
        if compute_supply:
            supply = {
                'capital_deltas': capital_deltas, 'added': supply_added, 'states': states, 'theta': theta,
                'sigma': sigma, 'pi': pi, 'beta': beta,
            }
        if not compute_jacobian:
            return delta, clipped_shares, iteration_stats, errors, None, supply

        # fall back to finite differences for panels that could not be differentiated (which give Jacobians net of
        #   linear parameters in theta)
        linear_index = ~parameters.eliminated_beta_index.flatten()
        linear_contributions = np.zeros_like(raw_jacobian)
        if linear_index.any():
            true_X1 = self._compute_true_X1(index=linear_index)
            for p, beta_derivative in enumerate(beta_derivatives):
                linear_contributions[:, [p]] = true_X1 @ np.c_[beta_derivative[~parameters.eliminated_beta_index]]
        self._dynamic_differences_converged = len(fallback_ids) == 0
        if fallback_ids:
            fallback_jacobian, fallback_errors = self._compute_dynamic_finite_differences(
                parameters, theta, delta, delta, iteration, shares_bounds, fallback_ids
            )
            for panel_id in fallback_ids:
                indices = self._dynamic_panels[panel_id].product_indices
                raw_jacobian[indices] = fallback_jacobian[indices] + linear_contributions[indices]
            errors.extend(fallback_errors)
            self._dynamic_differences_converged = not fallback_errors
        for panel_id, state in states.items():
            state[2] = raw_jacobian[self._dynamic_panels[panel_id].product_indices]

        # subtract contributions of linear parameters in theta
        jacobian = raw_jacobian - linear_contributions
        self._dynamic_differences_converged &= bool(np.isfinite(jacobian).all())
        return delta, clipped_shares, iteration_stats, errors, jacobian, supply

    def _compute_dynamic_supply(
            self, parameters: Parameters, supply: Dict[str, Any], costs_bounds: Bounds,
            compute_jacobian: bool) -> Tuple[Array, Array, Optional[Array], List[Error]]:
        """Compute transformed marginal costs from the markups of each pricing group, eta_g = Delta_g^-1 Q_g, in which
        Delta_g is the aggregated capital delta matrix of _compute_dynamic_delta and Q_g = sum_m w_m P_m' s_m with
        observed shares. Marginal costs of a product-market row are its price minus its group's markup.

        If compute_jacobian is True, also compute the Jacobian (holding gamma fixed) of omega with respect to theta.
        Since observed shares do not depend on theta, d eta_g / d theta_p = -Delta_g^-1 (d Delta_g / d theta_p) eta_g,
        and the products (d Delta_g / d theta_p) eta_g are computed in batches of panels (see
        PanelTask.differentiate_capital_deltas) from the solved mean utilities and inclusive values and their
        derivatives with respect to theta.

        Groups in which a market did not contribute (because its mean utilities or price derivatives failed) have
        non-finite costs and Jacobians, which pyBLP reports and replaces.
        """
        errors: List[Error] = []
        tilde_costs = np.full((self.N, 1), np.nan, options.dtype)
        clipped_costs = np.zeros((self.N, 1), np.bool_)
        omega_jacobian = None
        if compute_jacobian:
            omega_jacobian = np.full((self.N, parameters.P), np.nan, options.dtype)

        # groups to which every market contributed
        complete: Dict[Hashable, bool] = {g: True for g in self._supply_rows}
        for panel_id in self._dynamic_panel_ids:
            if not supply['added'].get(panel_id, False):
                for t in self._dynamic_panels[panel_id].market_ids:
                    complete[self._supply_market_groups[t]] = False
        if not all(complete.values()):
            errors.append(exceptions.DynamicPriceDerivativesError())

        # markups and costs by group
        etas: Dict[Hashable, Array] = {}
        inverses: Dict[Hashable, Optional[Array]] = {}
        for g, rows in self._supply_rows.items():
            if not complete[g] or g not in supply['capital_deltas']:
                continue
            indices = self._supply_indices[rows]
            shares = np.zeros((self._supply_J[g], 1), options.dtype)
            np.add.at(shares[:, 0], indices, self._supply_row_weights[rows] * self.products.shares[rows, 0])
            with np.errstate(all='ignore'):
                eta, inverse, eta_errors = solve_eta(
                    supply['capital_deltas'][g], shares, keep_capital_delta_inverse=compute_jacobian
                )
            errors.extend(eta_errors)
            costs = self.products.prices[rows] - eta[indices]
            clipped = (costs < costs_bounds[0]) | (costs > costs_bounds[1])
            if clipped.any():
                costs = np.clip(costs, *costs_bounds)
            if self.costs_type == 'linear':
                tilde_costs[rows] = costs
            else:
                assert self.costs_type == 'log'
                if np.any(costs <= 0):
                    errors.append(exceptions.NonpositiveCostsError())
                with np.errstate(all='ignore'):
                    tilde_costs[rows] = np.log(costs)
            clipped_costs[rows] = clipped
            etas[g] = eta.flatten()
            inverses[g] = inverse
        if not compute_jacobian or not etas:
            return tilde_costs, clipped_costs, omega_jacobian, errors

        # products of tangents of the capital delta matrices with markups, computed in batches of panels
        assert omega_jacobian is not None
        epsilon = IMPLICIT_THETA_STEP
        perturbations, _ = self._get_dynamic_perturbations(parameters, supply['theta'], epsilon)
        threads = self._get_dynamic_threads(len(self._dynamic_panel_ids))
        states = supply['states']

        def batch_factory(batch: Array) -> Tuple[PanelBatch, List[Tuple[Any, ...]], Dict[Hashable, Array]]:
            """Describe the differentiation of a batch of panels."""
            tasks = [
                PanelTask(
                    self._dynamic_inputs[p], (supply['sigma'], supply['pi'], supply['beta']), threads, perturbations,
                    epsilon
                ) for p in batch
            ]
            return PanelBatch(tasks), [tuple(states[p]) for p in batch], etas

        # panels whose capital delta matrices were added contribute to the products of the groups with markups
        products: Dict[Hashable, Array] = {}
        batches = []
        for batch in self._get_dynamic_batches(True):
            included = np.array([supply['added'].get(p, False) for p in batch], np.bool_)
            if included.any():
                batches.append(batch[included])
        for batch, (aggregates, succeeded) in generate_items(batches, batch_factory, PanelBatch.differentiate_supply):
            for g, product in aggregates.items():
                products[g] = products[g] + product if g in products else product
            for panel_id, success in zip(batch, succeeded):
                if not success:
                    for t in self._dynamic_panels[panel_id].market_ids:
                        complete[self._supply_market_groups[t]] = False
        if not all(complete[g] for g in etas):
            errors.append(exceptions.DynamicPriceDerivativesError())

        # omega Jacobian by group (columns of linear parameters in gamma are minus their characteristics)
        gamma_characteristics = {
            p: parameter.get_product_characteristic(self) for p, parameter in enumerate(parameters.unfixed)
            if isinstance(parameter, GammaParameter)
        }
        for g, eta in etas.items():
            if not complete[g] or inverses[g] is None:
                continue
            rows = self._supply_rows[g]
            product = products.get(g, np.zeros((self._supply_J[g], parameters.P), options.dtype))
            with np.errstate(all='ignore'):
                eta_jacobian = -(inverses[g] @ product)
                omega_jacobian_g = -eta_jacobian[self._supply_indices[rows]]
                if self.costs_type == 'log':
                    omega_jacobian_g /= np.exp(tilde_costs[rows])
            for p, characteristic in gamma_characteristics.items():
                omega_jacobian_g[:, [p]] = -characteristic[rows]
            omega_jacobian_g[clipped_costs[rows].flat] = 0
            omega_jacobian[rows] = omega_jacobian_g
        return tilde_costs, clipped_costs, omega_jacobian, errors

    @staticmethod
    def _get_dynamic_threads(solves: int) -> int:
        """Choose how many threads each of a number of panel solves may use for Bellman equations: options.dynamic_threads
        if it is set, and otherwise the cores divided among the solves that run at once (one at a time without a
        process pool, and up to one per process with one). With one panel, its delta is solved by one process while the
        others wait, so its solve can use all cores.
        """
        if options.dynamic_threads is not None:
            return max(1, int(options.dynamic_threads))
        processes = 1 if basics.pool is None else max(1, getattr(basics.pool, '_processes', 1))
        return max(1, (os.cpu_count() or 1) // max(1, min(solves, processes)))

    @staticmethod
    def _get_predictor_key(parameters: Parameters) -> Tuple:
        """Identify the unfixed parameters, so that a prediction is only made for the same parameterization."""
        return tuple((type(p).__name__, tuple(p.location)) for p in parameters.unfixed)

    def _store_dynamic_predictor(
            self, parameters: Parameters, theta: Array, iv_delta: Array, jacobian: Array, converged: bool) -> None:
        """Remember mean utilities net of linear parameters in theta and their finite-difference Jacobian, which are
        used to predict mean utilities at the next parameters. Nothing is stored unless mean utilities and all
        perturbed fixed points converged: otherwise, a failed solve at a poor trial point (which optimizers soon move
        away from) would set the start at the next trial point, even one close to the last solution, and on the BLP
        automobile data this made the next solve fail too.
        """
        if not converged or not self._dynamic_differences_converged:
            return
        if np.isfinite(iv_delta).all() and np.isfinite(jacobian).all():
            theta = np.asarray(theta, options.dtype).flatten()
            self._dynamic_predictor = (self._get_predictor_key(parameters), theta, iv_delta.copy(), jacobian.copy())

    def _predict_dynamic_delta(self, parameters: Parameters, theta: Optional[Array], beta: Array) -> Optional[Array]:
        """Predict mean utilities at theta with a first-order expansion around the last solution, if there is one."""
        if theta is None or self._dynamic_predictor is None:
            return None
        key, last_theta, last_iv_delta, jacobian = self._dynamic_predictor
        theta = np.asarray(theta, options.dtype).flatten()
        if key != self._get_predictor_key(parameters) or theta.shape != last_theta.shape:
            return None
        delta = last_iv_delta + jacobian @ (theta - last_theta)[:, None]
        if not parameters.eliminated_beta_index.all():
            theta_beta = np.c_[beta[~parameters.eliminated_beta_index]]
            delta += self._compute_true_X1(index=~parameters.eliminated_beta_index.flatten()) @ theta_beta
        return delta if np.isfinite(delta).all() else None

    def _compute_dynamic_finite_differences(
            self, parameters: Parameters, theta: Array, delta: Array, fallback_delta: Array, iteration: Iteration,
            shares_bounds: Bounds, panel_ids: Optional[Sequence[Hashable]] = None) -> Tuple[Array, List[Error]]:
        """Compute the Jacobian of mean utilities, net of any linear parameters in theta, with respect to theta with
        central finite differences. Also return errors: if any perturbed fixed point failed to converge or had
        non-finite values, the Jacobian is unreliable, which is reported so that error_behavior applies to it.

        This gives the same Jacobian as perturbing theta one parameter at a time in Problem, but the perturbed fixed
        points of all parameters and panels are solved in one batch, so that they are solved in parallel when there is
        a process pool (with one panel, they are the only source of parallelism). Each starts at the solved delta and
        at the last solution's inclusive values, and solutions at perturbed parameters are not used to start later
        solves. As in Problem, non-finite perturbed mean utilities are replaced with fallback values (the last
        iteration's delta).

        If panel_ids is specified, only the perturbed fixed points of these panels are solved, and only their rows of
        the Jacobian are valid.
        """
        if panel_ids is None:
            panel_ids = list(self._dynamic_panel_ids)
        epsilon = self._dynamics.finite_differences_epsilon
        theta = np.asarray(theta, options.dtype).flatten()
        expanded: Dict[Tuple[int, int], Tuple[Array, ...]] = {}
        for p in range(theta.size):
            for sign in (1, -1):
                perturbed_theta = theta.copy()
                perturbed_theta[p] += sign * epsilon / 2
                expanded[(p, sign)] = parameters.expand(perturbed_theta)

        def task_factory(key: Tuple[int, int, Hashable]) -> Tuple[
                PanelTask, Array, Iteration, Bounds, Optional[WarmStart], bool]:
            """Describe the work on a panel at perturbed parameters along with arguments used to compute its mean
            utilities.
            """
            p, sign, panel_id = key
            sigma, pi, rho, _, beta, _ = expanded[(p, sign)]
            task = PanelTask(self._dynamic_inputs[panel_id], (sigma, pi, beta), threads)
            initial_delta = delta[self._dynamic_panels[panel_id].product_indices]
            return task, initial_delta, iteration, shares_bounds, self._dynamic_warm.get(panel_id), False

        perturbed_deltas = {k: np.full((self.N, 1), np.nan, options.dtype) for k in expanded}
        keys = [(p, sign, panel_id) for p, sign in expanded for panel_id in panel_ids]
        threads = self._get_dynamic_threads(len(keys))
        failures = 0
        for (p, sign, panel_id), outputs in generate_items(keys, task_factory, PanelTask.solve):
            indices = self._dynamic_panels[panel_id].product_indices
            perturbed_deltas[(p, sign)][indices] = outputs[0]
            if not outputs[2].converged or not np.isfinite(outputs[0]).all():
                failures += 1
        self._dynamic_differences_converged = failures == 0
        errors: List[Error] = []
        if failures > 0:
            errors.append(exceptions.DynamicFiniteDifferencesConvergenceError(failures, len(keys)))

        # subtract contributions of linear parameters in theta, as for the delta used to compute the objective
        jacobian = np.zeros((self.N, theta.size), options.dtype)
        linear_index = ~parameters.eliminated_beta_index.flatten()
        for p in range(theta.size):
            iv_deltas = []
            for sign in (1, -1):
                perturbed_delta = perturbed_deltas[(p, sign)]
                bad_index = ~np.isfinite(perturbed_delta)
                perturbed_delta[bad_index] = fallback_delta[bad_index]
                if linear_index.any():
                    beta = expanded[(p, sign)][4]
                    theta_beta = np.c_[beta[~parameters.eliminated_beta_index]]
                    perturbed_delta = perturbed_delta - self._compute_true_X1(index=linear_index) @ theta_beta
                iv_deltas.append(perturbed_delta)
            jacobian[:, [p]] = (iv_deltas[0] - iv_deltas[1]) / epsilon
        return jacobian, errors

    def _expand_panel_parameters(
            self, sigma: Optional[Any], pi: Optional[Any], beta: Optional[Any]) -> PanelParameters:
        """Expand parameters given as in DynamicProblem.compute_shares to what panels are built from."""
        if self._dynamics.model == 'repurchase' and self._purchase_X1_index.any():
            beta_values = None if beta is None else np.asarray(beta, options.dtype).flatten()
            if (beta_values is None or beta_values.size != self.K1
                    or np.isnan(beta_values[self._purchase_X1_index]).any()):
                raise ValueError(
                    f"With repeat purchases, beta must have {self.K1} values, which are finite for purchase-only terms "
                    f"in X1."
                )
        parameters = Parameters(self, sigma, pi, beta=beta, allow_linear_nans=True)
        sigma, pi, rho, _, beta, _ = parameters.expand(parameters.compress())
        return sigma, pi, beta

    def _build_panels(
            self, sigma: Optional[Any], pi: Optional[Any], beta: Optional[Any]) -> Dict[Hashable, DynamicPanel]:
        """Build all panels at the given parameters."""
        panel_parameters = self._expand_panel_parameters(sigma, pi, beta)
        return {p: DynamicPanel(self._dynamic_inputs[p], *panel_parameters) for p in self._dynamic_panel_ids}

    def _compute_dynamic_price_derivatives(
            self, sigma: Array, pi: Array, beta: Array, delta: Array, market_ids: Sequence[Hashable]) -> Tuple[
                Dict[Hashable, Tuple[Array, Array, Array]], List[Error]]:
        """Compute the factors of the derivatives of shares with respect to prices of products sold in the same period
        (see DynamicPanel.compute_price_factors) in each of the markets, at mean utilities that solve the share
        equations. All periods of a market's panel are solved to compute its derivatives. Markets of panels that failed
        are not in the returned mapping.
        """
        self._initialize_price_derivatives()
        panel_parameters = self._expand_panel_parameters(sigma, pi, beta)
        wanted = set(market_ids)
        panel_ids = [
            p for p in self._dynamic_panel_ids if any(t in wanted for t in self._dynamic_panels[p].market_ids)
        ]
        threads = self._get_dynamic_threads(len(panel_ids))

        def task_factory(panel_id: Hashable) -> Tuple[Any, ...]:
            """Describe the work on a panel along with arguments used to compute its price derivatives."""
            structure = self._dynamic_panels[panel_id]
            indices = [self._product_market_indices[t] for t in structure.market_ids]
            warm = self._dynamic_warm.get(panel_id)
            return (
                PanelTask(self._dynamic_inputs[panel_id], panel_parameters, threads),
                delta[structure.product_indices].flatten(), None if warm is None else warm[0],
                [self._X1_price_derivatives[i] for i in indices], [self._X2_price_derivatives[i] for i in indices]
            )

        factors: Dict[Hashable, Tuple[Array, Array, Array]] = {}
        errors: List[Error] = []
        for panel_id, (factors_p, errors_p) in generate_items(
                panel_ids, task_factory, PanelTask.compute_price_derivatives):
            errors.extend(errors_p)
            if factors_p is not None:
                for t, factors_t in zip(self._dynamic_panels[panel_id].market_ids, factors_p):
                    if t in wanted:
                        factors[t] = factors_t
        return factors, errors

    def _compute_dynamic_costs(
            self, sigma: Array, pi: Array, beta: Array, delta: Array, market_ids: Sequence[Hashable],
            firm_ids: Optional[Array] = None, ownership: Optional[Array] = None) -> Tuple[Array, List[Error]]:
        """Compute marginal costs of all products in the pricing groups of the markets (a market's own group without
        pricing_ids), with NaN for the rows of other groups, from firms' first-order conditions with observed prices
        and shares (see _compute_dynamic_supply): c = p - Delta_g^-1 Q_g. By default, use the firm_ids or ownership
        of product_data, and otherwise the specified ones, which have one row for each product. Groups in which the
        price derivatives of a market failed have NaN costs.
        """
        if firm_ids is None and ownership is None:
            if self.products.ownership.shape[1] > 0:
                ownership = self.products.ownership
            elif self.products.firm_ids.shape[1] > 0:
                firm_ids = self.products.firm_ids
            else:
                raise KeyError(
                    "Marginal costs require firm_ids or ownership, either in product_data or as an argument."
                )
        self._initialize_supply_groups()
        groups = {self._supply_market_groups[t] for t in market_ids}
        group_markets = [t for t in self.unique_market_ids if self._supply_market_groups[t] in groups]
        factors, errors = self._compute_dynamic_price_derivatives(sigma, pi, beta, delta, group_markets)

        # aggregate capital delta matrices
        capital_deltas: Dict[Hashable, Array] = {}
        complete: Dict[Hashable, bool] = {g: True for g in groups}
        for t in group_markets:
            g = self._supply_market_groups[t]
            if t not in factors:
                complete[g] = False
                continue
            rows = self._product_market_indices[t]
            firm_codes = ownership_t = None
            if ownership is not None:
                ownership_t = ownership[rows][:, :rows.size].astype(options.dtype)
            else:
                assert firm_ids is not None
                firm_codes = np.unique(firm_ids[rows, 0], return_inverse=True)[1].flatten().astype(np.int64)
            matrix = compute_capital_delta(factors[t], firm_codes, ownership_t)
            if g not in capital_deltas:
                capital_deltas[g] = np.zeros((self._supply_J[g], self._supply_J[g]), options.dtype)
            indices = self._supply_indices[rows]
            capital_deltas[g][np.ix_(indices, indices)] += self._supply_weights[t] * matrix

        # solve first-order conditions
        costs = np.full((self.N, 1), np.nan, options.dtype)
        for g in groups:
            if not complete[g]:
                continue
            rows = self._supply_rows[g]
            indices = self._supply_indices[rows]
            shares = np.zeros((self._supply_J[g], 1), options.dtype)
            np.add.at(shares[:, 0], indices, self._supply_row_weights[rows] * self.products.shares[rows, 0])
            with np.errstate(all='ignore'):
                eta, _, eta_errors = solve_eta(capital_deltas[g], shares)
            errors.extend(eta_errors)
            costs[rows] = self.products.prices[rows] - eta[indices]
        return costs, errors

    def compute_shares(
            self, delta: Any, sigma: Optional[Any] = None, pi: Optional[Any] = None,
            beta: Optional[Any] = None) -> Array:
        r"""Compute market shares implied by the dynamic model at given mean utilities and nonlinear parameters.

        This can be used to simulate data from the model (initialize the problem with placeholder shares, compute
        shares at chosen :math:`\delta`, :math:`\Sigma`, and :math:`\Pi`, and initialize a new problem with them) or to
        compute counterfactual shares.

        For counterfactual prices, initialize a new problem with the new prices in ``product_data`` (and the same
        formulations and agents), so that random coefficients and demographic interactions on prices, and with repeat
        purchases the purchase-only terms, use them. Pass mean utilities that change only by the mean utility of the
        price terms: :math:`\delta + (X_1^\text{new} - X_1)\beta` over the columns of :math:`X_1` that contain prices,
        with :math:`X_1` evaluated without absorbed fixed effects. Changing :math:`\delta` alone in the original problem
        is not the same: with repeat purchases, :math:`\delta` minus the purchase-only terms is the flow utility of
        holding a product, which is received in every period that it is held, so the change would act as a change in
        flow utility rather than in the price paid once, and random coefficients would still apply to the old prices.

        Parameters
        ----------
        delta : `array-like`
            Mean utilities :math:`\delta`, one for each product.
        sigma : `array-like, optional`
            Values of :math:`\Sigma`, configured as in :meth:`Problem.solve`.
        pi : `array-like, optional`
            Values of :math:`\Pi`, configured as in :meth:`Problem.solve`.
        beta : `array-like, optional`
            Values of :math:`\beta`. With repeat purchases, values on purchase-only terms in :math:`X_1` must be
            specified, since they separate flow utilities from purchase utilities. Other values are ignored.

        Returns
        -------
        `ndarray`
            Market shares, :math:`s_{jt}`, one for each product.

        """
        delta = np.c_[np.asarray(delta, options.dtype)]
        if delta.shape != (self.N, 1):
            raise ValueError(f"delta must be a vector with {self.N} elements.")
        shares = np.zeros((self.N, 1), options.dtype)
        for panel_id, panel in self._build_panels(sigma, pi, beta).items():
            indices = self._dynamic_panels[panel_id].product_indices
            with single_threaded_blas():
                shares[indices, 0] = panel.compute_shares(delta[indices].flatten())[0]
        return shares

    def compute_dynamics(
            self, delta: Any, sigma: Optional[Any] = None, pi: Optional[Any] = None,
            beta: Optional[Any] = None, inclusive_values: Optional[Mapping[Hashable, Array]] = None) -> Dict[Hashable, Dict[str, Any]]:
        r"""Compute outputs of consumers' dynamic problem at given mean utilities and nonlinear parameters.

        Parameters
        ----------
        delta : `array-like`
            Mean utilities :math:`\delta`, one for each product, such as :attr:`ProblemResults.delta`.
        sigma : `array-like, optional`
            Values of :math:`\Sigma`, configured as in :meth:`Problem.solve`, such as :attr:`ProblemResults.sigma`.
        pi : `array-like, optional`
            Values of :math:`\Pi`, configured as in :meth:`Problem.solve`, such as :attr:`ProblemResults.pi`.
        beta : `array-like, optional`
            Values of :math:`\beta`, such as :attr:`ProblemResults.beta`. With repeat purchases, values on
            purchase-only terms in :math:`X_1` must be specified.

        Returns
        -------
        `dict`
            Mapping from panel IDs to dictionaries with the following keys. Arrays with :math:`T` rows have one row for
            each period of the panel, in order, and arrays with :math:`I` columns have one column for each agent.

                - **market_ids** - Market IDs of the periods, in order.
                - **product_indices** - Rows of ``product_data`` in the panel, ordered by period.
                - **shares** - Predicted market shares of these products.
                - **belief_probabilities** - With Bayesian beliefs, the posterior probability of the second
                  regime in each period for each agent.
                - **gamma0**, **gamma1**, **innovation_sd** - OLS AR(1) parameters of each agent when using
                  fitted beliefs and a positive discount factor.
                - **grid_lower**, **grid_upper** - Bounds of each agent's grid of inclusive values (if the discount
                  factor is positive).

            With one-time purchases, dictionaries also have the following keys.

                - **inclusive_values** - :math:`T \times I` logit inclusive values, :math:`w_{it}`.
                - **expected_values** - :math:`T \times I` values :math:`E[V_i(w') \mid w_{it}]`.
                - **waiting_probabilities** - :math:`T \times I` probabilities of not buying.
                - **potential_buyers** - :math:`T \times I` masses of each type still in the market.
                - **probabilities** - Purchase probabilities with one row per product and :math:`I` columns.

            With repeat purchases, dictionaries also have the following keys. Holdings are indexed by :math:`h = 0`
            for no product and :math:`h = 1 + p` for the :math:`p`-th product in the panel (ordered as in
            ``product_indices``).

                - **inclusive_values** - :math:`T \times I` inclusive values, :math:`x_{it}`, which are consistent
                  with the value functions that they imply.
                - **choice_values** - Choice-specific values :math:`\delta_{ijt}` with one row per product and
                  :math:`I` columns.
                - **flow_utilities** - Flow utilities :math:`f_{ijt}` with one row per product and :math:`I` columns.
                - **purchase_probabilities** - :math:`T \times I` fractions of each type in the market that buy a
                  product.
                - **holdings** - :math:`T \times I \times (1 + N_p)` masses of each type with each holding at the
                  start of each period (before purchases), where :math:`N_p` is the number of products in the panel.
                - **flow_grid_lower**, **flow_grid_upper** - Bounds of each agent's grid of flow utilities (if the
                  discount factor is positive and ``flow_grid_points`` is an integer).

        """
        delta = np.c_[np.asarray(delta, options.dtype)]
        if delta.shape != (self.N, 1):
            raise ValueError(f"delta must be a vector with {self.N} elements.")
        dynamics = {}
        for panel_id, panel in self._build_panels(sigma, pi, beta).items():
            structure = self._dynamic_panels[panel_id]
            x_in = None if inclusive_values is None else inclusive_values.get(panel_id)
            with single_threaded_blas():
                shares, details = panel.compute_shares(
                    delta[structure.product_indices].flatten(), keep_details=True, inclusive_values=x_in
                )
            if self._dynamics.beliefs is not None and 'belief_probabilities' not in details:
                # Myopic consumers still update their beliefs, even though choices require no Bellman solve.
                details['belief_probabilities'] = self._dynamics.beliefs.filter(details['inclusive_values'])
            dynamics[panel_id] = {
                'market_ids': structure.market_ids,
                'product_indices': structure.product_indices,
                'shares': shares,
                **details,
            }
        return dynamics
