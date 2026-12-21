"""Inference and quantity-based post-estimation for Box–Cox demand."""

from typing import Any, Mapping, Optional, Tuple

import numpy as np
import scipy.linalg
import scipy.optimize

from .problem_results import ProblemResults
from ..configurations.integration import Integration
from ..markets.economy_results_market import EconomyResultsMarket
from ..utilities.algebra import vech_to_full
from ..utilities.basics import Array
from ..utilities.statistics import (
    compute_gmm_parameter_covariances, compute_gmm_weights, compute_sigma_squared_vector_covariances,
)


def _power_derivative(log_prices: Array, power: float) -> Array:
    """Differentiate (p ** power - 1) / power with respect to power, including its limit at zero."""
    z = power * log_prices
    small = np.abs(z) < 1e-3
    ratio = np.empty_like(z)
    x = z[small]
    ratio[small] = 0.5 + x * (1 / 3 + x * (1 / 8 + x * (1 / 30 + x / 144)))
    x = z[~small]
    ratio[~small] = (x * np.exp(x) - np.expm1(x)) / np.square(x)
    return np.square(log_prices) * ratio


def _market_xi_power_derivative(
    market: EconomyResultsMarket, power: float, log_price_budget: Array,
) -> tuple:
    """Implicitly differentiate the share inversion while holding beta and other parameters fixed."""
    probabilities, conditionals = market.compute_probabilities()
    transform_derivative = _power_derivative(np.log(market.products.prices), power)
    target_derivative = -market.products.shares * log_price_budget
    for k, column in enumerate(market._X2_formulations):
        if 'prices' in column.names:
            mu_derivative = transform_derivative * market.compute_single_random_coefficient(k) / market.epsilon_scale
            direct = market.compute_shares_by_variable_jacobian(mu_derivative, probabilities, conditionals)
            target_derivative -= direct.sum(axis=1, keepdims=True)

    shares_by_delta = market.compute_shares_by_xi_jacobian(probabilities, conditionals)
    xi_derivative = scipy.linalg.solve(shares_by_delta, target_derivative)
    for k, column in enumerate(market._X1_formulations):
        if 'prices' in column.names:
            xi_derivative -= market.beta[k] * transform_derivative
    return xi_derivative, []


class _QuantityDemand:
    """Product demand per potential consumer and its derivatives in one market."""

    def __init__(
        self, market: EconomyResultsMarket, power: float, budget: Array, prices: Optional[Array],
    ) -> None:
        self.market = market
        self.power = power
        if prices is None:
            self.prices = market.products.prices
            self.probabilities, self.conditionals = market.compute_probabilities()
        else:
            if not np.isfinite(prices).all() or (prices <= 0).any():
                raise ValueError("Box–Cox prices must be finite and strictly positive.")
            self.prices = prices
            delta = market.update_delta_with_variable('prices', prices)
            mu = market.update_mu_with_variable('prices', prices)
            self.probabilities, self.conditionals = market.compute_probabilities(delta, mu)
        self.scale = np.exp((1 - power) * (np.log(budget) - np.log(self.prices)))
        self.choices = self.probabilities @ market.agent_weights
        self.quantities = self.scale * self.choices

    def _choice_jacobian(self, derivatives: Array) -> Array:
        return self.market.compute_shares_by_variable_jacobian(derivatives, self.probabilities, self.conditionals)

    def jacobian(self) -> Array:
        derivatives = self.market.compute_utility_derivatives('prices', self.prices)
        jacobian = self.scale * self._choice_jacobian(derivatives)
        index = np.arange(self.market.J)
        jacobian[index, index] += (self.quantities * (self.power - 1) / self.prices).ravel()
        return jacobian

    def hessian(self) -> Array:
        derivatives = self.market.compute_utility_derivatives('prices', self.prices)
        second_derivatives = self.market.compute_utility_derivatives('prices', self.prices, order=2)
        choice_jacobian = self._choice_jacobian(derivatives)
        choice_hessian = self.market.compute_shares_by_variable_hessian(
            derivatives, second_derivatives, self.probabilities, self.conditionals,
        )
        hessian = self.scale[..., None] * choice_hessian
        scale_derivative = self.scale * (self.power - 1) / self.prices
        adjustment = scale_derivative * choice_jacobian
        index = np.arange(self.market.J)
        hessian[index, index, :] += adjustment
        hessian[index, :, index] += adjustment
        hessian[index, index, index] += (
            (self.power - 1) * (self.power - 2) * self.quantities / np.square(self.prices)
        ).ravel()
        return hessian

    def elasticities(self) -> Array:
        return self.jacobian() * self.prices.T / self.quantities

    def curvature(self) -> Array:
        derivatives = self.market.compute_utility_derivatives('prices', self.prices)
        second_derivatives = self.market.compute_utility_derivatives('prices', self.prices, order=2)
        choice_first, choice_second = self.market.compute_shares_by_variable_own_derivatives(
            derivatives, second_derivatives, self.probabilities, self.conditionals,
        )
        scale_first = self.scale * (self.power - 1) / self.prices
        first = self.scale * choice_first + (self.power - 1) * self.quantities / self.prices
        second = (
            self.scale * choice_second
            + 2 * scale_first * choice_first
            + (self.power - 1) * (self.power - 2) * self.quantities / np.square(self.prices)
        )
        elasticities = np.divide(
            first * self.prices, self.quantities, out=np.full_like(self.quantities, np.nan), where=self.quantities > 0,
        )
        rho = np.divide(
            self.quantities * second, np.square(first), out=np.full_like(self.quantities, np.nan), where=first != 0,
        )
        return np.c_[elasticities, rho]

    def diversion(self) -> Array:
        jacobian = self.jacobian().T.copy()
        own = jacobian.diagonal().copy()
        np.fill_diagonal(jacobian, -jacobian.sum(axis=1))
        return -jacobian / own[:, None]


def _market_quantity_statistic(
    market: EconomyResultsMarket, power: float, statistic: str, budget: Array, prices: Optional[Array],
) -> tuple:
    demand = _QuantityDemand(market, power, budget, prices)
    value = getattr(demand, statistic)
    return (value() if callable(value) else value), []


def _market_bertrand(
    market: EconomyResultsMarket,
    power: float,
    statistic: str,
    budget: Array,
    firm_ids: Optional[Array],
    ownership: Optional[Array],
) -> tuple:
    demand = _QuantityDemand(market, power, budget, None)
    ownership = market.get_ownership_matrix(firm_ids, ownership)
    jacobian = demand.jacobian()
    capital_delta = -ownership * jacobian.T
    markup = scipy.linalg.solve(capital_delta, demand.quantities)
    if statistic == 'costs':
        return demand.prices - markup, []

    capital_delta_derivatives = -ownership[..., None] * demand.hessian().swapaxes(0, 1)
    negative_foc_jacobian = capital_delta - jacobian + np.einsum(
        'jkl,k->jl', capital_delta_derivatives, markup.ravel(),
    )
    return scipy.linalg.solve(negative_foc_jacobian, capital_delta), []


def _market_equilibrium_prices(
    market: EconomyResultsMarket,
    power: float,
    budget: Array,
    firm_ids: Optional[Array],
    ownership: Optional[Array],
    costs: Optional[Array],
    prices: Optional[Array],
) -> tuple:
    if costs is None:
        costs, _ = _market_bertrand(market, power, 'costs', budget, None, None)
    ownership = market.get_ownership_matrix(firm_ids, ownership)
    if prices is None:
        prices = market.products.prices
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Box–Cox prices must be finite and strictly positive.")

    def objective(log_prices: Array) -> tuple:
        candidate_prices = np.exp(log_prices[:, None])
        demand = _QuantityDemand(market, power, budget, candidate_prices)
        jacobian = demand.jacobian()
        margin = candidate_prices - costs
        owned_jacobian = ownership * jacobian.T
        residual = demand.quantities + owned_jacobian @ margin
        residual_jacobian = jacobian + owned_jacobian + np.einsum(
            'jkl,k->jl', ownership[..., None] * demand.hessian().swapaxes(0, 1), margin.ravel(),
        )
        normalized = residual / demand.quantities
        log_price_jacobian = (residual_jacobian - normalized * jacobian) * candidate_prices.T / demand.quantities
        return normalized.ravel(), log_price_jacobian

    result = scipy.optimize.root(objective, np.log(prices.ravel()), jac=True, options={'xtol': 1e-10})
    if not np.isfinite(result.x).all() or np.linalg.norm(result.fun, np.inf) > 1e-8:
        raise RuntimeError(f"Box–Cox equilibrium prices failed in market {market.t!r}: {result.message}")
    return np.exp(result.x[:, None]), []


def _group_quantity_costs(group, power, budgets, firm_ids, ownership):
    """Recover a common cost per product from the weighted quantity-demand first-order conditions."""
    matrices = group.get_ownership_matrices(firm_ids, ownership)
    demands = [_QuantityDemand(m, power, b, None) for m, b in zip(group.markets, budgets)]
    capital_delta = group.aggregate_matrices([-o * d.jacobian().T for o, d in zip(matrices, demands)])
    quantities = group.aggregate_vectors([d.quantities for d in demands])
    markup = scipy.linalg.solve(capital_delta, quantities)
    return [d.prices - m for d, m in zip(demands, group.disaggregate(markup))], []


def _group_quantity_prices(group, power, budgets, firm_ids, ownership, costs, prices):
    """Solve the common-price Bertrand equations, allowing a product's costs to vary across markets."""
    if costs is None:
        costs, _ = _group_quantity_costs(group, power, budgets, None, None)
    if prices is None:
        prices = [m.products.prices for m in group.markets]
    initial = group.average_vectors(prices)
    if np.any(initial <= 0) or not np.isfinite(initial).all():
        raise ValueError("Box–Cox starting prices must be finite and positive.")
    matrices = group.get_ownership_matrices(firm_ids, ownership)
    scale = group.aggregate_vectors([
        _QuantityDemand(m, power, b, None).quantities for m, b in zip(group.markets, budgets)
    ])

    def objective(log_prices):
        p = np.exp(log_prices[:, None])
        residuals, derivatives = [], []
        for m, b, o, c, pm in zip(group.markets, budgets, matrices, costs, group.disaggregate(p)):
            demand = _QuantityDemand(m, power, b, pm)
            jac = demand.jacobian()
            margin = pm - c
            residuals.append(demand.quantities + (o * jac.T) @ margin)
            second = np.einsum('jkl,k->jl', o[..., None] * demand.hessian().swapaxes(0, 1), margin.ravel())
            derivatives.append(jac + o * jac.T + second)
        return (group.aggregate_vectors(residuals) / scale).ravel(), group.aggregate_matrices(derivatives) * p.T / scale

    solution = scipy.optimize.root(objective, np.log(initial.ravel()), jac=True, options={'xtol': 1e-10})
    if not np.isfinite(solution.x).all() or np.linalg.norm(solution.fun, np.inf) > 1e-8:
        raise RuntimeError(f"Box–Cox equilibrium prices failed in pricing group {group.g!r}: {solution.message}")
    return group.disaggregate(np.exp(solution.x[:, None])), []


class BoxCoxResults:
    """Box–Cox GMM estimates, joint inference, and demand in quantity units.

    `parameters` and `parameter_covariances` use pyBLP's parameter ordering followed by the
    common power when it was estimated. As in pyBLP, divide the asymptotic covariance by the
    number of products for the sampling covariance. `choice_results` is the native pyBLP fit
    conditional on the selected power, with choice probabilities as its market shares.
    """

    def __init__(
        self,
        power: float,
        estimated_power: bool,
        fit: ProblemResults,
        budget: Array,
        quantity_shares: Array,
        log_price_budget: Array,
        step: int,
        first_step: Optional[Tuple[float, ProblemResults]] = None,
    ) -> None:
        self.lambda_ = power
        self.lambda_se = np.nan
        self.choice_results = fit
        self.problem = fit.problem
        self.budget = budget.copy()
        self.quantity_shares = quantity_shares.copy()
        self.choice_shares = fit.problem.products.shares.copy()
        self.step = step
        self.first_step = first_step
        self.converged = fit.converged
        self.beta, self.sigma, self.pi, self.rho = fit.beta, fit.sigma, fit.pi, fit.rho
        self.delta, self.xi = fit.delta, fit.xi
        self.W, self.updated_W = fit.W, fit.updated_W
        self.objective = fit.objective
        self.parameters = fit.parameters.copy()
        self.parameter_labels = list(fit.theta_labels) + [
            label for label, eliminated in zip(fit.beta_labels, fit._parameters.eliminated_beta_index.flat) if eliminated
        ]
        self.moments = fit.moments
        self.moments_jacobian = fit.moments_jacobian.copy()
        self.moments_covariances = fit.moments_covariances
        self.parameter_covariances = fit.parameter_covariances.copy()
        self.xi_by_lambda_jacobian = None

        if estimated_power:
            derivative = fit._combine_arrays(
                _market_xi_power_derivative, fit._select_market_ids(), fixed_args=(power,),
                market_args=(log_price_budget,),
            )
            if self.problem._absorb_demand_ids is not None:
                derivative, errors = self.problem._absorb_demand_ids(derivative)
                self.problem._handle_errors(errors, 'raise')
            self.xi_by_lambda_jacobian = derivative
            power_jacobian = self.problem.products.ZD.T @ derivative / self.problem.N
            self.moments_jacobian = np.c_[self.moments_jacobian, power_jacobian]
            if np.linalg.matrix_rank(self.moments_jacobian) < self.moments_jacobian.shape[1]:
                raise ValueError("The Box–Cox moment Jacobian is rank deficient. Check the identifying instruments.")

            covariance_W = self.W
            if fit._se_type == 'unadjusted' and step == 1:
                covariance_W, errors = compute_gmm_weights(self.moments_covariances)
                self.problem._handle_errors(errors, 'raise')
            self.parameter_covariances, errors = compute_gmm_parameter_covariances(
                covariance_W, self.moments_covariances, self.moments_jacobian, fit._se_type,
            )
            self.problem._handle_errors(errors, 'raise')
            self.parameters = np.vstack([self.parameters, [[power]]])
            self.parameter_labels.append('lambda')

        self.parameter_se = np.sqrt(np.diag(self.parameter_covariances)[:, None] / self.problem.N)
        parameters = fit._parameters
        self.sigma_se, self.pi_se, self.rho_se, _, self.beta_se, _ = parameters.expand(
            self.parameter_se[:parameters.P], nullify=True,
        )
        stop = parameters.P + parameters.eliminated_beta_index.sum()
        self.beta_se[parameters.eliminated_beta_index] = self.parameter_se[parameters.P:stop].ravel()
        sigma_vector_covariances = parameters.extract_sigma_vector_covariances(
            self.parameter_covariances[:parameters.P, :parameters.P],
        )
        sigma_squared_covariances = compute_sigma_squared_vector_covariances(self.sigma, sigma_vector_covariances)
        self.sigma_squared_se = vech_to_full(
            np.sqrt(np.diag(sigma_squared_covariances)[:, None] / self.problem.N), self.problem.K2,
        )
        if estimated_power:
            self.lambda_se = self.parameter_se[-1, 0]

    def __str__(self) -> str:
        return f"Box–Cox GMM (step {self.step}, lambda = {self.lambda_:.8g}, objective = {self.objective.item():.8g})"

    def _budget_for(self, market_id: Optional[Any]) -> Array:
        return self.budget if market_id is None else self.budget[self.problem._product_market_indices[market_id]]

    def _compute_quantity_statistic(self, statistic: str, prices: Optional[Any], market_id: Optional[Any]) -> Array:
        fit = self.choice_results
        markets = fit._select_market_ids(market_id)
        prices = fit._coerce_optional_prices(prices, markets)
        return fit._combine_arrays(
            _market_quantity_statistic, markets, (self.lambda_, statistic), (self._budget_for(market_id), prices),
        )

    def compute_probabilities(
        self, prices: Optional[Any] = None, delta: Optional[Any] = None, agent_data: Optional[Mapping] = None,
        integration: Optional[Integration] = None, market_id: Optional[Any] = None,
    ) -> Array:
        """Compute agent-level choice probabilities, with optional raw price and integration overrides."""
        return self.choice_results.compute_probabilities(prices, delta, agent_data, integration, market_id)

    def compute_choice_shares(self, prices: Optional[Any] = None, market_id: Optional[Any] = None) -> Array:
        """Compute the market shares of inside choices."""
        return self._compute_quantity_statistic('choices', prices, market_id)

    def compute_shares(self, prices: Optional[Any] = None, market_id: Optional[Any] = None) -> Array:
        """Compute expected quantities sold per potential consumer."""
        return self._compute_quantity_statistic('quantities', prices, market_id)

    def compute_demand_jacobians(self, market_id: Optional[Any] = None, *, prices: Optional[Any] = None) -> Array:
        """Compute first derivatives of quantity shares with respect to raw prices."""
        return self._compute_quantity_statistic('jacobian', prices, market_id)

    def compute_demand_hessians(self, market_id: Optional[Any] = None, *, prices: Optional[Any] = None) -> Array:
        """Compute second derivatives of quantity shares with respect to raw prices."""
        return self._compute_quantity_statistic('hessian', prices, market_id)

    def compute_elasticities(self, market_id: Optional[Any] = None, *, prices: Optional[Any] = None) -> Array:
        """Compute own- and cross-price elasticities of quantities."""
        return self._compute_quantity_statistic('elasticities', prices, market_id)

    def compute_demand_curvature(
        self, name: Optional[str] = 'prices', market_id: Optional[Any] = None, *, prices: Optional[Any] = None,
    ) -> Array:
        """Compute own-price elasticities and Miravete-Seim-Thurk curvature of quantity demand.

        Returns a J_t x 2 array (stacked across markets if market_id is None): column 0 is own-price
        quantity elasticity and column 1 is rho_j = q_j * (d2q_j / dp_j2) / (dq_j / dp_j)^2.
        Under single-product, single-market pricing, pass-through is tau_j = 1 / (2 - rho_j).
        """
        if name != 'prices':
            raise ValueError("Box-Cox demand curvature is only defined with respect to 'prices'.")
        return self._compute_quantity_statistic('curvature', prices, market_id)

    def compute_diversion_ratios(self, market_id: Optional[Any] = None, *, prices: Optional[Any] = None) -> Array:
        """Compute unit diversion ratios. The diagonal is the fraction of lost units unrecaptured by other products."""
        return self._compute_quantity_statistic('diversion', prices, market_id)

    def _compute_bertrand(
        self, statistic: str, firm_ids: Optional[Any], ownership: Optional[Any], market_id: Optional[Any],
    ) -> Array:
        fit = self.choice_results
        markets = fit._select_market_ids(market_id)
        if self.problem.G:
            if statistic == 'passthrough':
                self.problem._require_no_pricing_groups('compute_passthrough')
            all_markets = self.problem.unique_market_ids
            return fit._combine_pricing_group_arrays(
                _group_quantity_costs, markets, (self.lambda_,),
                (self.budget, self.problem._coerce_optional_firm_ids(firm_ids, all_markets),
                 self.problem._coerce_optional_ownership(ownership, all_markets)),
            )
        firm_ids = self.problem._coerce_optional_firm_ids(firm_ids, markets)
        ownership = self.problem._coerce_optional_ownership(ownership, markets)
        return fit._combine_arrays(
            _market_bertrand, markets, (self.lambda_, statistic), (self._budget_for(market_id), firm_ids, ownership),
        )

    def compute_costs(
        self, firm_ids: Optional[Any] = None, ownership: Optional[Any] = None, market_id: Optional[Any] = None,
    ) -> Array:
        """Recover marginal costs from Bertrand first-order conditions at observed prices."""
        return self._compute_bertrand('costs', firm_ids, ownership, market_id)

    def compute_markups(
        self, prices: Optional[Any] = None, costs: Optional[Any] = None, market_id: Optional[Any] = None,
    ) -> Array:
        """Compute price-cost margins as a fraction of price."""
        fit = self.choice_results
        markets = fit._select_market_ids(market_id)
        prices = fit._coerce_optional_prices(prices, markets)
        costs = fit._coerce_optional_costs(costs, markets)
        if prices is None:
            prices = self.problem.products.prices
            if market_id is not None:
                prices = prices[self.problem._product_market_indices[market_id]]
        if costs is None:
            costs = self.compute_costs(market_id=market_id)
        return (prices - costs) / prices

    def compute_passthrough(
        self, firm_ids: Optional[Any] = None, ownership: Optional[Any] = None, market_id: Optional[Any] = None,
    ) -> Array:
        """Compute the Bertrand cost pass-through matrix at observed prices."""
        return self._compute_bertrand('passthrough', firm_ids, ownership, market_id)

    def compute_prices(
        self, firm_ids: Optional[Any] = None, ownership: Optional[Any] = None, costs: Optional[Any] = None,
        prices: Optional[Any] = None, market_id: Optional[Any] = None,
    ) -> Array:
        """Solve Bertrand first-order conditions at fixed costs and optional counterfactual ownership."""
        fit = self.choice_results
        markets = fit._select_market_ids(market_id)
        if self.problem.G:
            all_markets = self.problem.unique_market_ids
            return fit._combine_pricing_group_arrays(
                _group_quantity_prices, markets, (self.lambda_,),
                (self.budget, self.problem._coerce_optional_firm_ids(firm_ids, all_markets),
                 self.problem._coerce_optional_ownership(ownership, all_markets),
                 fit._coerce_optional_costs(costs, all_markets), fit._coerce_optional_prices(prices, all_markets)),
            )
        firm_ids = self.problem._coerce_optional_firm_ids(firm_ids, markets)
        ownership = self.problem._coerce_optional_ownership(ownership, markets)
        costs = fit._coerce_optional_costs(costs, markets)
        prices = fit._coerce_optional_prices(prices, markets)
        return fit._combine_arrays(
            _market_equilibrium_prices, markets, (self.lambda_,),
            (self._budget_for(market_id), firm_ids, ownership, costs, prices),
        )
