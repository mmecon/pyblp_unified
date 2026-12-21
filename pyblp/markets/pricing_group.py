"""Supply side computed at the level of pricing groups instead of markets.

A pricing group is a set of demand markets within which each firm sets a single price for each product. The canonical
example is demand estimated at the municipality-year level when firms set national prices: markets are
municipality-years and pricing groups are years (or country-years).

Let markets m = 1, ..., M belong to pricing group g, let w_m be the market's share of total market size in the group, and
let P_m be the selection matrix that maps the group's J_g products into the J_m products available in market m (products
are matched across markets with the first column of product_ids). Firm f chooses one price for each of its products to
maximize total profits in the group, sum_m M_m sum_{k in J_f} (p_k - c_k) s_km(p). The first-order conditions are

    sum_m w_m P_m' [s_m + (O_m * ds_m/dp_m') (p_m - c_m)] = 0,

so with costs that are common across markets, the BLP-markup equation becomes

    eta_g = p_g - c_g = Delta_g^{-1} Q_g,    Delta_g = sum_m w_m P_m' Delta_m P_m,    Q_g = sum_m w_m P_m' s_m,

in which Delta_m = -O_m * (ds_m/dp_m)' is the usual market-level matrix that pyBLP inverts. With one market per group
this is exactly standard pyBLP. Equilibrium prices are computed with a group-level version of the zeta-markup
contraction of Morrow and Skerlos (2011), which also allows costs to vary across markets within a group:

    p_g <- Lambda_g^{-1} sum_m w_m P_m' [Lambda_m c_m + (O_m * Gamma_m') (p_m - c_m) - s_m].
"""

from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from .market import Market
from .. import exceptions, options
from ..configurations.iteration import ContractionResults, Iteration
from ..utilities.algebra import approximately_invert, approximately_solve
from ..utilities.basics import Array, Bounds, Error, SolverStats, NumericalErrorHandler


class PricingGroup(object):
    """A set of markets within which each firm sets one price per product."""

    g: Hashable
    markets: List[Market]
    J: int
    indices: List[Array]
    weights: List[float]
    firm_ids: Array
    costs_type: str

    def __init__(self, economy: Any, g: Hashable, markets: Sequence[Market]) -> None:
        """Store the markets in the group along with their group-level product indices and weights."""
        self.g = g
        self.markets = list(markets)
        self.J = economy._pricing_J[g]
        self.indices = [economy._pricing_product_indices[economy._product_market_indices[m.t]] for m in self.markets]
        self.weights = [economy._market_weights[m.t] for m in self.markets]
        self.costs_type = economy.costs_type

        # firm IDs at the group level (from the first market in which each product appears)
        self.firm_ids = np.full((self.J, 1), None, np.object_)
        for market, indices in zip(reversed(self.markets), reversed(self.indices)):
            if market.products.firm_ids.shape[1] > 0:
                self.firm_ids[indices] = market.products.firm_ids

    def aggregate_vectors(self, vectors: Sequence[Array]) -> Array:
        """Compute the weighted sum of market-level column vectors at the group level."""
        aggregated = np.zeros((self.J, 1), options.dtype)
        for indices, weight, vector in zip(self.indices, self.weights, vectors):
            aggregated[indices] += weight * vector
        return aggregated

    def aggregate_matrices(self, matrices: Sequence[Array]) -> Array:
        """Compute the weighted sum of market-level J_m x J_m (x ...) arrays at the group level."""
        aggregated = np.zeros((self.J, self.J, *matrices[0].shape[2:]), options.dtype)
        for indices, weight, matrix in zip(self.indices, self.weights, matrices):
            aggregated[np.ix_(indices, indices)] += weight * matrix
        return aggregated

    def average_vectors(self, vectors: Sequence[Array]) -> Array:
        """Compute the weighted average of market-level column vectors (e.g., prices) at the group level."""
        totals = np.zeros((self.J, 1), options.dtype)
        for indices, weight in zip(self.indices, self.weights):
            totals[indices] += weight
        return self.aggregate_vectors(vectors) / totals

    def disaggregate(self, vector: Array) -> List[Array]:
        """Map a group-level vector into each market's products."""
        return [vector[indices] for indices in self.indices]

    def get_ownership_matrices(
        self,
        firm_ids_list: Optional[Sequence[Optional[Array]]] = None,
        ownership_list: Optional[Sequence[Optional[Array]]] = None,
    ) -> List[Array]:
        """Get each market's ownership matrix. By default, use unchanged firm IDs."""
        matrices = []
        for m, market in enumerate(self.markets):
            firm_ids = None if firm_ids_list is None else firm_ids_list[m]
            ownership = None if ownership_list is None else ownership_list[m]
            matrices.append(market.get_ownership_matrix(firm_ids, ownership))
        return matrices

    def compute_eta(
        self,
        ownership_matrices: Optional[Sequence[Array]] = None,
        probabilities_list: Optional[Sequence[Array]] = None,
        conditionals_list: Optional[Sequence[Optional[Array]]] = None,
        keep_capital_delta_inverse: bool = False,
    ) -> Tuple[Array, Optional[Array], List[Error]]:
        """Compute the group-level markup term in the BLP-markup equation. By default, use unchanged ownership matrices,
        probabilities, and shares.
        """
        errors: List[Error] = []
        if ownership_matrices is None:
            ownership_matrices = self.get_ownership_matrices()

        capital_deltas = []
        for m, market in enumerate(self.markets):
            probabilities = conditionals = None
            if probabilities_list is not None:
                probabilities = probabilities_list[m]
                conditionals = None if conditionals_list is None else conditionals_list[m]
            capital_deltas.append(market.compute_capital_delta(ownership_matrices[m], probabilities, conditionals))

        capital_delta = self.aggregate_matrices(capital_deltas)
        shares = self.aggregate_vectors([m.products.shares for m in self.markets])
        eta, capital_delta_inverse, eta_errors = solve_eta(capital_delta, shares, keep_capital_delta_inverse)
        errors.extend(eta_errors)
        return eta, capital_delta_inverse, errors

    def compute_equilibrium_prices(
        self,
        costs_list: Sequence[Array],
        iteration: Iteration,
        constant_costs: bool,
        prices_list: Optional[Sequence[Array]] = None,
        ownership_matrices: Optional[Sequence[Array]] = None,
    ) -> Tuple[List[Array], SolverStats]:
        """Compute equilibrium prices, which are common across markets within the group, by iterating over the
        group-level zeta-markup equation. By default, use unchanged firm IDs and use unchanged prices as initial values.
        """
        if iteration._compute_jacobian:
            raise ValueError(
                "With pricing_ids, equilibrium prices must be computed with an iteration routine that does not use "
                "analytic Jacobians, such as Iteration('simple') or Iteration('squarem')."
            )
        if ownership_matrices is None:
            ownership_matrices = self.get_ownership_matrices()
        if prices_list is None:
            prices_list = [m.products.prices for m in self.markets]

        # costs are always constant if they do not depend on shares
        constant_costs = constant_costs or not any('shares' in f.names for f in self.markets[0]._X3_formulations)

        # derivatives of utilities with respect to prices change during iteration only if they depend on prices
        formulations = self.markets[0]._X1_formulations + self.markets[0]._X2_formulations
        prices_dependent = any(s.name == 'prices' for f in formulations for s in f.differentiate('prices').free_symbols)
        fixed_derivatives = None
        if not prices_dependent:
            fixed_derivatives = [m.compute_utility_derivatives('prices') for m in self.markets]

        def contraction(x: Array, iterations: int, evaluations: int) -> ContractionResults:
            """Compute the next equilibrium prices."""
            numerator = np.zeros((self.J, 1), options.dtype)
            capital_lamda_diagonal = np.zeros((self.J, 1), options.dtype)
            for m, (market, indices, weight) in enumerate(zip(self.markets, self.indices, self.weights)):
                prices_m = x[indices]

                # update probabilities and shares
                delta = market.update_delta_with_variable('prices', prices_m)
                mu = market.update_mu_with_variable('prices', prices_m)
                probabilities, conditionals = market.compute_probabilities(delta, mu)
                shares = probabilities @ market.agent_weights

                # optionally update costs
                costs_m = costs_list[m]
                if not constant_costs:
                    costs_m = market.update_costs_with_variable(costs_m, 'shares', shares)

                # compute this market's contribution to the aggregated first-order conditions
                if fixed_derivatives is None:
                    utility_derivatives = market.compute_utility_derivatives('prices', prices_m)
                else:
                    utility_derivatives = fixed_derivatives[m]
                probability_utility_derivatives = probabilities * utility_derivatives
                capital_lamda_diagonal_m, capital_gamma_m = market.compute_capital_lamda_gamma(
                    probability_utility_derivatives, probabilities, conditionals
                )
                capital_lamda_diagonal_m = capital_lamda_diagonal_m[:, None]
                capital_gamma_tilde_m = ownership_matrices[m] * capital_gamma_m.T
                numerator[indices] += weight * (
                    capital_lamda_diagonal_m * costs_m + capital_gamma_tilde_m @ (prices_m - costs_m) - shares
                )
                capital_lamda_diagonal[indices] += weight * capital_lamda_diagonal_m

            # bound the diagonal of capital lambda from below to help deal with underflow
            capital_lamda_inv_diagonal = 1 / capital_lamda_diagonal
            capital_lamda_inv_diagonal[~np.isfinite(capital_lamda_inv_diagonal)] = 1 / 1e-300
            updated_x = capital_lamda_inv_diagonal * numerator

            # weight by the diagonal of capital lambda so that termination is based on profit gradients
            weights = np.abs(capital_lamda_diagonal)
            return updated_x, weights, None

        # solve the fixed point problem at the group level
        initial_prices = self.average_vectors(prices_list)
        prices, stats = iteration._iterate(initial_prices, contraction)
        return self.disaggregate(prices), stats

    def compute_profit_gradients_and_hessians(
        self,
        costs_list: Sequence[Array],
        prices_list: Sequence[Array],
        compute_gradients: bool,
        compute_hessians: bool,
    ) -> Tuple[Optional[Dict[Hashable, Array]], Optional[Dict[Hashable, Array]]]:
        """Compute each firm's gradient and Hessian of size-weighted profits summed across the group's markets with
        respect to its group-level prices.
        """
        gradient_contributions = []
        hessian_contributions = []
        for market, costs, prices in zip(self.markets, costs_list, prices_list):
            ownership = market.get_ownership_matrix()
            if compute_gradients:
                jacobian = market.compute_profit_jacobian(costs, prices)
                gradient_contributions.append((ownership * jacobian).sum(axis=0)[:, None])
            if compute_hessians:
                hessian = market.compute_profit_hessian(costs, prices)
                hessian_contributions.append((ownership[..., None] * hessian).sum(axis=0))

        profit_gradients = profit_hessians = None
        unique_firm_ids = [f for f in np.unique(self.firm_ids[self.firm_ids != None])]  # noqa: E711
        if compute_gradients:
            gradient = self.aggregate_vectors(gradient_contributions).flatten()
            profit_gradients = {f: gradient[self.firm_ids.flat == f] for f in unique_firm_ids}
        if compute_hessians:
            hessian = self.aggregate_matrices(hessian_contributions)
            profit_hessians = {}
            for f in unique_firm_ids:
                firm_index = self.firm_ids.flat == f
                profit_hessians[f] = hessian[firm_index][:, firm_index]

        return profit_gradients, profit_hessians

    def compute_endogenous(
        self,
        costs_list: Sequence[Array],
        prices_list: Sequence[Array],
        iteration: Iteration,
        constant_costs: bool,
        compute_gradients: bool,
        compute_hessians: bool,
    ) -> Tuple[
        List[Array],
        List[Array],
        List[Array],
        List[Array],
        SolverStats,
        Optional[Dict[Hashable, Array]],
        Optional[Dict[Hashable, Array]],
        List[Error],
    ]:
        """Compute endogenous prices (common within the group) and shares, along with the associated delta and costs.
        Optionally compute firms' group-level profit gradients and Hessians.
        """
        errors: List[Error] = []
        prices_list, stats, price_errors = self.safely_compute_equilibrium_prices(
            costs_list, iteration, constant_costs, prices_list
        )
        errors.extend(price_errors)

        shares_list = []
        delta_list = []
        updated_costs_list = []
        with np.errstate(all='ignore'):
            for market, costs, prices in zip(self.markets, costs_list, prices_list):
                shares = market.compute_shares(prices)
                shares_list.append(shares)
                delta_list.append(market.update_delta_with_variable('prices', prices))
                if not constant_costs:
                    costs = market.update_costs_with_variable(costs, 'shares', shares)
                updated_costs_list.append(costs)

            profit_gradients, profit_hessians = self.compute_profit_gradients_and_hessians(
                updated_costs_list, prices_list, compute_gradients, compute_hessians
            )

        return (
            prices_list, shares_list, delta_list, updated_costs_list, stats, profit_gradients, profit_hessians, errors
        )

    @NumericalErrorHandler(exceptions.SyntheticPricesNumericalError)
    def safely_compute_equilibrium_prices(
        self,
        costs_list: Sequence[Array],
        iteration: Iteration,
        constant_costs: bool,
        prices_list: Sequence[Array],
    ) -> Tuple[List[Array], SolverStats, List[Error]]:
        """Compute synthetic equilibrium prices, handling any numerical errors."""
        errors: List[Error] = []
        prices_list, stats = self.compute_equilibrium_prices(costs_list, iteration, constant_costs, prices_list)
        if not stats.converged:
            errors.append(exceptions.SyntheticPricesConvergenceError())
        return prices_list, stats, errors

    @NumericalErrorHandler(exceptions.SyntheticCostsNumericalError)
    def safely_compute_synthetic_tilde_costs(self, delta_list: Sequence[Array]) -> Tuple[List[Array], List[Error]]:
        """Compute synthetic transformed marginal costs at specified mean utilities, handling any numerical errors."""
        errors: List[Error] = []
        probabilities_list = []
        conditionals_list = []
        for market, delta in zip(self.markets, delta_list):
            probabilities, conditionals = market.compute_probabilities(delta)
            probabilities_list.append(probabilities)
            conditionals_list.append(conditionals)
        eta, _, eta_errors = self.compute_eta(
            probabilities_list=probabilities_list, conditionals_list=conditionals_list
        )
        errors.extend(eta_errors)
        tilde_costs_list = []
        for market, eta_m in zip(self.markets, self.disaggregate(eta)):
            costs = market.products.prices - eta_m
            if self.costs_type == 'linear':
                tilde_costs_list.append(costs)
            else:
                assert self.costs_type == 'log'
                if np.any(costs <= 0):
                    errors.append(exceptions.NonpositiveSyntheticCostsError())
                with np.errstate(all='ignore'):
                    tilde_costs_list.append(np.log(costs))
        return tilde_costs_list, errors

    @NumericalErrorHandler(exceptions.PostEstimationNumericalError)
    def safely_compute_costs(
        self,
        firm_ids_list: Optional[Sequence[Optional[Array]]] = None,
        ownership_list: Optional[Sequence[Optional[Array]]] = None,
    ) -> Tuple[List[Array], List[Error]]:
        """Estimate marginal costs with the group-level BLP-markup equation, handling any numerical errors."""
        errors: List[Error] = []
        ownership_matrices = self.get_ownership_matrices(firm_ids_list, ownership_list)
        eta, _, eta_errors = self.compute_eta(ownership_matrices)
        errors.extend(eta_errors)
        costs_list = [m.products.prices - e for m, e in zip(self.markets, self.disaggregate(eta))]
        return costs_list, errors

    @NumericalErrorHandler(exceptions.PostEstimationNumericalError)
    def safely_compute_approximate_equilibrium_prices(
        self,
        firm_ids_list: Optional[Sequence[Optional[Array]]],
        ownership_list: Optional[Sequence[Optional[Array]]],
        costs_list: Optional[Sequence[Array]],
    ) -> Tuple[List[Array], List[Error]]:
        """Estimate approximate equilibrium prices under the assumption that shares and their price derivatives are
        unaffected by firm ID changes, handling any numerical errors.
        """
        errors: List[Error] = []
        if costs_list is None:
            costs_list, costs_errors = self.safely_compute_costs()
            errors.extend(costs_errors)
        ownership_matrices = self.get_ownership_matrices(firm_ids_list, ownership_list)
        eta, _, eta_errors = self.compute_eta(ownership_matrices)
        errors.extend(eta_errors)
        prices_list = [c + e for c, e in zip(costs_list, self.disaggregate(eta))]
        return prices_list, errors

    @NumericalErrorHandler(exceptions.PostEstimationNumericalError)
    def safely_compute_prices(
        self,
        iteration: Iteration,
        constant_costs: bool,
        firm_ids_list: Optional[Sequence[Optional[Array]]],
        ownership_list: Optional[Sequence[Optional[Array]]],
        costs_list: Optional[Sequence[Array]],
        prices_list: Optional[Sequence[Array]],
    ) -> Tuple[List[Array], List[Error]]:
        """Estimate equilibrium prices that are common within the group, handling any numerical errors."""
        errors: List[Error] = []
        if costs_list is None:
            costs_list, costs_errors = self.safely_compute_costs()
            errors.extend(costs_errors)
        ownership_matrices = self.get_ownership_matrices(firm_ids_list, ownership_list)
        prices_list, stats = self.compute_equilibrium_prices(
            costs_list, iteration, constant_costs, prices_list, ownership_matrices
        )
        if not stats.converged:
            errors.append(exceptions.EquilibriumPricesConvergenceError())
        return prices_list, errors


def solve_eta(
    capital_delta: Array,
    shares: Array,
    keep_capital_delta_inverse: bool = False,
) -> Tuple[Array, Optional[Array], List[Error]]:
    """Solve the (group-level) BLP-markup equation, optionally keeping the inverse of capital delta."""
    errors: List[Error] = []
    if not keep_capital_delta_inverse:
        capital_delta_inverse = None
        eta, replacement = approximately_solve(capital_delta, shares)
    else:
        capital_delta_inverse, replacement = approximately_invert(capital_delta)
        eta = capital_delta_inverse @ shares
    if replacement:
        errors.append(exceptions.IntraFirmJacobianInversionError(capital_delta, replacement))
    return eta, capital_delta_inverse, errors


class PricingGroupAccumulator(object):
    """Accumulator of market-level supply-side contributions to a pricing group during estimation, when markets are
    solved one at a time (possibly in parallel and in any order).
    """

    g: Hashable
    J: int
    remaining: int
    capital_delta: Array
    shares: Array
    tangents: Optional[Array]

    def __init__(self, economy: Any, g: Hashable, P: int, compute_jacobians: bool) -> None:
        """Initialize empty aggregates."""
        self.g = g
        self.J = economy._pricing_J[g]
        self.remaining = economy._pricing_market_ids[g].size
        self.capital_delta = np.zeros((self.J, self.J), options.dtype)
        self.shares = np.zeros((self.J, 1), options.dtype)
        self.tangents = np.zeros((self.J, self.J, P), options.dtype) if compute_jacobians else None

    def add(
        self,
        indices: Array,
        weight: float,
        shares: Array,
        capital_delta: Array,
        tangents: Optional[Array],
    ) -> None:
        """Add a market's contributions."""
        self.capital_delta[np.ix_(indices, indices)] += weight * capital_delta
        self.shares[indices] += weight * shares
        if self.tangents is not None:
            assert tangents is not None
            self.tangents[np.ix_(indices, indices)] += weight * tangents
        self.remaining -= 1

    @NumericalErrorHandler(exceptions.CostsNumericalError)
    def safely_compute_tilde_costs(
        self,
        prices: Array,
        product_indices: Array,
        costs_type: str,
        costs_bounds: Bounds,
    ) -> Tuple[Array, Array, Array, Optional[Array], List[Error]]:
        """Compute transformed marginal costs for all of the group's rows (product-market observations), handling any
        numerical errors.
        """
        errors: List[Error] = []
        eta, capital_delta_inverse, eta_errors = solve_eta(
            self.capital_delta, self.shares, keep_capital_delta_inverse=self.tangents is not None
        )
        errors.extend(eta_errors)
        costs = prices - eta[product_indices]

        # clip marginal costs that are outside acceptable bounds
        clipped_costs = (costs < costs_bounds[0]) | (costs > costs_bounds[1])
        if clipped_costs.any():
            costs = np.clip(costs, *costs_bounds)

        # take the log of marginal costs under a log-linear specification
        if costs_type == 'linear':
            tilde_costs = costs
        else:
            assert costs_type == 'log'
            if np.any(costs <= 0):
                errors.append(exceptions.NonpositiveCostsError())
            with np.errstate(all='ignore'):
                tilde_costs = np.log(costs)

        return tilde_costs, clipped_costs, eta, capital_delta_inverse, errors

    @NumericalErrorHandler(exceptions.OmegaByThetaJacobianNumericalError)
    def safely_compute_omega_by_theta_jacobian(
        self,
        tilde_costs: Array,
        eta: Array,
        capital_delta_inverse: Array,
        product_indices: Array,
        costs_type: str,
    ) -> Tuple[Array, List[Error]]:
        """Compute the Jacobian (holding gamma fixed) of omega with respect to theta for all of the group's rows,
        handling any numerical errors. Columns for any unconcentrated parameters in gamma are filled in afterwards.
        """
        errors: List[Error] = []
        assert self.tangents is not None
        P = self.tangents.shape[2]
        eta_jacobian = np.zeros((self.J, P), options.dtype)
        for p in range(P):
            eta_jacobian[:, [p]] = -(capital_delta_inverse @ (self.tangents[..., p] @ eta))
        omega_jacobian = -eta_jacobian[product_indices]
        if costs_type == 'log':
            omega_jacobian /= np.exp(tilde_costs)
        return omega_jacobian, errors
