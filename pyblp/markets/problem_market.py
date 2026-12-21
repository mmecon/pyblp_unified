"""Market-level BLP problem functionality."""

from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from .market import Market
from .tangents import LogitProbabilityTangents
from .. import exceptions, options
from ..configurations.iteration import Iteration
from ..micro import MicroDataset, Moments
from ..parameters import BetaParameter, NonlinearCoefficient
from ..utilities.basics import Array, Bounds, Error, SolverStats, NumericalErrorHandler


# Solutions of the share contraction computed for all markets at once (pyblp.bayes_batched), keyed by market ID. The
#   Bayesian samplers set this around an objective evaluation so that pyBLP's market-by-market code uses them instead
#   of solving each market's contraction again. It is None otherwise.
precomputed_deltas: Optional[Dict] = None

# Markets built once, keyed by market ID, which pyBLP's objective re-parameterizes (Market.reparameterize) instead of
#   building each market again. The Bayesian samplers set this around an objective evaluation. It is None otherwise.
market_templates: Optional[Dict] = None


class ProblemMarket(Market):
    """A market underlying the BLP problem."""

    @NumericalErrorHandler(exceptions.GenericNumericalError)
    def solve(
        self,
        delta: Array,
        last_delta: Array,
        last_tilde_costs: Array,
        moments: Moments,
        iteration: Iteration,
        fp_type: str,
        shares_bounds: Bounds,
        costs_bounds: Bounds,
        compute_jacobians: bool,
        compute_micro_covariances: bool,
        keep_micro_mappings: bool,
        pricing_group_mode: bool = False,
        adjoint=None,
    ) -> Tuple[
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Dict[MicroDataset, Array],
        Dict[int, Array],
        Array,
        SolverStats,
        Array,
        Array,
        Array,
        Optional[Tuple[Array, Optional[Array]]],
        List[Error],
    ]:
        """Compute the mean utility for this market that equates market shares to observed values by solving a fixed
        point problem. Then, if compute_jacobians is True, compute the Jacobian (holding beta fixed) of xi
        (equivalently, of delta) with respect to theta. Compute any contributions to micro moment parts, their Jacobian
        with respect to theta (if compute_jacobians is True), and, if compute_micro_covariances is True, their
        covariance contributions. If there is a supply side, compute transformed marginal costs for this market. Then,
        if compute_jacobian is True, compute the Jacobian (holding gamma fixed) of omega (equivalently, of transformed
        marginal costs) with respect to theta.

        If pricing_group_mode is True, prices are set at the level of a pricing group that contains this market, so
        transformed marginal costs cannot be computed market-by-market. Instead, this market's contributions to the
        pricing group's aggregated first-order conditions are returned (its capital delta matrix and, if
        compute_jacobians is True, the tangents of this matrix with respect to theta), and transformed marginal costs
        and their Jacobian are computed at the group level once all of the group's markets have been solved.
        """
        errors: List[Error] = []
        pricing_contributions = None

        # solve the contraction
        delta, clipped_shares, stats, delta_errors = self.safely_compute_delta(delta, iteration, fp_type, shares_bounds)
        errors.extend(delta_errors)

        # replace invalid values in delta with their last computed values
        valid_delta = delta.copy()
        bad_delta_index = ~np.isfinite(delta)
        valid_delta[bad_delta_index] = last_delta[bad_delta_index]

        # if needed, pre-compute probabilities
        probabilities = conditionals = None
        if compute_jacobians or moments.PM > 0 or self.K3 > 0:
            probabilities, conditionals = self.compute_probabilities(valid_delta)

        # if needed, pre-compute derivatives of probabilities with respect to parameters (conditionals tangents are only
        #   needed for supply-side Jacobian computation)
        probabilities_tangent_mapping: Mapping[int, Array] = {}
        conditionals_tangent_mapping: Dict[int, Optional[Array]] = {}
        xi_jacobian = np.full((self.J, self.parameters.P), np.nan, options.dtype)
        need_tangents = moments.PM > 0 or self.K3 > 0
        separable = self.H == 0 and self.K2 > 0 and self.parameters.P > 0 and self.agents.demographics.ndim == 2
        if compute_jacobians and separable:
            assert probabilities is not None
            xi_jacobian, probabilities_tangent_mapping, xi_errors = self.safely_compute_logit_jacobians(
                probabilities, need_tangents
            )
            conditionals_tangent_mapping = dict.fromkeys(probabilities_tangent_mapping)
            errors.extend(xi_errors)
        elif compute_jacobians:
            assert probabilities is not None
            probabilities_tangent_mapping, conditionals_tangent_mapping = (
                self.compute_probabilities_by_parameter_tangent_mapping(
                    probabilities,
                    conditionals,
                    valid_delta,
                    keep_conditionals=self.K3 > 0,
                )
            )

            # Compute the Jacobian of xi (equivalently, of delta) with respect to theta.
            xi_jacobian, xi_jacobian_errors = self.safely_compute_xi_by_theta_jacobian(
                probabilities,
                conditionals,
                probabilities_tangent_mapping,
            )
            errors.extend(xi_jacobian_errors)

            if need_tangents:
                self.update_probabilities_by_parameter_tangent_mapping(
                    probabilities_tangent_mapping, conditionals_tangent_mapping, probabilities, conditionals,
                    xi_jacobian,
                )

        # compute contributions to micro moment parts, their Jacobian, and their covariances
        if moments.PM == 0 or adjoint is not None:
            parts_numerator = np.zeros((moments.PM, 0), options.dtype)
            parts_denominator = np.zeros((moments.PM, 0), options.dtype)
            parts_numerator_jacobian = np.full((moments.PM, self.parameters.P), np.nan, options.dtype)
            parts_denominator_jacobian = np.full((moments.PM, self.parameters.P), np.nan, options.dtype)
            parts_covariances_numerator = np.full((moments.PM, moments.PM), np.nan, options.dtype)
            weights_mapping = {}
            values_mapping = {}
            if adjoint is not None:
                parts_numerator, parts_denominator = adjoint.parts(self, probabilities, moments)
        else:
            assert probabilities is not None
            (
                parts_numerator,
                parts_denominator,
                parts_numerator_jacobian,
                parts_denominator_jacobian,
                parts_covariances_numerator,
                weights_mapping,
                values_mapping,
                micro_errors,
            ) = self.safely_compute_micro_contributions(
                moments,
                valid_delta,
                probabilities,
                probabilities_tangent_mapping,
                xi_jacobian,
                compute_jacobians,
                compute_micro_covariances,
                keep_micro_mappings,
            )
            errors.extend(micro_errors)

        # only compute supply side contributions if there is a supply side
        if self.K3 == 0:
            tilde_costs = np.full((self.J, 0), np.nan, options.dtype)
            omega_jacobian = np.full((self.J, self.parameters.P), np.nan, options.dtype)
            clipped_costs = np.zeros((self.J, 1), np.bool_)
        elif pricing_group_mode:
            assert probabilities is not None

            # compute contributions to the pricing group's first-order conditions (costs are computed at the group level)
            tilde_costs = np.full((self.J, 1), np.nan, options.dtype)
            omega_jacobian = np.full((self.J, self.parameters.P), np.nan, options.dtype)
            clipped_costs = np.zeros((self.J, 1), np.bool_)
            capital_delta, capital_delta_tangents, pricing_errors = self.safely_compute_pricing_contributions(
                probabilities,
                conditionals,
                probabilities_tangent_mapping,
                conditionals_tangent_mapping,
                compute_jacobians,
            )
            errors.extend(pricing_errors)
            pricing_contributions = (capital_delta, capital_delta_tangents)
        else:
            assert probabilities is not None

            # The markup and its derivative use the same price slopes at this trial.
            # Do not keep coefficient-dependent data on a reusable market template.
            self._share_price_terms = bool(
                adjoint is not None or
                (compute_jacobians and self.K2 and options.unified_fast_paths and options.static_solver_fast_paths)
            )
            self._price_terms = None

            # compute transformed marginal costs
            (
                tilde_costs,
                clipped_costs,
                eta,
                capital_delta_inverse,
                tilde_costs_errors,
            ) = self.safely_compute_tilde_costs(
                probabilities,
                conditionals,
                costs_bounds,
                keep_jacobian_contributions=compute_jacobians or adjoint is not None,
            )
            errors.extend(tilde_costs_errors)
            if adjoint is not None:
                adjoint.save(self, probabilities, eta, capital_delta_inverse, tilde_costs, self._price_terms, clipped_costs)

            # replace invalid transformed marginal costs with their last computed values
            valid_tilde_costs = tilde_costs.copy()
            bad_tilde_costs_index = ~np.isfinite(tilde_costs)
            valid_tilde_costs[bad_tilde_costs_index] = last_tilde_costs[bad_tilde_costs_index]

            # compute the Jacobian, which is zero for clipped marginal costs
            omega_jacobian = np.full((self.J, self.parameters.P), np.nan, options.dtype)
            if compute_jacobians:
                assert eta is not None and capital_delta_inverse is not None
                omega_jacobian, omega_jacobian_errors = self.safely_compute_omega_by_theta_jacobian(
                    valid_tilde_costs,
                    eta,
                    capital_delta_inverse,
                    probabilities,
                    conditionals,
                    probabilities_tangent_mapping,
                    conditionals_tangent_mapping,
                )
                errors.extend(omega_jacobian_errors)
                omega_jacobian[clipped_costs.flat] = 0
            self._price_terms = None
            self._share_price_terms = False

        return (
            delta,
            xi_jacobian,
            parts_numerator,
            parts_denominator,
            parts_numerator_jacobian,
            parts_denominator_jacobian,
            parts_covariances_numerator,
            weights_mapping,
            values_mapping,
            clipped_shares,
            stats,
            tilde_costs,
            omega_jacobian,
            clipped_costs,
            pricing_contributions,
            errors,
        )

    @NumericalErrorHandler(exceptions.DeltaNumericalError)
    def safely_compute_delta(
        self,
        initial_delta: Array,
        iteration: Iteration,
        fp_type: str,
        shares_bounds: Bounds,
    ) -> Tuple[Array, Array, SolverStats, List[Error]]:
        """Compute the mean utility for this market that equates market shares to observed values by solving a fixed
        point problem, handling any numerical errors.
        """
        if precomputed_deltas is not None and self.t in precomputed_deltas:
            delta, clipped_shares, stats = precomputed_deltas[self.t]
            errors: List[Error] = []
        else:
            delta, clipped_shares, stats, errors = self.compute_delta(initial_delta, iteration, fp_type, shares_bounds)
        if not stats.converged:
            errors.append(exceptions.DeltaConvergenceError())
        return delta, clipped_shares, stats, errors

    @NumericalErrorHandler(exceptions.XiByThetaJacobianNumericalError)
    def safely_compute_logit_jacobians(
        self, probabilities: Array, need_tangents: bool
    ) -> Tuple[Array, Mapping[int, Array], List[Error]]:
        """Differentiate shares and solve for xi before materializing any individual probability derivatives."""
        # With ordinary demographics each direct utility change is a product x[j,p] * v[i,p].
        x = np.zeros((self.J, self.parameters.P), options.dtype)
        v = np.zeros((self.I, self.parameters.P), options.dtype)
        for p, parameter in enumerate(self.parameters.unfixed):
            if isinstance(parameter, BetaParameter):
                x[:, [p]] = parameter.get_product_characteristic(self)
                v[:, p] = 1
            elif isinstance(parameter, NonlinearCoefficient):
                x[:, [p]] = parameter.get_product_characteristic(self)
                characteristic = parameter.get_agent_characteristic(self)
                rc_type = parameter.get_rc_type(self)
                if rc_type != 'linear':
                    rc = self.compute_single_random_coefficient(parameter.location[0]).T
                    characteristic = characteristic * (rc if rc_type == 'log' else rc * (1 - rc))
                v[:, [p]] = characteristic

        # Direct share derivatives integrate P[j,i] * v[i,p] * (x[j,p] - E_i[x_p]).
        means = (probabilities.T @ x) * v
        direct = x * (probabilities @ (self.agent_weights * v)) - probabilities @ (self.agent_weights * means)
        if self.epsilon_scale != 1:
            direct /= self.epsilon_scale
        xi_jacobian, errors = self.solve_xi_by_theta_jacobian(probabilities, None, direct)

        if not need_tangents:
            return xi_jacobian, {}, errors

        # Changes in beta are offset by xi. Supply and autocorrelation parameters do not affect choices.
        xi = xi_jacobian.copy()
        means += probabilities.T @ xi
        for p, parameter in enumerate(self.parameters.unfixed):
            if not isinstance(parameter, NonlinearCoefficient):
                xi[:, p] = x[:, p] = means[:, p] = 0
        if self.epsilon_scale != 1:
            xi /= self.epsilon_scale
            x /= self.epsilon_scale
            means /= self.epsilon_scale
        return xi_jacobian, LogitProbabilityTangents(probabilities, xi, x, v, means), errors

    @NumericalErrorHandler(exceptions.XiByThetaJacobianNumericalError)
    def safely_compute_xi_by_theta_jacobian(
        self,
        probabilities: Array,
        conditionals: Optional[Array],
        probabilities_tangent_mapping: Mapping[int, Array],
    ) -> Tuple[Array, List[Error]]:
        """Compute the Jacobian (holding beta fixed) of xi (equivalently, of delta) with respect to theta, handling any
        numerical errors.
        """
        return self.compute_xi_by_theta_jacobian(probabilities, conditionals, probabilities_tangent_mapping)

    @NumericalErrorHandler(exceptions.MicroMomentsNumericalError)
    def safely_compute_micro_contributions(
            self,
            moments: Moments,
            delta: Array,
            probabilities: Optional[Array],
            probabilities_tangent_mapping: Mapping[int, Array],
            xi_jacobian: Optional[Array],
            compute_jacobians: bool,
            compute_covariances: bool,
            keep_mappings: bool,
    ) -> Tuple[Array, Array, Array, Array, Array, Dict[MicroDataset, Array], Dict[int, Array], List[Error]]:
        """Compute micro moment part contributions, handling any numerical errors."""
        errors: List[Error] = []
        (
            parts_numerator,
            parts_denominator,
            parts_numerator_jacobian,
            parts_denominator_jacobian,
            parts_covariances_numerator,
            weights_mapping,
            values_mapping,
        ) = self.compute_micro_contributions(
            moments,
            delta,
            probabilities,
            probabilities_tangent_mapping,
            xi_jacobian,
            compute_jacobians,
            compute_covariances,
            keep_mappings,
        )
        return (
            parts_numerator,
            parts_denominator,
            parts_numerator_jacobian,
            parts_denominator_jacobian,
            parts_covariances_numerator,
            weights_mapping,
            values_mapping,
            errors,
        )

    @NumericalErrorHandler(exceptions.CostsNumericalError)
    def safely_compute_pricing_contributions(
        self,
        probabilities: Array,
        conditionals: Optional[Array],
        probabilities_tangent_mapping: Dict[int, Array],
        conditionals_tangent_mapping: Dict[int, Optional[Array]],
        compute_jacobians: bool,
    ) -> Tuple[Array, Optional[Array], List[Error]]:
        """Compute this market's contributions to its pricing group's first-order conditions, handling any numerical
        errors.
        """
        errors: List[Error] = []
        capital_delta = self.compute_capital_delta(probabilities=probabilities, conditionals=conditionals)
        capital_delta_tangents = None
        if compute_jacobians:
            capital_delta_tangents = self.compute_capital_delta_by_theta_tangents(
                probabilities, conditionals, probabilities_tangent_mapping, conditionals_tangent_mapping
            )
        return capital_delta, capital_delta_tangents, errors

    @NumericalErrorHandler(exceptions.CostsNumericalError)
    def safely_compute_tilde_costs(
        self,
        probabilities: Array,
        conditionals: Optional[Array],
        costs_bounds: Bounds,
        keep_jacobian_contributions: bool = False,
    ) -> Tuple[Array, Array, Array, Optional[Array], List[Error]]:
        """Compute transformed marginal costs, handling any numerical errors."""
        errors: List[Error] = []

        # compute marginal costs
        eta, capital_delta_inverse, eta_errors = self.compute_eta(
            probabilities=probabilities,
            conditionals=conditionals,
            keep_capital_delta_inverse=keep_jacobian_contributions,
        )
        errors.extend(eta_errors)
        costs = self.products.prices - eta

        # clip marginal costs that are outside acceptable bounds
        clipped_costs = (costs < costs_bounds[0]) | (costs > costs_bounds[1])
        if clipped_costs.any():
            costs = np.clip(costs, *costs_bounds)

        # take the log of marginal costs under a log-linear specification
        if self.costs_type == 'linear':
            tilde_costs = costs
        else:
            assert self.costs_type == 'log'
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
        probabilities: Array,
        conditionals: Optional[Array],
        probabilities_tangent_mapping: Mapping[int, Array],
        conditionals_tangent_mapping: Dict[int, Optional[Array]],
    ) -> Tuple[Array, List[Error]]:
        """Compute the Jacobian (holding gamma fixed) of omega (equivalently, of transformed marginal costs) with
        respect to theta, handling any numerical errors.
        """
        errors: List[Error] = []
        jacobian = self.compute_omega_by_theta_jacobian(
            tilde_costs,
            eta,
            capital_delta_inverse,
            probabilities,
            conditionals,
            probabilities_tangent_mapping,
            conditionals_tangent_mapping,
        )
        return jacobian, errors
