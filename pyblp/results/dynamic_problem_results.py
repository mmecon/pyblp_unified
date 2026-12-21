"""Economy-level structuring of dynamic BLP problem results."""

import time
from typing import Any, Dict, Hashable, List, Optional, Tuple

import numpy as np

from .problem_results import ProblemResults
from .. import exceptions, options
from ..utilities.basics import Array, Error, format_seconds, output


class DynamicProblemResults(ProblemResults):
    r"""Results of a solved dynamic BLP problem, :class:`DynamicProblem`.

    Methods that compute post-estimation outputs of the static model are not supported, except for those below, which
    are computed with the dynamic model: :meth:`compute_demand_jacobians`, :meth:`compute_elasticities`,
    :meth:`compute_diversion_ratios`, :meth:`compute_costs`, :meth:`compute_markups`, and :meth:`compute_profits`.

    Demand derivatives are those of the demand of one period with respect to prices in the same period, as in firms'
    first-order conditions (see :class:`DynamicProblem`): the holdings (or, with one-time purchases, potential buyers)
    with which consumers enter the period, value functions, and the parameters of beliefs are fixed, and consumers'
    expectations of future inclusive values respond to prices through their beliefs. They do not account for how a
    price changes holdings, beliefs, and demand in other periods. The outside good is not buying a product in the
    period, which includes keeping the product held.

    With repeat purchases, all terms of :math:`X_1` and :math:`X_2` with prices must be purchase characteristics.

    If derivatives cannot be computed in a panel (for example, because its estimated mean utilities do not solve the
    share equations), the rows of its markets (and for costs and what depends on them, of its pricing groups) are NaN,
    and a warning is output.

    """

    def _warn_errors(self, errors: List[Error]) -> None:
        """Output a warning about any errors."""
        if errors:
            output("")
            output(exceptions.MultipleErrors(errors))
            output("")

    def _finish(self, start_time: float) -> None:
        """Output how long it took to compute arrays."""
        output(f"Finished after {format_seconds(time.time() - start_time)}.")
        output("")

    def _compute_jacobians(self, market_ids: Array) -> Tuple[Dict[Hashable, Array], List[Error]]:
        """Compute derivatives of demand with respect to prices in each market, in which the rows are products whose
        demand responds and columns are products whose prices change.
        """
        factors, errors = self._economy._compute_dynamic_price_derivatives(
            self._sigma, self._pi, self._beta, self._delta, market_ids
        )
        jacobians: Dict[Hashable, Array] = {}
        for t, (d, L, R) in factors.items():
            jacobians[t] = np.diag(d) + L @ R.T
        return jacobians, errors

    def _validate_price_name(self, name: Optional[str]) -> None:
        """Validate that a variable is prices."""
        self._economy._validate_name(name)
        if name != 'prices':
            raise NotImplementedError(
                f"Derivatives of the dynamic model's demand are only supported with respect to prices, not "
                f"{name or 'the mean utility'}."
            )

    def _combine_market_matrices(self, market_ids: Array, matrices: Dict[Hashable, Array]) -> Array:
        """Stack J_t x J_t matrices of each market in the order of products, with NaN in extra columns and in markets
        without a matrix.
        """
        economy = self._economy
        if market_ids.size == 1:
            t = market_ids[0]
            J_t = economy._product_market_indices[t].size
            return matrices.get(t, np.full((J_t, J_t), np.nan, options.dtype))
        J = max(economy._product_market_indices[t].size for t in market_ids)
        combined = np.full((economy.N, J), np.nan, options.dtype)
        for t in market_ids:
            if t in matrices:
                indices = economy._product_market_indices[t]
                combined[indices, :indices.size] = matrices[t]
        return combined

    def _select_rows(self, market_ids: Array) -> Array:
        """Get the rows of products in the markets, in the order of products or of a single market."""
        if market_ids.size == 1:
            return self._economy._product_market_indices[market_ids[0]]
        return np.arange(self._economy.N)

    def compute_demand_jacobians(self, name: str = 'prices', market_id: Optional[Any] = None) -> Array:
        r"""Estimate matrices of derivatives of demand with respect to prices in the same period (see
        :class:`DynamicProblemResults`).

        In market :math:`t`, the value in row :math:`j` and column :math:`k` is

        .. math:: \frac{\partial s_{jt}}{\partial p_{kt}}.

        Parameters
        ----------
        name : `str, optional`
            Only ``'prices'`` is supported.
        market_id : `object, optional`
            ID of the market in which to compute Jacobians. By default, Jacobians are computed in all markets and
            stacked.

        Returns
        -------
        `ndarray`
            Estimated :math:`J_t \times J_t` matrices of derivatives of demand. If ``market_id`` was not specified,
            matrices are estimated in each market :math:`t` and stacked. Columns for a market are in the same order as
            products for the market. If a market has fewer products than others, extra columns will contain
            ``numpy.nan``.

        """
        output("Computing derivatives of the dynamic model's demand with respect to prices ...")
        self._validate_price_name(name)
        start_time = time.time()
        market_ids = self._select_market_ids(market_id)
        jacobians, errors = self._compute_jacobians(market_ids)
        self._warn_errors(errors)
        self._finish(start_time)
        return self._combine_market_matrices(market_ids, jacobians)

    def compute_elasticities(self, name: Optional[str] = 'prices', market_id: Optional[Any] = None) -> Array:
        r"""Estimate matrices of elasticities of demand with respect to prices in the same period (see
        :class:`DynamicProblemResults`).

        In market :math:`t`, the value in row :math:`j` and column :math:`k` is

        .. math:: \varepsilon_{jk} = \frac{p_{kt}}{s_{jt}}\frac{\partial s_{jt}}{\partial p_{kt}}.

        Parameters
        ----------
        name : `str, optional`
            Only ``'prices'`` is supported.
        market_id : `object, optional`
            ID of the market in which to compute elasticities. By default, elasticities are computed in all markets and
            stacked.

        Returns
        -------
        `ndarray`
            Estimated :math:`J_t \times J_t` matrices of elasticities of demand. If ``market_id`` was not specified,
            matrices are estimated in each market :math:`t` and stacked. Columns for a market are in the same order as
            products for the market. If a market has fewer products than others, extra columns will contain
            ``numpy.nan``.

        """
        output("Computing elasticities of the dynamic model's demand with respect to prices ...")
        self._validate_price_name(name)
        start_time = time.time()
        market_ids = self._select_market_ids(market_id)
        jacobians, errors = self._compute_jacobians(market_ids)
        economy = self._economy
        matrices = {}
        for t, jacobian in jacobians.items():
            indices = economy._product_market_indices[t]
            with np.errstate(all='ignore'):
                matrices[t] = jacobian * economy.products.prices[indices].T / economy.products.shares[indices]
        self._warn_errors(errors)
        self._finish(start_time)
        return self._combine_market_matrices(market_ids, matrices)

    def compute_diversion_ratios(self, name: Optional[str] = 'prices', market_id: Optional[Any] = None) -> Array:
        r"""Estimate matrices of diversion ratios with respect to prices in the same period (see
        :class:`DynamicProblemResults`).

        In market :math:`t`, the value in row :math:`j` and column :math:`k \neq j` is

        .. math::

           \mathscr{D}_{jk} =
           -\frac{\partial s_{kt}}{\partial p_{jt}} \Big/ \frac{\partial s_{jt}}{\partial p_{jt}}.

        Diversion ratios for the outside good, not buying a product in the period, are reported on diagonals:

        .. math::

           \mathscr{D}_{jj} =
           -\frac{\partial s_{0t}}{\partial p_{jt}} \Big/ \frac{\partial s_{jt}}{\partial p_{jt}}
           = 1 + \frac{\sum_{k \neq j} \partial s_{kt} / \partial p_{jt}}{\partial s_{jt} / \partial p_{jt}}.

        Parameters
        ----------
        name : `str, optional`
            Only ``'prices'`` is supported.
        market_id : `object, optional`
            ID of the market in which to compute diversion ratios. By default, diversion ratios are computed in all
            markets and stacked.

        Returns
        -------
        `ndarray`
            Estimated :math:`J_t \times J_t` matrices of diversion ratios. If ``market_id`` was not specified, matrices
            are estimated in each market :math:`t` and stacked. Columns for a market are in the same order as products
            for the market. If a market has fewer products than others, extra columns will contain ``numpy.nan``.

        """
        output("Computing diversion ratios of the dynamic model's demand with respect to prices ...")
        self._validate_price_name(name)
        start_time = time.time()
        market_ids = self._select_market_ids(market_id)
        jacobians, errors = self._compute_jacobians(market_ids)
        matrices = {}
        for t, jacobian in jacobians.items():
            with np.errstate(all='ignore'):
                own = np.diag(jacobian)[:, None]
                ratios = -jacobian.T / own
                np.fill_diagonal(ratios, jacobian.sum(axis=0) / own.flatten())
            matrices[t] = ratios
        self._warn_errors(errors)
        self._finish(start_time)
        return self._combine_market_matrices(market_ids, matrices)

    def compute_costs(
        self,
        firm_ids: Optional[Any] = None,
        ownership: Optional[Any] = None,
        market_id: Optional[Any] = None,
    ) -> Array:
        r"""Estimate marginal costs, :math:`c`, at observed prices and shares, from the period-by-period Bertrand-Nash
        first-order conditions of :class:`DynamicProblem`, with derivatives of the dynamic model's demand.

        With the estimation sample's own ownership, these are :attr:`ProblemResults.tilde_costs` (up to the
        ``costs_bounds`` with which :meth:`DynamicProblem.solve` clips these), and they can also be computed after
        estimating without a supply side. With ``pricing_ids``, first-order conditions are aggregated across the markets
        of each pricing group.

        Parameters
        ----------
        firm_ids : `array-like, optional`
            Firm IDs. By default, the ``firm_ids`` field of ``product_data`` in :class:`DynamicProblem` will be used.
        ownership : `array-like, optional`
            Ownership matrices. By default, standard ownership matrices based on ``firm_ids`` will be used unless the
            ``ownership`` field of ``product_data`` in :class:`DynamicProblem` was specified.
        market_id : `object, optional`
            ID of the market in which to compute marginal costs. By default, marginal costs are computed in all markets
            and stacked. With ``pricing_ids``, ``firm_ids`` and ``ownership`` must have a row for each product of all
            markets.

        Returns
        -------
        `ndarray`
            Marginal costs, :math:`c`.

        """
        output("Computing marginal costs of the dynamic model ...")
        start_time = time.time()
        market_ids = self._select_market_ids(market_id)
        economy = self._economy
        argument_ids = economy.unique_market_ids if economy.G > 0 else market_ids
        rows = self._select_rows(market_ids)
        arguments = []
        for array in [
                economy._coerce_optional_firm_ids(firm_ids, argument_ids),
                economy._coerce_optional_ownership(ownership, argument_ids)]:
            if array is not None and array.shape[0] != economy.N:
                expanded = np.full((economy.N, array.shape[1]), np.nan, array.dtype)
                expanded[rows] = array
                array = expanded
            arguments.append(array)
        costs, errors = economy._compute_dynamic_costs(
            self._sigma, self._pi, self._beta, self._delta, market_ids, *arguments
        )
        self._warn_errors(errors)
        self._finish(start_time)
        return costs if market_ids.size > 1 else costs[rows]

    def compute_markups(
        self,
        prices: Optional[Any] = None,
        costs: Optional[Any] = None,
        market_id: Optional[Any] = None,
    ) -> Array:
        r"""Estimate markups, :math:`\mathscr{M}_{jt} = (p_{jt} - c_{jt}) / p_{jt}`.

        Parameters
        ----------
        prices : `array-like, optional`
            Prices, :math:`p`. By default, unchanged prices are used.
        costs : `array-like`
            Marginal costs, :math:`c`. By default, marginal costs are computed with :meth:`compute_costs`. Costs under a
            changed ownership structure can be computed by specifying the ``firm_ids`` or ``ownership`` arguments of
            :meth:`compute_costs`.
        market_id : `object, optional`
            ID of the market in which to compute markups. By default, markups are computed in all markets and stacked.

        Returns
        -------
        `ndarray`
            Estimated markups, :math:`\mathscr{M}`.

        """
        output("Computing markups of the dynamic model ...")
        market_ids = self._select_market_ids(market_id)
        prices = self._coerce_optional_prices(prices, market_ids)
        costs = self._coerce_optional_costs(costs, market_ids)
        if costs is None:
            costs = self.compute_costs(market_id=market_id)
        if prices is None:
            prices = self._economy.products.prices[self._select_rows(market_ids)]
        with np.errstate(all='ignore'):
            return (prices - costs) / prices

    def compute_profits(
        self,
        prices: Optional[Any] = None,
        shares: Optional[Any] = None,
        costs: Optional[Any] = None,
        market_id: Optional[Any] = None,
    ) -> Array:
        r"""Estimate population-normalized gross expected profits, :math:`\pi_{jt} = (p_{jt} - c_{jt})s_{jt}`. Multiply
        by market sizes for profits in units of currency.

        Parameters
        ----------
        prices : `array-like, optional`
            Prices, :math:`p`. By default, unchanged prices are used.
        shares : `array-like, optional`
            Shares, :math:`s`, such as those computed by :meth:`DynamicProblem.compute_shares`. By default, unchanged
            shares are used.
        costs : `array-like`
            Marginal costs, :math:`c`. By default, marginal costs are computed with :meth:`compute_costs`.
        market_id : `object, optional`
            ID of the market in which to compute profits. By default, profits are computed in all markets and stacked.

        Returns
        -------
        `ndarray`
            Estimated population-normalized gross expected profits, :math:`\pi`.

        """
        output("Computing profits of the dynamic model ...")
        market_ids = self._select_market_ids(market_id)
        prices = self._coerce_optional_prices(prices, market_ids)
        shares = self._coerce_optional_shares(shares, market_ids)
        costs = self._coerce_optional_costs(costs, market_ids)
        if costs is None:
            costs = self.compute_costs(market_id=market_id)
        rows = self._select_rows(market_ids)
        if prices is None:
            prices = self._economy.products.prices[rows]
        if shares is None:
            shares = self._economy.products.shares[rows]
        return (prices - costs) * shares
