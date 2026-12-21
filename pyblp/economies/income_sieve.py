"""Semiparametric demand with monotone Bernstein and Chebyshev income sieves."""

from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import scipy.linalg
import sympy as sp

from .problem import ImportanceSamplingProblem, OptimalInstrumentProblem, Problem
from .. import options
from ..configurations.bernstein import BernsteinIncome, InverseBernsteinIncome
from ..configurations.chebyshev import ChebyshevIncome, chebyshev_slope_constraints, optimize_monotone_chebyshev
from ..configurations.formulation import ColumnFormulation, Formulation
from ..configurations.optimization import Optimization
from ..results.problem_results import ProblemResults
from ..utilities.basics import Array, RecArray, extract_matrix, get_indices


class _IncomeIntercept(ColumnFormulation):
    """The X2 intercept loads the income basis and can also carry a random coefficient."""

    def __init__(self, sieve: str = 'Bernstein') -> None:
        super().__init__('prices', sp.Symbol('prices'))
        self.sieve = sieve

    def __str__(self) -> str:
        return f"1 ({getattr(self, 'sieve', 'Bernstein')} income)"

    def evaluate(self, data, data_override=None) -> Array:
        return np.ones_like(data['prices'])

    def differentiate(self, name: str, order: int = 1):
        return sp.S.Zero


class _IncomeX2(Formulation):
    """Register prices as a utility variable while keeping the designed X2 intercept constant."""

    def __init__(self, original: Formulation, sieve: str = 'Bernstein') -> None:
        self.__dict__.update(original.__dict__)
        self.original = original
        self.sieve = sieve

    def __reduce__(self) -> tuple:
        return type(self), (self.original, getattr(self, 'sieve', 'Bernstein'))

    def _build_matrix(self, data, fallback_index=None, ignore_na=False) -> tuple:
        matrix, columns, underlying = super()._build_matrix(data, fallback_index, ignore_na)
        columns[0] = _IncomeIntercept(getattr(self, 'sieve', 'Bernstein'))
        underlying['prices'] = extract_matrix(data, 'prices').ravel()
        return matrix, columns, underlying


class IncomeSieveProblem(Problem):
    r"""Estimate a monotone sieve for f(income - price) - f(income) by BLP GMM.

    Use price-free X1 and optional price-free X2 and X3 formulations. X2 must have an intercept
    (the default is '1'). Non-price random coefficients, fixed effects, and joint log or linear
    cost estimation are available through the usual pyBLP options. Agent data must include
    `income` in the same units as `prices`, plus integration weights and nodes.

    Supply excluded price instruments in product_data's `demand_instruments` matrix or numbered
    fields. PyBLP appends exogenous X1 columns by default. The observed price enters inside utility
    at each candidate sieve, and the instruments enter the moments for the inverted demand shock.
    With `income_scale` specified, apply asinh(disposable income / income_scale) before normalizing.
    `basis='bernstein'` constrains the cumulative coefficient increments. `basis='chebyshev'` fits
    a cubic with a nonnegative derivative throughout the range. Set `affordability=True` to
    exclude goods with price > income whenever prices are evaluated. With this option, the
    ordinary sieves start at the smallest strictly positive observed income minus price
    within a market and extend through the maximum income to include the outside good.
    These sieves have a discontinuous choice probability at the budget cutoff. `basis='inverse_bernstein'` uses
    the negative reciprocal of a monotone Bernstein
    polynomial with zero constant Bernstein coefficient, and excludes goods with price >= income.
    This option defaults to degree four in normalized disposable income.
    """

    _raise_on_underidentification = True

    def __init__(
        self,
        product_formulations: Union[Formulation, Sequence[Optional[Formulation]]],
        product_data: Mapping,
        agent_data: Mapping,
        *,
        degree: Optional[int] = None,
        basis: str = 'bernstein',
        income_scale: Optional[float] = None,
        affordability: bool = False,
        costs_type: str = 'linear',
        add_exogenous: bool = True,
    ) -> None:
        if isinstance(product_formulations, Formulation):
            product_formulations = [product_formulations]
        if not isinstance(product_formulations, Sequence) or not 1 <= len(product_formulations) <= 3:
            raise TypeError("Specify X1 and optionally X2 and X3 formulations.")
        formulations = [*product_formulations, *([None] * (3 - len(product_formulations)))]
        formulations[1] = Formulation('1') if formulations[1] is None else formulations[1]
        for formulation in formulations:
            if formulation is None:
                continue
            if not isinstance(formulation, Formulation):
                raise TypeError("Each product formulation must be a Formulation instance or None.")
            if 'prices' in formulation._names | formulation._absorbed_names:
                raise ValueError("IncomeSieveProblem adds the price term. Omit prices from the product formulations.")
        if not any(not term.factors for term in formulations[1]._terms):
            raise ValueError("The X2 formulation must include an intercept.")
        if degree is None:
            degree = 4 if basis == 'inverse_bernstein' else 3
        if not isinstance(degree, (int, np.integer)) or isinstance(degree, bool) or degree < 1:
            raise ValueError("degree must be a positive integer.")
        sieves = {'bernstein': BernsteinIncome, 'chebyshev': ChebyshevIncome,
                  'inverse_bernstein': InverseBernsteinIncome}
        if basis not in sieves:
            raise ValueError("basis must be 'bernstein', 'chebyshev', or 'inverse_bernstein'.")
        if not isinstance(affordability, (bool, np.bool_)):
            raise TypeError("affordability must be a boolean.")
        if basis == 'chebyshev' and degree != 3:
            raise ValueError("The monotone Chebyshev sieve is cubic. Use degree=3.")
        if income_scale is not None:
            income_scale = float(income_scale)
            if not np.isfinite(income_scale) or income_scale <= 0:
                raise ValueError("income_scale must be finite and positive.")

        prices = extract_matrix(product_data, 'prices')
        income = extract_matrix(agent_data, 'income')
        product_markets = extract_matrix(product_data, 'market_ids')
        agent_markets = extract_matrix(agent_data, 'market_ids')
        if prices is None or product_markets is None or prices.shape != product_markets.shape or prices.shape[1] != 1:
            raise ValueError("product_data must have one price and one market ID per row.")
        if income is None or agent_markets is None or income.shape != agent_markets.shape or income.shape[1] != 1:
            raise ValueError("agent_data must have one income and one market ID per row.")
        prices, income = prices.astype(options.dtype), income.astype(options.dtype)
        if not np.isfinite(prices).all() or (prices < 0).any() or not (prices > 0).any():
            raise ValueError("Prices must be finite and nonnegative, with at least one positive price.")
        if not np.isfinite(income).all() or (income <= 0).any():
            raise ValueError("Incomes must be finite and positive.")
        product_indices, agent_indices = get_indices(product_markets), get_indices(agent_markets)
        if product_indices.keys() != agent_indices.keys():
            raise ValueError("Product and agent data must contain the same markets.")

        excluded = extract_matrix(product_data, 'demand_instruments')
        if excluded is None or excluded.shape[0] != prices.size or not np.isfinite(excluded).all():
            raise ValueError("Supply finite excluded price instruments in demand_instruments.")
        if np.any(np.isclose(excluded, prices, rtol=1e-12, atol=1e-12).all(axis=0)):
            raise ValueError("Observed prices cannot be used as an excluded demand instrument.")

        upper = income.max()
        if basis == 'inverse_bernstein':
            lower = 0.
        elif affordability:
            lower = np.inf
            for t, rows in product_indices.items():
                disposable = income[agent_indices[t]].T - prices[rows]
                lower = min(lower, disposable.min(where=disposable > 0, initial=np.inf))
            # Use zero if the strictly positive values provide no interval.
            if lower >= upper:
                lower = 0.
        else:
            lower = min(income[agent_indices[t]].min() - prices[rows].max() for t, rows in product_indices.items())
        if income_scale is not None:
            lower, upper = np.arcsinh(np.array([lower, upper]) / income_scale)
        if not np.isfinite([lower, upper]).all() or upper <= lower:
            raise ValueError("Disposable income must have a finite, nonzero range.")
        agent_formulation = sieves[basis](degree, lower, upper, income_scale)
        formulations[1] = _IncomeX2(formulations[1], agent_formulation.name)
        super().__init__(
            formulations, product_data, agent_formulation, agent_data, costs_type=costs_type,
            add_exogenous=add_exogenous,
        )
        self.degree = degree
        self._income_affordability = bool(affordability)
        self._initialize_income_design()
        self._check_excluded_instrument_rank(excluded)

    def _initialize_income_design(self) -> None:
        """Validate observed choice sets and cache designs at the estimation prices."""
        agent_formulation = self.agent_formulation
        inverse = isinstance(agent_formulation, InverseBernsteinIncome)
        self._income_sieve_markets = {}
        for t, rows in self._product_market_indices.items():
            agents = self._agent_market_indices[t]
            incomes = self.agents.demographics[agents, 0][None, :]
            prices = self.products.prices[rows]
            available = np.broadcast_to(self.agents.weights[agents].T > 0, (rows.size, agents.size))
            if self.agents.availability.size:
                available = available & (self.agents.availability[agents, :rows.size].T > 0)
            if inverse:
                available = available & (prices < incomes)
            elif self._income_affordability:
                available = available & (prices <= incomes)
            impossible = np.flatnonzero(~available.any(axis=1))
            if impossible.size:
                raise ValueError(
                    f"Market {t!r} has products with positive observed shares unavailable to all "
                    f"positive-weight agents (zero-based product rows {rows[impossible[:5]].tolist()})."
                )

            if inverse:
                self._income_sieve_markets[t] = agent_formulation.market_design(prices, incomes)
            else:
                price_basis = agent_formulation.market_basis(prices, incomes)
                price_derivatives = agent_formulation.market_basis(prices, incomes, order=1)
                self._income_sieve_markets[t] = price_basis, price_derivatives

    def _check_excluded_instrument_rank(self, excluded: Array) -> None:
        """Count excluded directions after absorption and partialling out the utility controls."""
        if self._absorb_demand_ids is not None:
            excluded, errors = self._absorb_demand_ids(excluded)
            self._handle_errors(errors, 'raise')
        x = self.products.X1
        x_scale = np.linalg.norm(x, axis=0)
        x_basis = scipy.linalg.orth(x / np.where(x_scale > 0, x_scale, 1))
        excluded_scale = np.linalg.norm(excluded, axis=0)
        standardized = excluded / np.where(excluded_scale > 0, excluded_scale, 1)
        partialled = standardized - x_basis @ (x_basis.T @ standardized)
        singular_values = scipy.linalg.svdvals(partialled)
        tolerance = np.finfo(singular_values.dtype).eps * max(standardized.shape) * np.linalg.norm(standardized)
        self.excluded_instrument_rank = int((singular_values > tolerance).sum())
        if self.excluded_instrument_rank < self.degree:
            raise ValueError(
                f"A degree-{self.degree} sieve requires at least {self.degree} independent excluded demand instrument "
                f"directions after removing X1 and fixed effects; found {self.excluded_instrument_rank}."
            )

    def solve(
        self, sigma: Optional[Any] = None, *, increments: Optional[Any] = None,
        coefficients: Optional[Any] = None, **kwargs: Any,
    ) -> ProblemResults:
        """Fit the model subject to a weakly increasing income effect.

        For Bernstein, set `increments` to a positive starting vector of length `degree`.
        For cubic Chebyshev, `coefficients` initializes the three basis coefficients. The built-in
        SLSQP optimizer applies the derivative constraint to the entire fitted interval.
        Choose one-step GMM with `method='1s'` for the usual sieve projection weighting, or use
        pyBLP's two-step GMM and clustering options. The estimated sieve parameters are in `results.pi[0, 1:]`.
        With `sigma=None`, only income and the logit shocks vary across agents.
        """
        if 'pi' in kwargs or 'pi_bounds' in kwargs:
            raise TypeError("Initialize the income sieve with increments or coefficients.")
        pi, bounds = self._sieve_parameters(increments, coefficients)
        if sigma is None:
            sigma = np.zeros((self.K2, self.K2), options.dtype)
        if isinstance(self.agent_formulation, ChebyshevIncome):
            if kwargs.get('optimization') is not None:
                raise TypeError("The Chebyshev sieve uses the built-in monotonicity-constrained optimizer.")
            kwargs['optimization'] = Optimization(optimize_monotone_chebyshev)
            kwargs.setdefault('check_optimality', 'gradient')
        else:
            optimization = kwargs.get('optimization') or Optimization('l-bfgs-b')
            if not isinstance(optimization, Optimization) or not optimization._supports_bounds:
                raise ValueError("Supply an Optimization that supports bounds for the monotone sieve.")
            kwargs['optimization'] = optimization
        return super().solve(sigma=sigma, pi=pi, pi_bounds=bounds, **kwargs)

    def _sieve_parameters(self, increments: Optional[Any], coefficients: Optional[Any]) -> tuple:
        """Build the same nonlinear parameter block for GMM and both Bayesian estimators."""
        pi = np.zeros((self.K2, self.D), options.dtype)
        lower = np.zeros_like(pi)
        upper = np.zeros_like(pi)
        upper[0, 1:] = np.inf
        if isinstance(self.agent_formulation, ChebyshevIncome):
            if increments is not None:
                raise TypeError("Use coefficients to initialize the Chebyshev sieve.")
            start = np.array([1., .001, .001] if coefficients is None else coefficients,
                             dtype=options.dtype, copy=True)
            if start.shape != (3,) or not np.isfinite(start).all() or not start.any():
                raise ValueError("coefficients must be a finite, nonzero vector of three starting values.")
            if (chebyshev_slope_constraints(start) @ start).min() < -1e-10:
                raise ValueError("Starting Chebyshev coefficients must imply a weakly increasing income effect.")
            if (start == 0).any():
                tiny = 1e-10 * max(1, np.abs(start).max())
                start[start == 0] = tiny
                start[0] += 16 * tiny
            lower = -upper
        else:
            if coefficients is not None:
                raise TypeError("Use increments to initialize the Bernstein sieve.")
            start = np.ones(self.degree) if increments is None else np.asarray(increments, options.dtype)
            if start.shape != (self.degree,) or not np.isfinite(start).all() or (start <= 0).any():
                raise ValueError(f"increments must be a vector of {self.degree} finite, positive starting values.")
            if isinstance(self.agent_formulation, InverseBernsteinIncome):
                lower[0, -1] = min(1e-8, start[-1])
        pi[0, 1:] = start
        return pi, (lower, upper)

    def _sieve_in_support(self, pi: Array) -> bool:
        """Joint shape restriction at a candidate draw, including interior extrema of the cubic."""
        c = pi[0, 1:]
        if isinstance(self.agent_formulation, ChebyshevIncome):
            return bool(np.min(chebyshev_slope_constraints(c) @ c) >= -1e-10)
        return bool(np.all(c >= 0) and (not isinstance(self.agent_formulation, InverseBernsteinIncome) or c[-1] > 0))

    def compute_income_effect(self, results: ProblemResults, disposable_income: Any, order: int = 0) -> Array:
        """Evaluate the fitted f, or its first or second derivative, in original income units."""
        if results.problem is not self:
            raise ValueError("results must be from this IncomeSieveProblem.")
        disposable = np.asarray(disposable_income, options.dtype)
        if isinstance(self.agent_formulation, InverseBernsteinIncome):
            return self.agent_formulation.evaluate(disposable, results.pi[0, 1:], order)
        return self.agent_formulation.basis(disposable, order) @ results.pi[0, 1:]



class OptimalInstrumentIncomeSieveProblem(IncomeSieveProblem, OptimalInstrumentProblem):
    """An income-sieve problem with updated instruments and the original income restrictions."""

    def __init__(self, problem: IncomeSieveProblem, demand_instruments: Array, supply_instruments: Array) -> None:
        OptimalInstrumentProblem.__init__(self, problem, demand_instruments, supply_instruments)
        self.degree = problem.degree
        self._income_affordability = getattr(problem, '_income_affordability', False)
        self._initialize_income_design()
        self._check_excluded_instrument_rank(demand_instruments)


class ImportanceSamplingIncomeSieveProblem(IncomeSieveProblem, ImportanceSamplingProblem):
    """An income-sieve problem with a new integration sample and the original income restrictions."""

    def __init__(self, problem: IncomeSieveProblem, sampled_agents: RecArray) -> None:
        ImportanceSamplingProblem.__init__(self, problem, sampled_agents)
        self.degree = problem.degree
        self._income_affordability = getattr(problem, '_income_affordability', False)
        self.excluded_instrument_rank = problem.excluded_instrument_rank
        self._initialize_income_design()
