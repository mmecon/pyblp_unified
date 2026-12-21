"""Profiled GMM for the Birchall–Mohapatra–Verboven Box–Cox demand model."""

from collections import ChainMap
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.optimize
import sympy as sp

from .problem import Problem
from .. import exceptions, options
from ..configurations.formulation import ColumnFormulation, Formulation
from ..configurations.integration import Integration
from ..configurations.optimization import Optimization
from ..results.boxcox_results import BoxCoxResults
from ..utilities.basics import Array, Groups, extract_matrix, output, structure_matrices


def _transform(prices: Array, power: float) -> Array:
    if power == 1:
        return prices - 1
    logs = np.log(prices)
    if power == 0:
        return logs
    return np.expm1(power * logs) / power


class _BoxCoxPrice(ColumnFormulation):
    """A price column that evaluates in raw price units, including at counterfactual prices."""

    def __init__(self, power: float) -> None:
        super().__init__('prices', sp.Symbol('prices'))
        self.power = power

    def __str__(self) -> str:
        return 'Box-Cox(prices)'

    def evaluate(self, data: Mapping, data_override: Optional[Mapping] = None) -> Array:
        prices = data_override['prices'] if data_override is not None and 'prices' in data_override else data['prices']
        return _transform(prices, self.power)

    def differentiate(self, name: str, order: int = 1) -> sp.Expr:
        if name != 'prices':
            return sp.S.Zero
        coefficient = sp.prod(self.power - k for k in range(1, order))
        return coefficient * self.expression ** (self.power - order)

    def evaluate_derivative(
        self, name: str, data: Mapping, data_override: Optional[Mapping] = None, order: int = 1,
    ) -> Array:
        if name == 'prices' and order in (1, 2):
            prices = data_override['prices'] if data_override is not None and 'prices' in data_override else data['prices']
            if order == 1:
                return prices ** (self.power - 1)
            return (self.power - 1) * prices ** (self.power - 2)
        return super().evaluate_derivative(name, data, data_override, order)


class _BoxCoxFormulation(Formulation):
    """Build a standard product matrix with a Box–Cox price column."""

    def __init__(self, formulation: Formulation, power: float) -> None:
        self.__dict__.update(formulation.__dict__)
        self.original = formulation
        self.power = power

    def __reduce__(self) -> tuple:
        return type(self), (self.original, self.power)

    def _build_matrix(self, data: Mapping, *args: Any, **kwargs: Any) -> tuple:
        matrix, columns, underlying = super()._build_matrix(data, *args, **kwargs)
        for index, column in enumerate(columns):
            if 'prices' in column.names:
                columns[index] = _BoxCoxPrice(self.power)
                matrix[:, index] = _transform(matrix[:, index], self.power)
        return matrix, columns, underlying


class BoxCoxProblem:
    r"""Demand GMM with Box–Cox utility and multi-unit purchases.

    Use a bare `prices` term in X1 and optionally X2. Additional non-price regressors, absorbed fixed
    effects, and pyBLP agent configurations are supported. Product data use raw, positive prices and
    `shares` equal to quantity sold divided by the number of potential consumers. Supply `budget`
    in the same units as price, either as a scalar or a product-aligned vector constant within each
    market. It represents the category budget per potential consumer, such as a fixed fraction of
    regional income. The inversion target is `shares * (prices / budget) ** (1 - lambda_)`.
    """

    def __init__(
        self,
        product_formulations: Union[Formulation, Sequence[Optional[Formulation]]],
        product_data: Mapping,
        budget: Any,
        agent_formulation: Optional[Formulation] = None,
        agent_data: Optional[Mapping] = None,
        integration: Optional[Integration] = None,
        rc_types: Optional[Sequence[str]] = None,
        epsilon_scale: float = 1.0,
        add_exogenous: bool = True,
    ) -> None:
        if isinstance(product_formulations, Formulation):
            product_formulations = [product_formulations]
        if not isinstance(product_formulations, Sequence) or not 1 <= len(product_formulations) <= 3:
            raise TypeError("Specify an X1 formulation and optionally an X2 formulation.")
        if len(product_formulations) == 3 and product_formulations[2] is not None:
            raise ValueError("BoxCoxProblem estimates demand from aggregate moments. Costs are recovered after estimation.")
        formulations = tuple(product_formulations[:2])
        prices_symbol = sp.Symbol('prices')
        for formulation in formulations:
            if formulation is None:
                continue
            if not isinstance(formulation, Formulation):
                raise TypeError("Each product formulation must be a Formulation instance or None.")
            if ('shares' in formulation._names | formulation._absorbed_names or
                    'prices' in formulation._absorbed_names or
                    any(prices_symbol in e.free_symbols and e != prices_symbol for e in formulation._expressions)):
                raise ValueError("Use prices as a bare term in X1 and optionally X2, with no shares terms.")
        if not isinstance(formulations[0], Formulation) or prices_symbol not in formulations[0]._expressions:
            raise ValueError("X1 must include a bare prices term.")

        fields = {}
        for name in ('market_ids', 'prices', 'shares'):
            field = extract_matrix(product_data, name)
            if field is None or field.shape[1] != 1:
                raise ValueError(f"product_data must contain a one-dimensional {name} field.")
            fields[name] = field
        self._prices = np.array(fields['prices'], dtype=options.dtype, copy=True)
        self._quantity_shares = np.array(fields['shares'], dtype=options.dtype, copy=True)
        budget = np.asarray(budget, options.dtype)
        if budget.ndim == 0:
            budget = np.full(self._prices.shape, budget, options.dtype)
        elif budget.ndim == 1:
            budget = budget[:, None]
        if self._prices.shape != self._quantity_shares.shape or self._prices.shape != fields['market_ids'].shape:
            raise ValueError("prices, shares and market_ids must have the same number of rows.")
        if budget.shape != self._prices.shape:
            raise ValueError("budget must be a scalar or have one entry per product.")
        for name, values in [('prices', self._prices), ('shares', self._quantity_shares), ('budget', budget)]:
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"{name} must be finite and strictly positive.")
        self._groups = Groups(fields['market_ids'])
        first = self._groups.sort_indices[self._groups.reduce_indices]
        if not np.array_equal(budget, self._groups.expand(budget[first])):
            raise ValueError("budget must be constant within each market.")

        self._budget = budget.copy()
        self._log_shares = np.log(self._quantity_shares)
        self._log_price_budget = np.log(self._prices) - np.log(self._budget)
        self._formulations = formulations
        self._product_data = product_data
        self._agent_options = dict(
            agent_formulation=agent_formulation, agent_data=agent_data, integration=integration,
            rc_types=rc_types, epsilon_scale=epsilon_scale, add_exogenous=add_exogenous,
        )

    def _choice_shares(self, power: float) -> Array:
        if power == 1:
            return self._quantity_shares
        with np.errstate(over='ignore', under='ignore'):
            return np.exp(self._log_shares + (1 - power) * self._log_price_budget)

    def _largest_choice_share(self, power: float) -> float:
        with np.errstate(over='ignore'):
            return float(self._groups.sum(self._choice_shares(power)).max())

    def _build_problem(self, power: float, shares: Array, template: Optional[Problem]) -> Problem:
        formulations = [_BoxCoxFormulation(f, power) if f is not None else None for f in self._formulations]
        if template is None:
            data = ChainMap({'shares': shares, 'prices': self._prices}, self._product_data)
            data.shape = self._prices.shape
            return Problem(formulations, data, **self._agent_options)

        # Keep the same simulated agents, instruments, and fixed effect residualizer at every power.
        problem = object.__new__(Problem)
        problem.__dict__.update(template.__dict__)
        matrix_fields = {'shares': (shares, template.products.shares.dtype)}
        transformed = _transform(self._prices, power)
        for name, columns in [('X1', template._X1_formulations), ('X2', template._X2_formulations)]:
            price_columns = [k for k, column in enumerate(columns) if isinstance(column, _BoxCoxPrice)]
            if not price_columns:
                continue
            index, = price_columns
            matrix = template.products[name].copy()
            price_column = transformed
            if name == 'X1' and template._absorb_demand_ids is not None:
                price_column, errors = template._absorb_demand_ids(transformed)
                template._handle_errors(errors, 'raise')
            matrix[:, [index]] = price_column
            columns = tuple(_BoxCoxPrice(power) if k == index else c for k, c in enumerate(columns))
            matrix_fields[(columns, name)] = (matrix, matrix.dtype)
            setattr(problem, f'_{name}_formulations', columns)

        modified_names = {key if isinstance(key, str) else key[1] for key in matrix_fields}
        for name in template.products.dtype.names:
            if name not in modified_names:
                field = template.products.dtype.fields[name]
                key = (field[2], name) if len(field) == 3 else name
                matrix_fields[key] = (template.products[name], template.products[name].dtype)
        problem.products = structure_matrices(matrix_fields)
        problem.product_formulations = (*formulations, *([None] * (3 - len(formulations))))
        return problem

    def solve(
        self,
        lambda_: Optional[float] = None,
        *,
        lambda_bounds: Tuple[float, float] = (-1.0, 1.0),
        lambda_grid_size: int = 9,
        lambda_tol: float = 1e-5,
        method: str = '2s',
        W: Optional[Any] = None,
        **solve_options: Any,
    ) -> BoxCoxResults:
        """Estimate a common Box–Cox power or fix it at a supplied value.

        With `lambda_=None`, each GMM step searches a grid over `lambda_bounds` and refines the best
        grid point with a bounded optimizer. Each trial in a step uses the same weighting matrix and
        reoptimizes the other parameters. Standard demand-side solve options such as `sigma`, `pi`,
        `rho`, `beta`, `optimization`, `iteration`, `W_type` and `se_type` are passed to pyBLP.
        """
        if method not in {'1s', '2s'}:
            raise ValueError("method must be '1s' or '2s'.")
        if lambda_ is not None:
            lambda_ = float(lambda_)
            if not np.isfinite(lambda_) or lambda_ > 1:
                raise ValueError("lambda_ must be finite and at most 1.")
            grid = np.asarray([lambda_])
        else:
            lower, upper = (float(bound) for bound in lambda_bounds)
            if not np.isfinite([lower, upper]).all() or not lower < upper <= 1:
                raise ValueError("lambda_bounds must be finite and satisfy lower < upper <= 1.")
            if not isinstance(lambda_grid_size, int) or lambda_grid_size < 3:
                raise ValueError("lambda_grid_size must be an integer of at least 3.")
            if not np.isfinite(lambda_tol) or lambda_tol <= 0:
                raise ValueError("lambda_tol must be finite and positive.")
            grid = np.linspace(lower, upper, lambda_grid_size)
            if not any(self._largest_choice_share(float(power)) < 1 for power in grid):
                # The maximum market share sum is convex in the power, even if the feasible interval is narrow.
                feasible = scipy.optimize.minimize_scalar(self._largest_choice_share, bounds=(lower, upper),
                                                          method='bounded', options={'xatol': lambda_tol})
                grid = np.sort(np.append(grid, feasible.x))

        for name in ('micro_moments', 'micro_sample_covariances', 'resample_agent_data', 'phi', 'phi_bounds',
                     'gamma', 'gamma_bounds', 'initial_update', 'demand_moment_types'):
            if name in solve_options:
                raise TypeError(f"{name} is outside BoxCoxProblem's aggregate demand GMM specification.")
        solve_options.setdefault('check_optimality', 'gradient')
        solve_options.setdefault('optimization', Optimization('l-bfgs-b', {'ftol': 1e-13, 'gtol': 1e-7}))
        solve_options.setdefault('error_behavior', 'raise')
        template = None
        step_results = []
        for step in range(1 if method == '1s' else 2):
            output(f"Solving Box–Cox GMM step {step + 1} ...")
            scores = {}
            best_power, best_fit = None, None
            convergence_error = None

            def evaluate(power: float) -> float:
                nonlocal template, W, best_power, best_fit, convergence_error
                power = float(power)
                if power in scores:
                    return scores[power]
                score = np.inf
                shares = self._choice_shares(power)
                with np.errstate(over='ignore'):
                    feasible = (shares > 0).all() and (self._groups.sum(shares) < 1).all()
                if feasible:
                    problem = self._build_problem(power, shares, template)
                    if template is None:
                        template = problem
                    output(f"Box–Cox power = {power:.8g}")
                    try:
                        fit = problem.solve(method='1s', W=W, **solve_options)
                    except (exceptions.ThetaConvergenceError, exceptions.DeltaConvergenceError) as error:
                        if lambda_ is not None:
                            raise
                        convergence_error = error
                        output(f"Skipping power {power:.8g} because the inner solve did not converge.")
                        scores[power] = score
                        return score
                    W = fit.W
                    if fit.converged and fit.fp_converged[:, -1].all() and not fit.clipped_shares.any():
                        score = fit.objective.item()
                        if np.isfinite(score) and (best_fit is None or score < best_fit.objective.item()):
                            best_power, best_fit = power, fit
                scores[power] = score
                return score

            grid_scores = [evaluate(power) for power in grid]
            if best_fit is None:
                raise ValueError(
                    "No valid Box–Cox fit. Check the inner solve and verify that the implied choice shares "
                    "are positive and sum to less than one within each market at a candidate power."
                ) from convergence_error
            if lambda_ is None:
                index = int(np.argmin(grid_scores))
                left, right = float(grid[max(0, index - 1)]), float(grid[min(grid.size - 1, index + 1)])
                # Avoid sending infeasible points to the inner BLP optimizer or to the scalar interpolation.
                for border in (left, right):
                    if self._largest_choice_share(border) >= 1:
                        root = scipy.optimize.brentq(
                            lambda power: self._largest_choice_share(power) - 1, *sorted((border, best_power)),
                        )
                        if border == left:
                            left = root
                        else:
                            right = root
                if right - left > lambda_tol:
                    def refinable_score(power: float) -> float:
                        score = evaluate(power)
                        return score if np.isfinite(score) else 1e100

                    refined = scipy.optimize.minimize_scalar(
                        refinable_score, bounds=(left, right), method='bounded', options={'xatol': lambda_tol},
                    )
                    if not refined.success:
                        raise RuntimeError(f"Box–Cox profile optimization failed: {refined.message}")
            step_results.append((best_power, best_fit))
            W = best_fit.updated_W
            if step == 0 and method == '2s' and lambda_ is None:
                grid = np.unique(np.append(grid, best_power))

        power, fit = step_results[-1]
        return BoxCoxResults(
            power, lambda_ is None, fit, self._budget, self._quantity_shares, self._log_price_budget, step + 1,
            first_step=step_results[0] if method == '2s' else None,
        )
