r"""Share contractions and supply Jacobians of all markets solved at once, for :class:`pyblp.QuasiBayes` and
:class:`pyblp.BayesianBLP`.

Samplers evaluate the model tens of thousands of times. In problems with many small markets (pyBLP's Nevo example: 94
markets of 24 products and 20 agents), almost all of that time is Python overhead: every market runs its own SQUAREM
loop over tiny arrays, at about 25 microseconds per contraction step. Here all markets are stacked into zero-padded
``(T, J, I)`` arrays and iterated together, using an optional compiled C kernel (``_bayes_kernel.dylib``) when
available and falling back transparently to vectorized NumPy.

For full-likelihood Bayesian BLP with a Bertrand-Nash supply side, :class:`BatchedSupply` additionally precomputes
static price derivatives and firm partitions, batches firm-level markup solves across size buckets, and exploits the
exact block-diagonal-plus-rank-I structure of :math:`\Delta + M - \partial s / \partial p` via the Matrix Determinant
Lemma when :math:`I < J`.

The solutions equal pyBLP's market-by-market solutions up to rounding in the order of summation.
"""

import ctypes
import os
from typing import Any, Callable, Dict, Hashable, List, Optional, Tuple

import numpy as np
import scipy.special

from . import options
from .configurations.bernstein import InverseBernsteinIncome
from .configurations.iteration import Iteration, infinity_norm, simple_iterator, squarem_iterator
from .markets.problem_market import ProblemMarket
from .utilities.basics import Array, SolverStats


# ----------------------------------------------------------------------------------------------------------------------
# optional native C contraction kernel (compiled from _bayes_kernel.c; transparent fallback to NumPy)
# ----------------------------------------------------------------------------------------------------------------------

def _load_c_kernel() -> Optional[ctypes.CDLL]:
    """Load the compiled C contraction kernel next to this module, if present."""
    if os.environ.get('PYBLP_DISABLE_BAYES_C_KERNEL'):
        return None
    from pathlib import Path
    from subprocess import SubprocessError
    from .utilities.native import compile_library

    try:
        lib = ctypes.CDLL(str(compile_library(Path(__file__).with_name('_bayes_kernel.c'))))
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int64)
        c_up = ctypes.POINTER(ctypes.c_uint8)
        lib.solve_contraction_all.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_ip, c_ip,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_up,
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            c_dp, c_up, c_ip, c_ip, c_up, c_dp,
        ]
        lib.solve_contraction_all.restype = None
        return lib
    except (OSError, SubprocessError):
        return None


_C_KERNEL = _load_c_kernel()


# ----------------------------------------------------------------------------------------------------------------------
# batched share contraction
# ----------------------------------------------------------------------------------------------------------------------

class _IncomeDesign:
    """Product-by-type sieve bases at observed prices. Only the intercept loads the sieve."""

    def __init__(self, problem, markets, J, I):
        formulation = problem.agent_formulation
        self.inverse = isinstance(formulation, InverseBernsteinIncome)
        shape = (len(markets), J, I, problem.degree)
        self.inside = np.zeros(shape)
        self.available = np.zeros(shape[:-1], bool)
        if self.inverse:
            self.outside = np.ones((len(markets), 1, I, problem.degree))
        if problem.K3:
            self.first = np.zeros(shape)
            self.second = np.zeros(shape)
        for k, market in enumerate(markets):
            rows = k, slice(0, market.J), slice(0, market.I)
            disposable = market._income - market.products.prices
            if self.inverse:
                inside, outside, slope, available = market._inverse_design
                self.inside[rows] = inside
                self.outside[k, :, :market.I] = outside
                self.available[rows] = available
                if problem.K3:
                    self.first[rows] = slope
                    self.second[rows] = formulation.basis(np.maximum(disposable, 0), 2)
            else:
                self.inside[rows] = market._income_basis
                self.available[rows] = disposable >= 0 if problem._income_affordability else True
                if problem.K3:
                    self.first[rows] = market._income_derivatives
                    self.second[rows] = formulation.market_basis(market.products.prices, market._income, 2)
        self.no_choices = ~self.available.any(axis=1)

    def reciprocal(self, increments):
        denominator = self.inside @ increments
        return np.divide(1., denominator, out=np.zeros_like(denominator), where=self.available)

    def apply(self, mu, increments):
        if self.inverse:
            mu += 1. / (self.outside @ increments) - self.reciprocal(increments)
        else:
            mu += self.inside @ increments
        mu[~self.available] = -np.inf
        return mu

    def derivatives(self, increments):
        first, second = self.first @ increments, self.second @ increments
        if self.inverse:
            inverse = self.reciprocal(increments)
            return -first * inverse**2, (second - 2 * first**2 * inverse) * inverse**2
        return first, second


class BatchedContraction(object):
    """Stacked market data and a batched solver for delta. Create it with :meth:`create`."""

    income = None  # also supports saved non-sieve samplers from earlier releases

    def __init__(self, problem: Any, parameters: Any, iteration: Iteration, shares_bounds: Tuple[float, float],
                 sigma: Array, pi: Array, rho: Array) -> None:
        self.problem = problem
        self.parameters = parameters
        self.market_ids = list(problem.unique_market_ids)
        self.T = len(self.market_ids)
        self.K2 = problem.K2
        self.D = problem.D
        self.rc_types = list(parameters.rc_types)
        self.iteration = iteration
        method_options = iteration._method_options
        self.squarem = iteration._iterator.func is squarem_iterator
        self.atol = float(method_options['atol'])
        self.rtol = float(method_options['rtol'])
        self.max_evaluations = int(method_options['max_evaluations'])
        if self.squarem:
            self.scheme = int(method_options['scheme'])
            self.step_min = float(method_options['step_min'])
            self.step_max = float(method_options['step_max'])
            self.step_factor = float(method_options['step_factor'])
        else:
            self.scheme = 3
            self.step_min = 1.0
            self.step_max = 1.0
            self.step_factor = 4.0
        self.shares_bounds = shares_bounds

        # market data as pyBLP's markets see it (e.g., with missing columns of nodes filled with zeros)
        markets = [ProblemMarket(problem, t, parameters, sigma, pi, rho) for t in self.market_ids]
        if problem.K3 > 0:
            for market in markets:
                market.get_ownership_matrix()
        self.markets = dict(zip(self.market_ids, markets))
        self.J = np.array([m.J for m in markets], np.int64)
        self.I = np.array([m.I for m in markets], np.int64)
        J, I = int(self.J.max()), int(self.I.max())
        self.income = (_IncomeDesign(problem, markets, J, I)
                       if hasattr(problem, '_income_sieve_markets') else None)
        self.X2 = np.zeros((self.T, J, self.K2))
        self.nodes = np.zeros((self.T, I, self.K2))
        self.demographics = np.zeros((self.T, I, self.D))
        self.weights = np.zeros((self.T, I))
        self.log_shares = np.zeros((self.T, J))
        self.observed_shares = np.ones((self.T, J))
        self.product_mask = np.zeros((self.T, J), np.bool_)
        self.agent_mask = np.zeros((self.T, I), np.bool_)
        rows = np.full((self.T, J), -1, np.int64)
        for t, (market_id, market) in enumerate(zip(self.market_ids, markets)):
            Jt, It = market.J, market.I
            self.X2[t, :Jt] = market.products.X2
            self.nodes[t, :It] = market.agents.nodes
            if self.D > 0 and self.income is None:
                self.demographics[t, :It] = market.agents.demographics
            self.weights[t, :It] = market.agent_weights.ravel()
            self.observed_shares[t, :Jt] = market.products.shares.ravel()
            self.log_shares[t, :Jt] = np.log(market.products.shares.ravel())
            self.product_mask[t, :Jt] = True
            self.agent_mask[t, :It] = True
            rows[t, :Jt] = problem._product_market_indices[market_id]
        self.flat_positions = np.flatnonzero(self.product_mask)
        self.rows = rows.ravel()[self.flat_positions]

        # precomputed constants for fast contractions, probabilities, and log det(ds/d delta)
        self.uniform_J = bool(self.product_mask.all())
        self.uniform_I = bool(self.agent_mask.all())
        self.nodes_T = np.ascontiguousarray(self.nodes.transpose(0, 2, 1))
        self.demographics_T = np.ascontiguousarray(self.demographics.transpose(0, 2, 1)) if self.D > 0 else None
        self.nonnegative_weights = bool((self.weights >= 0).all())
        self.sqrt_weights = np.sqrt(np.maximum(self.weights, 0.0)) if self.nonnegative_weights else None
        self.inv_observed_shares = 1.0 / self.observed_shares
        self.sum_log_observed_shares = np.log(self.observed_shares).sum(axis=1)
        self.eye_I = np.eye(I)
        self.eye_J = np.eye(J)
        self._c_work = np.empty(7 * J + I, np.float64)

        # check the batched mu against pyBLP's at the configuration's parameters
        mu = self.compute_mu(sigma, pi)
        self.verified = all(
            np.allclose(mu[t, :m.J, :m.I], m.compute_mu(), rtol=1e-12, atol=1e-12, equal_nan=True)
            for t, m in enumerate(markets)
        )

    @classmethod
    def create(cls, problem: Any, parameters: Any, iteration: Optional[Iteration], fp_type: str,
               shares_bounds: Tuple[float, float], sigma: Array, pi: Array, rho: Array) -> Optional['BatchedContraction']:
        """A batched solver, or None if the problem or the contraction settings are not supported."""
        if iteration is None:
            iteration = Iteration('squarem', {'atol': 1e-14})
        method_options = getattr(iteration, '_method_options', {})
        iterator = getattr(getattr(iteration, '_iterator', None), 'func', None)
        supported = (
            problem.K2 > 0 and problem.H == 0 and problem.epsilon_scale == 1 and fp_type == 'safe_linear' and
            problem.agents.availability.size == 0 and problem.agents.demographics.ndim == 2 and
            iterator in {squarem_iterator, simple_iterator} and not iteration._compute_jacobian and
            method_options.get('norm') is infinity_norm and not iteration._universal_display
        )
        if not supported:
            return None
        if hasattr(problem, '_income_sieve_markets'):
            # IncomeSieveProblem fixes the other demographics coefficients at zero. Avoid
            # allocating several enormous padded bases on very unbalanced panels.
            if (not options.unified_fast_paths or options.dtype != np.float64 or
                    parameters.rc_types[0] != 'linear' or pi[0, 0] != 0 or np.any(pi[1:])):
                return None
            J = max(map(len, problem._product_market_indices.values()))
            I = max(map(len, problem._agent_market_indices.values()))
            if len(problem.unique_market_ids) * J * I * problem.degree * (3 if problem.K3 else 1) > 32_000_000:
                return None
        batched = cls(problem, parameters, iteration, shares_bounds, sigma, pi, rho)
        return batched if batched.verified else None

    # --- data movement --------------------------------------------------------------------------------------------

    def stack(self, vector: Array) -> Array:
        """N x 1 product-level values as a zero-padded T x J array."""
        stacked = np.zeros(self.product_mask.shape)
        stacked.ravel()[self.flat_positions] = np.asarray(vector).ravel()[self.rows]
        return stacked

    def unstack(self, stacked: Array) -> Array:
        """A padded T x J (x ...) array as N x 1 (x ...) product-level values."""
        output = np.empty((self.problem.N,) + stacked.shape[2:])
        output[self.rows] = stacked.reshape((-1,) + stacked.shape[2:])[self.flat_positions]
        return output.reshape((self.problem.N, 1) + stacked.shape[2:]) if stacked.ndim == 2 else output

    # --- utilities --------------------------------------------------------------------------------------------------

    def compute_mu_and_coefficients(self, sigma: Array, pi: Array) -> Tuple[Array, Array]:
        """mu (T x J x I) and random coefficients (T x K2 x I) for all markets."""
        coefficients = np.matmul(sigma, self.nodes_T)
        if self.D > 0 and self.income is None:
            coefficients = coefficients + np.matmul(pi, self.demographics_T)
        for k, rc_type in enumerate(self.rc_types):
            if rc_type == 'log':
                coefficients[:, k] = np.exp(coefficients[:, k])
            elif rc_type == 'logit':
                coefficients[:, k] = scipy.special.expit(coefficients[:, k])
        mu = np.matmul(self.X2, coefficients)
        if self.income is not None:
            mu = self.income.apply(mu, pi[0, 1:])
        return mu, coefficients

    def compute_mu(self, sigma: Array, pi: Array) -> Array:
        """mu for all markets (T x J x I), as Market.compute_mu."""
        return self.compute_mu_and_coefficients(sigma, pi)[0]

    def prepare(self, mu: Array) -> Dict[str, Array]:
        """Pre-compute the factored exponentiated mu for the contraction."""
        if self.income is not None:
            # Structural -inf means zero purchase probability. A type with no affordable
            # products has outside probability one. Reject any other nonfinite utility.
            mu_max = mu.max(axis=1)
            mu_max[self.income.no_choices] = 0.
            exp_mu = np.exp(mu - mu_max[:, None, :])
            finite = (np.isfinite(mu) | ~self.income.available).all(axis=(1, 2))
        elif self.uniform_J:
            mu_max = mu.max(axis=1)
            if not self.uniform_I:
                mu_max[~self.agent_mask] = 0.0
            exp_mu = np.exp(mu - mu_max[:, None, :])
            if not self.uniform_I:
                exp_mu *= self.agent_mask[:, None, :]
            finite = np.isfinite(mu if self.uniform_I else np.where(self.agent_mask[:, None, :], mu, 0.0)).all(
                axis=(1, 2)
            )
        else:
            masked = np.where(self.product_mask[..., None], mu, -np.inf)
            mu_max = masked.max(axis=1)
            mu_max[~self.agent_mask] = 0.0
            exp_mu = np.exp(masked - mu_max[:, None, :])
            exp_mu *= self.agent_mask[:, None, :]
            finite = np.isfinite(
                np.where(self.product_mask[..., None] & self.agent_mask[:, None, :], mu, 0.0)
            ).all(axis=(1, 2))
        return {'mu': mu, 'mu_max': mu_max, 'exp_mu': exp_mu, 'finite': finite}

    def working_set(self, prepared: Dict[str, Array], index: Array) -> Dict[str, Array]:
        """The arrays used by compute_shares for the markets in (sorted) ``index``: views of the full arrays for all
        markets, otherwise copies (so that they are copied only when the set of markets shrinks)."""
        everything = index.size == self.T
        take = (lambda a: a) if everything else (lambda a: a[index])
        return {
            'index': index, 'mask': take(self.product_mask), 'agent_mask': take(self.agent_mask),
            'weights': take(self.weights), 'exp_mu': take(prepared['exp_mu']), 'mu_max': take(prepared['mu_max']),
        }

    def compute_shares(self, prepared: Dict[str, Array], work: Dict[str, Array], x: Array) -> Array:
        """Shares (with padded entries equal to one) of the markets in the working set at stacked delta ``x``."""
        exp_mu = work['exp_mu']
        if self.uniform_J:
            x_max = x.max(axis=1, keepdims=True)
            spread = x_max[:, 0] - x.min(axis=1)
            exp_x = np.exp(x - x_max)
        else:
            mask = work['mask']
            masked = np.where(mask, x, -np.inf)
            x_max = masked.max(axis=1, keepdims=True)
            spread = x_max[:, 0] - np.where(mask, x, np.inf).min(axis=1)
            exp_x = np.exp(masked - x_max)
        outside = np.exp(-(x_max + work['mu_max']))
        denominators = outside + np.matmul(exp_x[:, None, :], exp_mu)[:, 0, :]
        if not self.uniform_I:
            denominators[~work['agent_mask']] = 1.0
        shares = exp_x * np.matmul(exp_mu, (work['weights'] / denominators)[..., None])[..., 0]

        # the safe formula where delta varies too much for the factorization (as in the fast core)
        if not np.all(spread < 300.0):
            for k in np.flatnonzero(~(spread < 300.0)):
                t = work['index'][k]
                Jt, It = self.J[t], self.I[t]
                utilities = x[k, :Jt, None] + prepared['mu'][t, :Jt, :It]
                reduction = np.clip(utilities.max(axis=0, keepdims=True), 0, None)
                exp_utilities = np.exp(utilities - reduction)
                probabilities = exp_utilities / (np.exp(-reduction) + exp_utilities.sum(axis=0, keepdims=True))
                shares[k, :Jt] = probabilities @ self.weights[t, :It]
        if not self.uniform_J:
            shares[~work['mask']] = 1.0
        return shares

    def compute_probabilities(self, prepared: Dict[str, Array], delta: Array) -> Array:
        """Choice probabilities (T x J x I, zero for padded products and agents) at stacked delta, reusing the
        factored ``exp_mu`` when delta's spread is below 300 and falling back to pyBLP's safe formula otherwise."""
        if self.uniform_J:
            x_max = delta.max(axis=1, keepdims=True)
            spread = x_max[:, 0] - delta.min(axis=1)
            exp_x = np.exp(delta - x_max)
        else:
            masked = np.where(self.product_mask, delta, -np.inf)
            x_max = masked.max(axis=1, keepdims=True)
            spread = x_max[:, 0] - np.where(self.product_mask, delta, np.inf).min(axis=1)
            exp_x = np.exp(masked - x_max)
        exp_mu = prepared['exp_mu']
        outside = np.exp(-(x_max + prepared['mu_max']))
        denominators = outside + np.matmul(exp_x[:, None, :], exp_mu)[:, 0, :]
        if not self.uniform_I:
            denominators[~self.agent_mask] = 1.0
        probabilities = (exp_x[..., None] * exp_mu) / denominators[:, None, :]

        direct = ~(spread < 300.0) | ~np.isfinite(denominators).all(axis=1)
        if direct.any():
            for t in np.flatnonzero(direct):
                Jt, It = self.J[t], self.I[t]
                utilities = delta[t, :Jt, None] + prepared['mu'][t, :Jt, :It]
                reduction = np.clip(utilities.max(axis=0, keepdims=True), 0, None)
                exp_utilities = np.exp(utilities - reduction)
                probabilities[t, :Jt, :It] = exp_utilities / (
                    np.exp(-reduction) + exp_utilities.sum(axis=0, keepdims=True)
                )
        return probabilities

    def log_det_shares_by_delta(self, probabilities: Array) -> Array:
        """log det(ds/d delta) of each market, NaN where the determinant is not positive. ds/d delta = diag(s) - P W P'
        (observed shares s, agent probabilities P, agent weights W). With fewer agents than products and nonnegative
        weights, Sylvester's determinant identity gives the same value from an I x I SPD matrix:
        log det = sum_j log s_j + log det(I - W^(1/2) P' diag(s)^(-1) P W^(1/2))."""
        J, I = self.product_mask.shape[1], self.agent_mask.shape[1]
        if I < J and self.nonnegative_weights:
            scaled = probabilities * self.sqrt_weights[:, None, :]
            inner = self.eye_I - np.matmul(scaled.transpose(0, 2, 1), scaled * self.inv_observed_shares[..., None])
            try:
                chol = np.linalg.cholesky(inner)
                logdet = 2.0 * np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=1)
                return logdet + self.sum_log_observed_shares
            except np.linalg.LinAlgError:
                sign, logdet = np.linalg.slogdet(inner)
                return np.where(sign > 0, logdet + self.sum_log_observed_shares, np.nan)
        jacobian = self.observed_shares[..., None] * self.eye_J - np.matmul(
            probabilities * self.weights[:, None, :], probabilities.transpose(0, 2, 1)
        )
        sign, logdet = np.linalg.slogdet(jacobian)
        return np.where(sign > 0, logdet, np.nan)

    # --- the solver -------------------------------------------------------------------------------------------------

    def _solve_c(self, start: Array, prepared: Dict[str, Array]) -> Dict[str, Any]:
        """Solve all markets in one C call (exact SQUAREM / simple iteration per market)."""
        T = self.T
        J_pad, I_pad = self.product_mask.shape[1], self.agent_mask.shape[1]
        start_c = np.ascontiguousarray(start if self.uniform_J else np.where(self.product_mask, start, 0.0), np.float64)
        exp_mu = np.ascontiguousarray(prepared['exp_mu'], np.float64)
        mu_max = np.ascontiguousarray(prepared['mu_max'], np.float64)
        mu = np.ascontiguousarray(prepared['mu'], np.float64)
        finite_u8 = np.ascontiguousarray(prepared['finite'], np.uint8)
        delta_out = np.empty((T, J_pad), np.float64)
        conv_out = np.empty(T, np.uint8)
        iters_out = np.empty(T, np.int64)
        evals_out = np.empty(T, np.int64)
        clip_out = np.empty((T, J_pad), np.uint8)
        lower, upper = self.shares_bounds
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int64)
        c_up = ctypes.POINTER(ctypes.c_uint8)
        _C_KERNEL.solve_contraction_all(
            T, J_pad, I_pad,
            self.J.ctypes.data_as(c_ip), self.I.ctypes.data_as(c_ip),
            start_c.ctypes.data_as(c_dp), self.log_shares.ctypes.data_as(c_dp),
            exp_mu.ctypes.data_as(c_dp), mu_max.ctypes.data_as(c_dp), mu.ctypes.data_as(c_dp),
            self.weights.ctypes.data_as(c_dp), finite_u8.ctypes.data_as(c_up),
            int(self.squarem), self.scheme, self.step_min, self.step_max, self.step_factor,
            self.atol, self.rtol, self.max_evaluations,
            float(lower) if np.isfinite(lower) else 0.0,
            float(upper) if np.isfinite(upper) else 0.0,
            int(np.isfinite(lower)), int(np.isfinite(upper)),
            delta_out.ctypes.data_as(c_dp), conv_out.ctypes.data_as(c_up),
            iters_out.ctypes.data_as(c_ip), evals_out.ctypes.data_as(c_ip),
            clip_out.ctypes.data_as(c_up), self._c_work.ctypes.data_as(c_dp),
        )
        return {
            'delta': delta_out, 'converged': conv_out.astype(np.bool_), 'iterations': iters_out,
            'evaluations': evals_out, 'handled': prepared['finite'], 'clipped': clip_out.astype(np.bool_),
        }

    def solve(self, start: Array, prepared: Dict[str, Array],
              parameters: Optional[Tuple[Array, Array, Array]] = None) -> Dict[str, Any]:
        """Solve for delta in all markets with finite mu, starting from stacked ``start`` (T x J).

        Returns stacked ``delta``, per-market ``converged``, ``iterations``, ``evaluations``, ``handled`` (False for
        markets left to pyBLP), and stacked ``clipped`` shares at each market's last evaluation."""
        if _C_KERNEL is not None and options.dtype == np.float64:
            solution = self._solve_c(start, prepared)
        else:
            solution = self._solve_numpy(start, prepared)

        # Rounding in batched sums can leave SQUAREM alternating at the tolerance.
        # Before rejecting a proposal, retry only those sieve markets with the original
        # solver, parameterization, initial delta, bounds and iteration configuration.
        if self.income is not None and parameters is not None and not solution['converged'].all():
            for t in np.flatnonzero(solution['handled'] & ~solution['converged']):
                market = self.markets[self.market_ids[t]].reparameterize(self.parameters, *parameters)
                delta, clipped, stats, errors = market.compute_delta(
                    start[t, :market.J, None].copy(), self.iteration, 'safe_linear', self.shares_bounds
                )
                solution['iterations'][t] += stats.iterations
                solution['evaluations'][t] += stats.evaluations
                if stats.converged and not errors and np.isfinite(delta).all():
                    solution['delta'][t, :market.J] = delta.ravel()
                    solution['clipped'][t, :market.J] = clipped.ravel()
                    solution['converged'][t] = True
        return solution

    def _solve_numpy(self, start: Array, prepared: Dict[str, Array]) -> Dict[str, Any]:
        """Pure-NumPy batched contraction (fallback when the C kernel is not available)."""
        T = self.T
        x = start.copy() if self.uniform_J else np.where(self.product_mask, start, 0.0)
        final = x.copy()
        clipped = np.zeros(self.product_mask.shape, np.bool_)
        evaluations = np.zeros(T, np.int64)
        calls = np.zeros(T, np.int64)
        iterations = np.zeros(T, np.int64)
        failed = np.zeros(T, np.bool_)
        step_min = np.full(T, self.step_min) if self.squarem else None
        step_max = np.full(T, self.step_max) if self.squarem else None
        lower, upper = self.shares_bounds
        clip_lower, clip_upper = np.isfinite(lower), np.isfinite(upper)

        work = self.working_set(prepared, np.flatnonzero(prepared['finite']))

        def contract(index: Array, values: Array) -> Array:
            nonlocal work
            calls[index] += 1
            if 2 * index.size < work['index'].size:
                work = self.working_set(prepared, index)
            if index.size == work['index'].size:
                shares = self.compute_shares(prepared, work, values)
            else:
                positions = np.searchsorted(work['index'], index)
                padded = np.zeros((work['index'].size, values.shape[1]))
                padded[positions] = values
                shares = self.compute_shares(prepared, work, padded)[positions]
            if clip_lower or clip_upper:
                if clip_lower:
                    small = shares < lower
                    if small.any():
                        shares[small] = lower
                else:
                    small = None
                if clip_upper:
                    large = shares > upper
                    if large.any():
                        shares[large] = upper
                else:
                    large = None
                if small is not None and large is not None:
                    clip_mask = small | large
                else:
                    clip_mask = small if small is not None else large
                clipped[index] = clip_mask if self.uniform_J else (clip_mask & self.product_mask[index])
            ls = self.log_shares if index.size == T else self.log_shares[index]
            return values + ls - np.log(shares)

        def terminated(index: Array, values: Array, residual: Array) -> Array:
            tolerance = self.atol + (self.rtol * np.abs(values).max(axis=1) if self.rtol > 0 else 0.0)
            return (evaluations[index] >= self.max_evaluations) | (np.abs(residual).max(axis=1) < tolerance)

        active = np.flatnonzero(prepared['finite'])
        with np.errstate(all='ignore'):
            while active.size > 0:
                is_all = active.size == T
                x0 = x if is_all else x[active]
                x1 = contract(active, x0)
                ok = np.isfinite(x1).all(axis=1)
                if not ok.all():
                    final[active[~ok]] = x0[~ok]
                    failed[active[~ok]] = True
                    active, x0, x1 = active[ok], x0[ok], x1[ok]
                    is_all = False
                if not self.squarem:
                    iterations[active] += 1
                evaluations[active] += 1
                done = terminated(active, x1, x1 - x0)
                if done.any():
                    final[active[done]] = x1[done]
                    active, x0, x1 = active[~done], x0[~done], x1[~done]
                    is_all = False
                if not self.squarem:
                    if is_all:
                        x = x1
                    else:
                        x[active] = x1
                    continue
                if active.size == 0:
                    break

                x2 = contract(active, x1)
                ok = np.isfinite(x2).all(axis=1)
                if not ok.all():
                    final[active[~ok]] = x1[~ok]
                    failed[active[~ok]] = True
                    active, x0, x1, x2 = active[ok], x0[ok], x1[ok], x2[ok]
                    is_all = False
                evaluations[active] += 1
                done = terminated(active, x2, x2 - x1)
                if done.any():
                    final[active[done]] = x2[done]
                    active, x0, x1, x2 = active[~done], x0[~done], x1[~done], x2[~done]
                    is_all = False
                if active.size == 0:
                    break

                r = x1 - x0
                v = (x2 - x1) - r
                if self.scheme == 1:
                    alpha = (r * v).sum(axis=1) / (v * v).sum(axis=1)
                elif self.scheme == 2:
                    alpha = (r * r).sum(axis=1) / (r * v).sum(axis=1)
                else:
                    alpha = -np.sqrt((r * r).sum(axis=1) / (v * v).sum(axis=1))
                smin = step_min if is_all else step_min[active]
                smax = step_max if is_all else step_max[active]
                alpha = -np.maximum(smin, np.minimum(smax, -alpha))
                at_max = -alpha == smax
                if at_max.any():
                    step_max[active[at_max]] *= self.step_factor
                at_min = (-alpha == smin) & (smin < 0)
                if at_min.any():
                    step_min[active[at_min]] *= self.step_factor
                x3 = x0 - 2.0 * alpha[:, None] * r + (alpha * alpha)[:, None] * v
                x4 = contract(active, x3)
                ok = np.isfinite(x4).all(axis=1)
                if not ok.all():
                    final[active[~ok]] = x2[~ok]
                    failed[active[~ok]] = True
                    active, x3, x4 = active[ok], x3[ok], x4[ok]
                    is_all = False
                iterations[active] += 1
                evaluations[active] += 1
                done = terminated(active, x4, x4 - x3)
                if done.any():
                    final[active[done]] = x4[done]
                    active, x4 = active[~done], x4[~done]
                    is_all = False
                if is_all:
                    x = x4
                else:
                    x[active] = x4

        converged = ~failed & (evaluations < self.max_evaluations) & prepared['finite']
        return {
            'delta': final, 'converged': converged, 'iterations': iterations, 'evaluations': calls,
            'handled': prepared['finite'], 'clipped': clipped,
        }

    def precomputed(self, solution: Dict[str, Any]) -> Dict[Hashable, Tuple[Array, Array, SolverStats]]:
        """The solution in the form taken by ProblemMarket.safely_compute_delta's override (markets left to pyBLP are
        omitted)."""
        output = {}
        for t, market_id in enumerate(self.market_ids):
            if solution['handled'][t]:
                Jt = int(self.J[t])
                output[market_id] = (
                    solution['delta'][t, :Jt, None].copy(), solution['clipped'][t, :Jt, None].copy(),
                    SolverStats(bool(solution['converged'][t]), int(solution['iterations'][t]),
                                int(solution['evaluations'][t]))
                )
        return output


# ----------------------------------------------------------------------------------------------------------------------
# batched Bertrand-Nash supply (firm-block + Matrix Determinant Lemma) for BayesianBLP
# ----------------------------------------------------------------------------------------------------------------------

class BatchedSupply(object):
    r"""Precomputed price derivatives and bucketed firm-block evaluator for Bertrand-Nash markups :math:`\eta` and the
    supply log Jacobian :math:`\sum_t \log|\det(I - \partial\eta_t/\partial p_t|_{\xi})|`.

    For standard firm-partition ownership (no cross-ownership) and no nesting, :math:`\Delta` is block-diagonal by firm
    and :math:`\Delta + M - \partial s/\partial p = B + U V'` where :math:`B` is block-diagonal by firm and
    :math:`U, V \in \mathbb{R}^{J \times I}` share the right factor :math:`V = W u`. When :math:`I < J`, the Matrix
    Determinant Lemma gives :math:`\det(B + U V') = \det(B)\det(I_I + V' B^{-1} U)` without forming any dense
    :math:`J \times J` matrix. When :math:`I \ge J`, it forms :math:`U V'` in a single matrix product and adds the
    firm blocks :math:`B_f`.
    """

    def __init__(self, batched: BatchedContraction, problem: Any) -> None:
        self.batched = batched
        self.T = batched.T
        self.J_max = batched.product_mask.shape[1]
        self.I_max = batched.agent_mask.shape[1]
        self.K1 = problem.K1
        self.K2 = batched.K2
        self.X1_p1 = np.zeros((self.T, self.J_max, self.K1))
        self.X1_p2 = np.zeros((self.T, self.J_max, self.K1))
        self.X2_p1 = np.zeros((self.T, self.J_max, self.K2))
        self.X2_p2 = np.zeros((self.T, self.J_max, self.K2))
        self.prices = np.zeros((self.T, self.J_max))
        self.shares = np.zeros((self.T, self.J_max))
        self.use_sylvester = batched.I < batched.J
        self.any_sylvester = bool(np.any(self.use_sylvester))
        self.sylv_markets = np.flatnonzero(self.use_sylvester)
        self.dense_markets = [k for k in range(self.T) if not self.use_sylvester[k]]
        self.eye_I = np.eye(self.I_max)

        raw_buckets: Dict[Tuple[int, bool], List[Tuple[int, Array]]] = {}
        for k, t in enumerate(batched.market_ids):
            market = batched.markets[t]
            Jt = market.J
            self.X1_p1[k, :Jt] = market.compute_X1_derivatives('prices', order=1)
            self.X1_p2[k, :Jt] = market.compute_X1_derivatives('prices', order=2)
            self.X2_p1[k, :Jt] = market.compute_X2_derivatives('prices', order=1)
            self.X2_p2[k, :Jt] = market.compute_X2_derivatives('prices', order=2)
            self.prices[k, :Jt] = market.products.prices.ravel()
            self.shares[k, :Jt] = market.products.shares.ravel()
            firm_ids = market.products.firm_ids.ravel()
            _, inverse = np.unique(firm_ids, return_inverse=True)
            sylv = bool(self.use_sylvester[k])
            for f in range(int(inverse.max()) + 1):
                idx = np.flatnonzero(inverse == f)
                jf = idx.size
                if jf == 1:
                    bsize = 1
                else:
                    bsize = 1 << (jf - 1).bit_length()
                    if bsize < 4:
                        bsize = 4
                raw_buckets.setdefault((bsize, sylv), []).append((k, idx))

        self.has_X1_p1 = bool(np.any(self.X1_p1))
        self.has_X1_p2 = bool(np.any(self.X1_p2))
        self.has_X2_p1 = bool(np.any(self.X2_p1))
        self.has_X2_p2 = bool(np.any(self.X2_p2))
        self.has_b = self.has_X1_p2 or self.has_X2_p2 or batched.income is not None
        self.active_X2_p1 = np.flatnonzero(np.any(self.X2_p1, axis=(0, 1)))
        self.active_X2_p2 = np.flatnonzero(np.any(self.X2_p2, axis=(0, 1)))

        self.buckets: List[Dict[str, Any]] = []
        for (_, sylv), items in sorted(raw_buckets.items()):
            nb = len(items)
            jf_max = max(idx.size for _, idx in items)
            bm = np.array([k for k, _ in items], np.int64)
            bmask = np.zeros((nb, jf_max), np.bool_)
            bflat = np.zeros((nb, jf_max), np.int64)
            bshares = np.zeros((nb, jf_max))
            bpad = np.zeros((nb, jf_max, jf_max))
            for b, (k, idx) in enumerate(items):
                jf = idx.size
                bmask[b, :jf] = True
                bflat[b, :jf] = k * self.J_max + idx
                bshares[b, :jf] = self.shares[k, idx]
                for j in range(jf, jf_max):
                    bpad[b, j, j] = 1.0
            vpos = np.flatnonzero(bmask)
            vflat = bflat.ravel()[vpos]
            self.buckets.append({
                'jf_max': jf_max, 'sylv': sylv, 'bm': bm, 'mask': bmask, 'flat': bflat, 'shares': bshares,
                'pad': bpad, 'weights': batched.weights[bm], 'vpos': vpos, 'vflat': vflat, 'items': items,
                'diag_idx': np.arange(jf_max), 'all_full': bool(bmask.all()),
            })

    @classmethod
    def create(cls, batched: Optional[BatchedContraction], problem: Any, parameters: Any, theta: Array, delta: Array,
               reference: Callable) -> Optional['BatchedSupply']:
        """Build and verify a batched supply evaluator, or return None if unsupported (e.g., custom ownership)."""
        if batched is None or problem.K3 == 0 or problem.H > 0 or problem.epsilon_scale != 1:
            return None
        if problem.products.ownership.size > 0 or problem.products.firm_ids.size == 0:
            return None
        supply = cls(batched, problem)
        sigma, pi, rho, _, beta, _ = parameters.expand(theta)
        with np.errstate(all='ignore'):
            mu, coeffs = batched.compute_mu_and_coefficients(sigma, pi)
            prepared = batched.prepare(mu)
            delta_stacked = batched.stack(delta)
            probs = batched.compute_probabilities(prepared, delta_stacked)
            eta_fast, lj_fast = supply.evaluate(coeffs, beta, probs, pi)
            if eta_fast is None or not np.isfinite(lj_fast):
                return None
            eta_ref = np.zeros_like(delta_stacked)
            lj_ref = 0.0
            for k, t in enumerate(batched.market_ids):
                Jt, It = int(batched.J[k]), int(batched.I[k])
                market = batched.markets[t].reparameterize(parameters, sigma, pi, rho, beta)
                eta_t, lj_t = reference(market, probs[k, :Jt, :It], None)
                eta_ref[k, :Jt] = eta_t.ravel()
                lj_ref += lj_t
        ok = (
            np.allclose(eta_fast[batched.product_mask], eta_ref[batched.product_mask], rtol=1e-10, atol=1e-10)
            and np.isclose(lj_fast, lj_ref, rtol=1e-10, atol=1e-10)
        )
        return supply if ok else None

    def evaluate(self, coefficients: Array, beta: Array, probabilities: Array,
                 pi: Optional[Array] = None) -> Tuple[Optional[Array], float]:
        """A singular intermediate block need not imply a singular full Jacobian. Defer to the dense evaluator."""
        try:
            eta, logdet = self._evaluate(coefficients, beta, probabilities, pi)
        except np.linalg.LinAlgError:
            return None, -np.inf
        if eta is None or not np.isfinite(eta).all():
            return None, -np.inf
        return eta, logdet

    def _evaluate(self, coefficients, beta, probabilities, pi):
        beta_clean = np.nan_to_num(beta).ravel()
        T, J, I = self.T, self.J_max, self.I_max
        a = np.zeros((T, J, I))
        if self.has_X1_p1:
            a += (self.X1_p1 @ beta_clean)[:, :, None]
        if self.active_X2_p1.size == 1:
            c = self.active_X2_p1[0]
            a += self.X2_p1[:, :, c:c + 1] * coefficients[:, c:c + 1, :]
        elif self.has_X2_p1:
            a += np.matmul(self.X2_p1, coefficients)

        if self.has_b:
            b = np.zeros((T, J, I))
            if self.has_X1_p2:
                b += (self.X1_p2 @ beta_clean)[:, :, None]
            if self.active_X2_p2.size == 1:
                c = self.active_X2_p2[0]
                b += self.X2_p2[:, :, c:c + 1] * coefficients[:, c:c + 1, :]
            elif self.has_X2_p2:
                b += np.matmul(self.X2_p2, coefficients)
            if self.batched.income is not None:
                first, second = self.batched.income.derivatives(pi[0, 1:])
                a += first
                b += second
            b_2d = b.reshape(T * J, I)
        else:
            b_2d = None

        probs_2d = probabilities.reshape(T * J, I)
        a_2d = a.reshape(T * J, I)
        eta_flat = np.zeros(T * J)
        total_lj = 0.0

        if self.any_sylvester:
            inner = np.broadcast_to(self.eye_I, (T, I, I)).copy()
        if self.dense_markets:
            U_flat = np.zeros((T * J, I))
            V_flat = np.zeros((T * J, I))
            dense_B_entries: Dict[int, List[Tuple[Array, Any]]] = {k: [] for k in self.dense_markets}

        for bk in self.buckets:
            jf = bk['jf_max']
            w = bk['weights']
            if jf == 1:
                flat1 = bk['flat'][:, 0]
                P1 = probs_2d[flat1]
                a1 = a_2d[flat1]
                u1 = a1 * P1
                wu1 = u1 * w
                lam1 = (u1 * w).sum(axis=1)
                d00 = (wu1 * P1).sum(axis=1) - lam1
                if np.any(d00 == 0.0):
                    return None, -np.inf
                eta1 = bk['shares'][:, 0] / d00
                eta_flat[flat1] = eta1
                total_lj -= float(np.log(np.abs(d00)).sum())
                A1 = eta1[:, None] * P1
                a2_b = a1 * a1 + b_2d[flat1] if b_2d is not None else a1 * a1
                diag_M = (P1 * (eta1[:, None] - A1) * a2_b * w).sum(axis=1)
                b00 = d00 + (u1 * wu1).sum(axis=1) * eta1 - (diag_M + lam1)
                U1 = u1 * (eta1[:, None] - 2.0 * A1) + P1
                if bk['sylv']:
                    if np.any(b00 == 0.0):
                        return None, -np.inf
                    total_lj += float(np.log(np.abs(b00)).sum())
                    VY = wu1[:, :, None] * (U1 / b00[:, None])[:, None, :]
                    np.add.at(inner, bk['bm'], VY)
                else:
                    U_flat[flat1] = U1
                    V_flat[flat1] = wu1
                    for bi, (k, idx) in enumerate(bk['items']):
                        dense_B_entries[k].append((idx, b00[bi]))
                continue

            P_b = probs_2d[bk['flat']]
            a_b = a_2d[bk['flat']]
            b_b = b_2d[bk['flat']] if b_2d is not None else None
            if not bk['all_full']:
                m3 = bk['mask'][:, :, None]
                P_b = P_b * m3
                a_b = a_b * m3
                if b_b is not None:
                    b_b = b_b * m3
            u_b = a_b * P_b
            wu_b = u_b * w[:, None, :]
            lam_b = np.matmul(u_b, w[:, :, None])[..., 0]
            Delta_b = np.matmul(wu_b, P_b.transpose(0, 2, 1))
            didx = bk['diag_idx']
            Delta_b[:, didx, didx] -= lam_b
            if not bk['all_full']:
                Delta_b += bk['pad']

            eta_b = np.linalg.solve(Delta_b, bk['shares'][..., None])[..., 0]
            sign_d, ld_d = np.linalg.slogdet(Delta_b)
            if np.any(sign_d == 0):
                return None, -np.inf
            total_lj -= float(ld_d.sum())
            eta_flat[bk['vflat']] = eta_b.ravel()[bk['vpos']]

            A_b = np.matmul(eta_b[:, None, :], P_b)[:, 0, :]
            a2_b = a_b * a_b + b_b if b_b is not None else a_b * a_b
            diag_M = np.matmul(P_b * (eta_b[:, :, None] - A_b[:, None, :]) * a2_b, w[:, :, None])[..., 0]
            B_b = Delta_b + np.matmul(u_b, wu_b.transpose(0, 2, 1)) * eta_b[:, None, :]
            B_b[:, didx, didx] -= (diag_M + lam_b)
            U_b = u_b * (eta_b[:, :, None] - 2.0 * A_b[:, None, :]) + P_b

            if bk['sylv']:
                sign_B, ld_B = np.linalg.slogdet(B_b)
                if np.any(sign_B == 0):
                    return None, -np.inf
                total_lj += float(ld_B.sum())
                Y_b = np.linalg.solve(B_b, U_b)
                VY_b = np.matmul(wu_b.transpose(0, 2, 1), Y_b)
                np.add.at(inner, bk['bm'], VY_b)
            else:
                U_flat[bk['vflat']] = U_b.reshape(-1, I)[bk['vpos']]
                V_flat[bk['vflat']] = wu_b.reshape(-1, I)[bk['vpos']]
                for bi, (k, idx) in enumerate(bk['items']):
                    dense_B_entries[k].append((idx, B_b[bi, :idx.size, :idx.size]))

        if self.any_sylvester:
            sign_in, ld_in = np.linalg.slogdet(inner[self.sylv_markets])
            if np.any(sign_in == 0):
                return None, -np.inf
            total_lj += float(ld_in.sum())

        if self.dense_markets:
            U_3d = U_flat.reshape(T, J, I)
            V_3d = V_flat.reshape(T, J, I)
            for k in self.dense_markets:
                Jk, Ik = int(self.batched.J[k]), int(self.batched.I[k])
                C = U_3d[k, :Jk, :Ik] @ V_3d[k, :Jk, :Ik].T
                for idx, val in dense_B_entries[k]:
                    if idx.size == 1:
                        C[idx[0], idx[0]] += val
                    else:
                        C[np.ix_(idx, idx)] += val
                sign_c, ld_c = np.linalg.slogdet(C)
                if sign_c == 0:
                    return None, -np.inf
                total_lj += float(ld_c)

        return eta_flat.reshape(T, J), total_lj


# markets with at most this many product-agent pairs (median across markets) are batched by default: contractions are
#   about 8 times faster batched in Nevo (24 x 20) and about 1.3 times in the BLP example (up to 150 x 200); much larger
#   markets are dominated by matrix products, where batching gains little and padding costs memory
AUTO_LIMIT = 50000


def build_templates(problem: Any, parameters: Any, theta: Array) -> Dict[Hashable, ProblemMarket]:
    """Markets built once, for Market.reparameterize (with static ownership matrices pre-populated)."""
    sigma, pi, rho, *_ = parameters.expand(theta)
    templates = {t: ProblemMarket(problem, t, parameters, sigma, pi, rho) for t in problem.unique_market_ids}
    if problem.K3 > 0:
        for market in templates.values():
            market.get_ownership_matrix()
    return templates


def make_batched(problem: Any, parameters: Any, iteration: Optional[Iteration], fp_type: str,
                 shares_bounds: Tuple[float, float], sigma: Array, pi: Array, rho: Array,
                 batched: Optional[bool]) -> Tuple[Optional[BatchedContraction], str]:
    """The batched solver to use (or None) and a one-line description of the choice. ``batched`` is True (use it if
    supported), False (never), or None (use it if supported and markets are small)."""
    if problem._dynamics is not None:
        return None, "panel-by-panel dynamic inversion"
    if hasattr(problem, '_income_sieve_markets') and not options.unified_fast_paths:
        return None, "market by market with product-specific income sieve"
    if batched is False:
        return None, "market by market (batched=False)"
    sizes = np.array([
        problem._product_market_indices[t].size * problem._agent_market_indices[t].size
        for t in problem.unique_market_ids
    ])
    if batched is None and np.median(sizes) > AUTO_LIMIT:
        return None, f"market by market (median J x I = {np.median(sizes):.0f} > {AUTO_LIMIT}; batched=True forces it)"
    solver = BatchedContraction.create(problem, parameters, iteration, fp_type, shares_bounds, sigma, pi, rho)
    if solver is None:
        return None, "market by market (unsupported configuration, memory limit or failed utility verification)"
    backend = "C kernel" if (_C_KERNEL is not None and options.dtype == np.float64) else "NumPy"
    kind = "SQUAREM" if solver.squarem else "simple"
    return solver, (
        f"all {solver.T} markets at once (batched {kind}, {backend}, padded to {solver.J.max()} x {solver.I.max()})"
    )
