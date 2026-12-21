"""Full-likelihood Bayesian BLP with household income, DAT buyer-income likelihood,
EU CO2 regulatory cost shift, and exact Student-t scale-mixture weighted-GLS FE integration.

The structural demand and pricing likelihood is implemented by BayesianBLP.
"""
import pickle
import time
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
import scipy.linalg
import scipy.special
import scipy.stats

from .bayes import (
    _adaptive_metropolis, _cholesky, _default_target_acceptance, _gaussian_surrogate,
    _regularize, _RunningCovariance, Flat, Normal, Prior,
)
from .bayes_blp import (
    BayesianBLP, BayesianBLPResults, _cholesky_2x2, _covariance_summary, _inverse_2x2, _invwishart_2x2,
    _log_det_shares_by_delta, _markups_and_log_jacobian, _two_way_reference_levels,
)
from . import exceptions
from .markets.dynamic_likelihood import invert_panels
from .economies.problem import Problem

from .data import DAT_BUYER_INCOME

DAT_VAR_FLOOR: float = 1e-6


class WeightedTwoWayFE:
    """Exact weighted two-way fixed-effects projector M_w and conditional FE sampler
    for product + year fixed effects via exact (T-1) x (T-1) Schur complement of F' W F.

    Because the product-FE block D_p is P x P diagonal (P = 1,220) and the year-FE block
    (dropping base year 0) is only (T-1) x (T-1) (13 x 13), exact weighted GLS absorption
    and exact multivariate normal FE sampling cost < 0.3 ms per sweep with zero iterative
    approximation error.
    """

    def __init__(self, prod_codes: np.ndarray, year_codes: np.ndarray, expected_rank: Optional[int] = None) -> None:
        self.prod = np.unique(np.asarray(prod_codes).ravel(), return_inverse=True)[1].ravel()
        self.year = np.unique(np.asarray(year_codes).ravel(), return_inverse=True)[1].ravel()
        self.N = self.prod.size
        if not self.N or self.year.size != self.N:
            raise ValueError("Both fixed-effect code vectors must have the same positive length.")
        self.P = int(self.prod.max()) + 1
        self.T = int(self.year.max()) + 1
        reference = _two_way_reference_levels(self.prod, self.year)
        included = np.ones(self.T, bool)
        included[reference] = False
        self.Tm1 = int(included.sum())
        prod_counts = np.bincount(self.prod, minlength=self.P)
        self.singleton_mask = (prod_counts[self.prod] == 1)
        self.n_singletons = int(self.singleton_mask.sum())
        self.rank = self.P + self.Tm1
        if expected_rank is not None and expected_rank not in (self.rank, self.rank - self.n_singletons):
            raise ValueError(
                f"WeightedTwoWayFE expects rank {self.rank} (or non-singleton rank {self.rank - self.n_singletons}), "
                f"got expected_rank={expected_rank}."
            )
        self._nz_year_mask = included[self.year]
        self._nz_prod = self.prod[self._nz_year_mask]
        self._nz_ym1 = (np.cumsum(included) - 1)[self.year[self._nz_year_mask]]
        self._w: Optional[np.ndarray] = None
        self._dp: Optional[np.ndarray] = None
        self._B: Optional[np.ndarray] = None
        self._Sy_chol: Optional[Tuple[np.ndarray, bool]] = None
        self.update_weights(np.ones(self.N, np.float64))
        self._unit_logdet = self._logdet

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if '_unit_logdet' not in state:
            self.__init__(state['prod'], state['year'])
            self.update_weights(state['_w'])

    def update_weights(self, w: np.ndarray) -> None:
        w = np.asarray(w, np.float64).ravel()
        if w.size != self.N or not np.isfinite(w).all() or np.any(w <= 0):
            raise ValueError("Supply one finite positive weight per observation.")
        dp = np.bincount(self.prod, weights=w, minlength=self.P)
        dy = np.bincount(self._nz_ym1, weights=w[self._nz_year_mask], minlength=self.Tm1)
        B = np.zeros((self.P, self.Tm1), np.float64)
        np.add.at(B, (self._nz_prod, self._nz_ym1), w[self._nz_year_mask])
        inv_dp_B = B / dp[:, None]
        Sy = np.diag(dy) - B.T @ inv_dp_B
        Sy = 0.5 * (Sy + Sy.T)
        self._w = w
        self._dp = dp
        self._B = B
        self._Sy_chol = scipy.linalg.cho_factor(Sy, lower=True, check_finite=False)
        self._logdet = np.log(dp).sum() + 2 * np.log(np.diag(self._Sy_chol[0])).sum()

    def _solve_coeffs(self, M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Solve (F' W F) [mu; tau] = F' W M for any N x K matrix M."""
        assert self._w is not None and self._dp is not None and self._B is not None and self._Sy_chol is not None
        M2 = np.atleast_2d(M)
        if M.ndim == 1:
            M2 = M[:, None]
        K = M2.shape[1]
        WM = self._w[:, None] * M2
        rp = np.zeros((self.P, K), np.float64)
        np.add.at(rp, self.prod, WM)
        ry = np.zeros((self.Tm1, K), np.float64)
        np.add.at(ry, self._nz_ym1, WM[self._nz_year_mask])
        rhs_y = ry - self._B.T @ (rp / self._dp[:, None])
        tau = scipy.linalg.cho_solve(self._Sy_chol, rhs_y, check_finite=False)
        mu = (rp - self._B @ tau) / self._dp[:, None]
        return mu, tau

    def absorb(self, M: np.ndarray) -> np.ndarray:
        """Return M_w @ M = M - F (F' W F)^{-1} F' W M."""
        is_1d = (M.ndim == 1)
        M2 = M[:, None] if is_1d else np.asarray(M, np.float64)
        mu, tau = self._solve_coeffs(M2)
        out = M2 - mu[self.prod]
        out[self._nz_year_mask] -= tau[self._nz_ym1]
        return out[:, 0] if is_1d else out

    def sample_residuals(self, R_raw: np.ndarray, covariance: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Given N x 2 raw residuals R_raw = Y - X B (possibly already unweighted-FE absorbed),
        draw exact flat-prior FEs A ~ N(A_hat_w, Sigma kron (F' W F)^{-1}) and return exact
        N x 2 full observation residuals E = R_raw - F A."""
        assert self._dp is not None and self._B is not None and self._Sy_chol is not None
        mu_hat, tau_hat = self._solve_coeffs(R_raw)  # (P, 2), (Tm1, 2)
        L_sig = _cholesky_2x2(covariance)
        if L_sig is None:
            L_sig = np.linalg.cholesky(covariance + 1e-12 * np.eye(2))
        Zp = rng.standard_normal((self.P, 2)) @ L_sig.T
        Zy = rng.standard_normal((self.Tm1, 2)) @ L_sig.T
        # Exact block-LDL Cholesky sample: Cov([d_mu; d_tau]) = (F' W F)^{-1} kron Sigma
        L_y = np.tril(self._Sy_chol[0])
        d_tau = scipy.linalg.solve_triangular(L_y.T, Zy, lower=False, check_finite=False)
        d_mu = Zp / np.sqrt(self._dp[:, None]) - (self._B @ d_tau) / self._dp[:, None]
        mu = mu_hat + d_mu
        tau = tau_hat + d_tau
        E = R_raw - mu[self.prod]
        E[self._nz_year_mask] -= tau[self._nz_ym1]
        return E


class IncomeLikelihoodBLP(BayesianBLP):
    """Full-likelihood BayesianBLP extended with:
      1. Locked EU fleet-CO2 regulatory marginal-cost shift (lambda = 20 EUR/g).
      2. DAT buyer-income normal log-likelihood term (2020-2025, N = 1,000 / 500 / 2,000).
      3. Optional exact Student-t scale-mixture errors (w_jt ~ Gamma(nu/2, nu/2),
         nu ~ Gamma(nu_prior_shape, nu_prior_rate)) with exact weighted-GLS FE integration.
      4. Exact log-likelihood decomposition (Table tab:lldecomp) and residual diagnostics.
    """

    def __init__(
            self,
            problem: Problem,
            *args: Any,
            shift_co2: Optional[np.ndarray] = None,
            agent_income_k: Optional[np.ndarray] = None,
            dat_targets: Optional[Mapping[int, float]] = None,
            dat_n: int = 1000,
            use_dat: bool = True,
            student_t: bool = False,
            nu_prior: Tuple[float, float] = (2.0, 0.1),  # Gamma(shape=2, rate=0.1), mean=20
            nu_bounds: Tuple[float, float] = (2.05, 200.0),
            nu_start: float = 8.0,
            product_ids: Optional[np.ndarray] = None,
            years: Optional[np.ndarray] = None,
            checkpoint_dir: Optional[Any] = None,
            chunk_size: int = 250,
            **kwargs: Any) -> None:
        self._shift_co2 = None if shift_co2 is None else np.asarray(shift_co2, np.float64).reshape(-1, 1)
        self._shift_co2_stacked = None
        self.use_dat = bool(use_dat)
        self.dat_n = int(dat_n)
        self.dat_targets = dict(DAT_BUYER_INCOME) if dat_targets is None else dict(dat_targets)
        self._agent_income_k = None if agent_income_k is None else np.asarray(agent_income_k, np.float64).ravel()
        self.student_t = bool(student_t)
        self.nu_prior = (float(nu_prior[0]), float(nu_prior[1]))
        self.nu_bounds = (float(nu_bounds[0]), float(nu_bounds[1]))
        self.nu_start = float(nu_start)
        self._prod_ids_raw = product_ids
        self._years_raw = years
        self.checkpoint_dir = None if checkpoint_dir is None else Path(checkpoint_dir)
        self.chunk_size = int(chunk_size)
        self._dat_y_by_k: Optional[Dict[int, Tuple[int, np.ndarray, float]]] = None
        self._fe_projector: Optional[WeightedTwoWayFE] = None

        super().__init__(problem, *args, **kwargs)

        if self.fixed_effects_rank and (self.student_t or (product_ids is not None and years is not None)):
            # Use the partitions actually absorbed by the problem. Keep the smaller dimension in the Schur system.
            ids = self.problem.products.demand_ids
            if ids.shape[1] > 2:
                if self.student_t:
                    raise NotImplementedError("Student-t sampling supports up to two absorbed fixed-effect dimensions.")
            else:
                levels = sorted(ids.T, key=lambda x: np.unique(x).size, reverse=True)
                second = levels[1] if len(levels) == 2 else np.zeros(self.problem.N, int)
                self._fe_projector = WeightedTwoWayFE(levels[0], second, self.fixed_effects_rank)

    def _build_dat_lookup(self) -> None:
        if (self._agent_income_k is None or self._agent_income_k.size != self.problem.agents.size or
                not np.isfinite(self._agent_income_k).all() or self.dat_n <= 0):
            raise ValueError("Provide finite agent_income_k for every agent and positive dat_n when use_dat=True.")
        years = None if self._years_raw is None else np.asarray(self._years_raw).ravel()
        if years is not None and years.size != self.problem.N:
            raise ValueError("years must be aligned with product rows.")
        self._dat_y_by_k = {}
        for k, mid in enumerate(self.problem.unique_market_ids):
            if years is None:
                yr = int(str(mid).split('_')[-1])
            else:
                market_years = years[self.problem._product_market_indices[mid]]
                if np.any(market_years != market_years[0]):
                    raise ValueError("years must be constant within each market.")
                yr = int(market_years[0])
            if yr in self.dat_targets:
                income = self._agent_income_k[self.problem._agent_market_indices[mid]]
                self._dat_y_by_k[k] = (yr, income, float(self.dat_targets[yr]))

    def _get_shift_stacked(self) -> Optional[np.ndarray]:
        if self._shift_co2 is None:
            return None
        if self._shift_co2_stacked is None and self._batched is not None and self._batched_supply is not None:
            b = self._batched
            sh = np.zeros_like(self._batched_supply.prices)
            sh[b.product_mask] = self._shift_co2[b.rows, 0]
            self._shift_co2_stacked = sh
        return self._shift_co2_stacked

    def compute_dat_from_probabilities(self, probabilities: np.ndarray) -> Tuple[float, Dict[int, Tuple[float, float]]]:
        """Compute exact DAT normal log-likelihood and per-year (mean, sd) buyer income
        directly from batched choice probabilities (T x J_max x I_max)."""
        if not self.use_dat:
            return 0., {}
        mass = {}
        for k in self._dat_y_by_k:
            mid = self.problem.unique_market_ids[k]
            J = self.problem._product_market_indices[mid].size
            I = self.problem._agent_market_indices[mid].size
            mass[mid] = self._static_buyer_mass(mid, probabilities[k, :J, :I])
        return self._dat_from_mass(mass)

    def _static_buyer_mass(self, mid, probabilities):
        rows = self.problem._product_market_indices[mid]
        sizes = self.problem.products.market_sizes
        size = sizes[rows[0], 0] if sizes.size else 1.
        weights = self.problem.agents.weights[self.problem._agent_market_indices[mid], 0]
        return size * weights * probabilities.sum(axis=0)

    def _dat_from_mass(self, mass):
        """Pool the buyer distribution across markets before applying each annual survey observation."""
        by_year = {}
        for k, (year, incomes, target) in self._dat_y_by_k.items():
            weights = mass[self.problem.unique_market_ids[k]]
            by_year.setdefault(year, []).append((incomes, weights))
        ll, summaries = 0., {}
        for year, pieces in by_year.items():
            y, w = (np.concatenate(v) for v in zip(*pieces))
            if w.sum() <= 1e-300:
                return -np.inf, {}
            w = w / w.sum()
            mean = float(w @ y)
            variance = max(float(w @ ((y - mean) ** 2)), DAT_VAR_FLOOR)
            se2 = variance / self.dat_n
            ll -= .5 * ((self.dat_targets[year] - mean) ** 2 / se2 + np.log(se2))
            summaries[year] = (mean, np.sqrt(variance))
        return float(ll), summaries

    def _evaluate_theta(self, theta: np.ndarray, start_delta: np.ndarray) -> Optional[Dict[str, Any]]:
        """Evaluate delta, Jacobians (demand, supply pass-through, log-cost), DAT log-likelihood,
        and both unweighted stats and raw (unweighted-absorbed) y1, y2 vectors."""
        problem, parameters = self.problem, self._parameters
        sigma, pi, rho, _, beta, gamma = parameters.expand(theta)
        delta = np.empty((problem.N, 1), np.float64)
        tilde_costs = np.empty((problem.N, 1), np.float64)
        dem_jac = 0.0
        sup_pt_jac = 0.0
        logcost_jac = 0.0
        lower, upper = self._costs_bounds
        probabilities_batched = None
        buyer_mass = {}
        if self.use_dat and self._dat_y_by_k is None:
            self._build_dat_lookup()

        try:
            with np.errstate(all='ignore'):
                batched = self._batched
                supply_done = False
                market_probabilities = []
                if problem._dynamics is not None:
                    inversion = invert_panels(problem, sigma, pi, beta, start_delta, self._iteration,
                                              self._shares_bounds, buyers=self.use_dat)
                    if inversion is None:
                        return None
                    delta, dem_jac, _, sup_pt_jac, buyer_mass = inversion
                    if self.supply:
                        costs = inversion.costs
                        if self._shift_co2 is not None:
                            costs = costs - self._shift_co2
                        if np.any(costs < lower) or np.any(costs > upper):
                            return None
                        if problem.costs_type == 'log':
                            if np.any(costs <= 0):
                                return None
                            tilde_costs = np.log(costs)
                            logcost_jac -= float(tilde_costs.sum())
                        else:
                            tilde_costs = costs
                        supply_done = True
                elif batched is not None:
                    mu, coefficients = batched.compute_mu_and_coefficients(sigma, pi)
                    prepared = batched.prepare(mu)
                    solution = batched.solve(batched.stack(start_delta), prepared, (sigma, pi, rho))
                    if not (solution['handled'].all() and solution['converged'].all()):
                        return None
                    probabilities_batched = batched.compute_probabilities(prepared, solution['delta'])
                    logdets = batched.log_det_shares_by_delta(probabilities_batched)
                    if not np.isfinite(logdets).all():
                        return None
                    dem_jac = -float(logdets.sum())
                    delta = batched.unstack(solution['delta'])
                    if not np.isfinite(delta).all():
                        return None
                    if self.supply:
                        batched_supply = self._batched_supply
                        if batched_supply is not None:
                            eta_stacked, s_jac = batched_supply.evaluate(coefficients, beta, probabilities_batched, pi)
                            if eta_stacked is not None and np.isfinite(s_jac):
                                sh = self._get_shift_stacked()
                                costs_stacked = batched_supply.prices - eta_stacked
                                if sh is not None:
                                    costs_stacked = costs_stacked - sh
                                valid_costs = costs_stacked[batched.product_mask]
                                if not np.isfinite(valid_costs).all():
                                    return None
                                if np.any(valid_costs < lower) or np.any(valid_costs > upper):
                                    return None
                                if problem.costs_type == 'log':
                                    if np.any(valid_costs <= 0):
                                        return None
                                    log_valid = np.log(valid_costs)
                                    logcost_jac = -float(log_valid.sum())
                                    tilde_costs[batched.rows, 0] = log_valid
                                else:
                                    tilde_costs[batched.rows, 0] = valid_costs
                                sup_pt_jac = float(s_jac)
                                supply_done = True
                        if not supply_done:
                            for k, t in enumerate(batched.market_ids):
                                Jt, It = int(batched.J[k]), int(batched.I[k])
                                market_probabilities.append(
                                    (t, problem._product_market_indices[t], probabilities_batched[k, :Jt, :It], None)
                                )
                else:
                    for t in problem.unique_market_ids:
                        indices = problem._product_market_indices[t]
                        market = self._templates[t].reparameterize(parameters, sigma, pi, rho, beta)
                        delta_t, _, stats, errors = market.safely_compute_delta(
                            start_delta[indices], self._iteration, self._fp_type, self._shares_bounds
                        )
                        if errors or not stats.converged or not np.isfinite(delta_t).all():
                            return None
                        probabilities_t, conditionals_t = market.compute_probabilities(delta_t)
                        sign, logdet = _log_det_shares_by_delta(market, probabilities_t, conditionals_t)
                        if sign <= 0 or not np.isfinite(logdet):
                            return None
                        dem_jac -= float(logdet)
                        delta[indices] = delta_t
                        if self.use_dat:
                            buyer_mass[t] = self._static_buyer_mass(t, probabilities_t)
                        if self.supply:
                            market_probabilities.append((t, indices, probabilities_t, conditionals_t))

                if self.supply and not supply_done:
                    for t, indices, probabilities_t, conditionals_t in market_probabilities:
                        market = self._templates[t].reparameterize(parameters, sigma, pi, rho, beta)
                        eta, s_jac = _markups_and_log_jacobian(market, probabilities_t, conditionals_t)
                        costs = market.products.prices - eta
                        if self._shift_co2 is not None:
                            costs = costs - self._shift_co2[indices]
                        if not np.isfinite(s_jac) or not np.isfinite(costs).all():
                            return None
                        if np.any(costs < lower) or np.any(costs > upper):
                            return None
                        if problem.costs_type == 'log':
                            if np.any(costs <= 0):
                                return None
                            log_c = np.log(costs)
                            tilde_costs[indices] = log_c
                            logcost_jac -= float(log_c.sum())
                        else:
                            tilde_costs[indices] = costs
                        sup_pt_jac += float(s_jac)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError, ZeroDivisionError,
                exceptions.DeltaConvergenceError, exceptions.BellmanConvergenceError, exceptions.DynamicPriceDerivativesError):
            return None

        log_jacobian = self._constant_log_jacobian + dem_jac + sup_pt_jac + logcost_jac
        if not np.isfinite(log_jacobian):
            return None

        # DAT buyer-income log-likelihood
        dat_ll, dat_by_yr = 0., {}
        if self.use_dat:
            if probabilities_batched is None:
                dat_ll, dat_by_yr = self._dat_from_mass(buyer_mass)
            else:
                dat_ll, dat_by_yr = self.compute_dat_from_probabilities(probabilities_batched)
        if not np.isfinite(dat_ll):
            return None

        y1 = delta.copy()
        if self._X1_theta is not None:
            y1 -= self._X1_theta @ np.c_[beta[self._theta_beta_index.reshape(beta.shape)]]
        y1 = self._absorb_matrix(y1).ravel()
        if self.supply:
            y2 = tilde_costs.copy()
            if self._X3_theta is not None:
                y2 -= self._X3_theta @ np.c_[gamma[self._theta_gamma_index.reshape(gamma.shape)]]
            y2 = self._absorb_matrix(y2).ravel()
        else:
            y2 = self._y_second
        if not (np.isfinite(y1).all() and np.isfinite(y2).all()):
            return None

        Xd, Xs = self._X_demand, self._X_second
        stats = {
            'Xd_y1': Xd.T @ y1, 'Xd_y2': Xd.T @ y2, 'Xs_y1': Xs.T @ y1, 'Xs_y2': Xs.T @ y2,
            'y11': float(y1 @ y1), 'y12': float(y1 @ y2), 'y22': float(y2 @ y2),
        }
        return {
            'delta': delta,
            'log_jacobian': float(log_jacobian),
            'dem_jac': float(dem_jac),
            'sup_pt_jac': float(sup_pt_jac),
            'logcost_jac': float(logcost_jac),
            'dat_ll': float(dat_ll),
            'dat_by_yr': dat_by_yr,
            'y1': y1,
            'y2': y2,
            'stats': stats,
        }

    # --- Weighted-GLS collapsed likelihood for Student-t scale mixture ----------------

    def _profile(self, evaluation, iterations=100):
        """Gaussian profile (the unit-weight reference for Student-t errors), including the survey observation."""
        value, covariance, linear = super()._profile(evaluation, iterations)
        return value + evaluation['dat_ll'], covariance, linear

    def _weighted_context(self, w: np.ndarray) -> Dict[str, Any]:
        """Precompute weighted-FE projected regressors and cross-products for fixed weights w."""
        Xd_w, Xs_w = self._X_demand, self._X_second
        # The bivariate normal contributes |W|. Integrating out both sets of flat-prior
        # FE coefficients contributes |F' W F|^-1, relative to the unit-weight normalization.
        log_weight_factor = np.log(w).sum()
        if self._fe_projector is not None:
            self._fe_projector.update_weights(w)
            log_weight_factor -= self._fe_projector._logdet - self._fe_projector._unit_logdet
            Xd_w = self._fe_projector.absorb(Xd_w)
            Xs_w = self._fe_projector.absorb(Xs_w)
        wXd = w[:, None] * Xd_w
        wXs = w[:, None] * Xs_w
        XdXd = Xd_w.T @ wXd
        XdXs = Xd_w.T @ wXs
        XsXs = Xs_w.T @ wXs
        return dict(
            w=w, Xd_w=Xd_w, Xs_w=Xs_w, log_weight_factor=log_weight_factor,
            XdXd=XdXd, XdXs=XdXs, XsXs=XsXs,
            XdXd_chol=scipy.linalg.cho_factor(XdXd, lower=True, check_finite=False) if self._K[0] else None,
            XsXs_chol=scipy.linalg.cho_factor(XsXs, lower=True, check_finite=False) if self._K[1] else None,
        )

    def _weighted_stats(self, y1: np.ndarray, y2: np.ndarray, wctx: Dict[str, Any]) -> Dict[str, Any]:
        w = wctx['w']
        Y_w = np.column_stack([y1, y2])
        if self._fe_projector is not None:
            Y_w = self._fe_projector.absorb(Y_w)
        y1w, y2w = Y_w[:, 0], Y_w[:, 1]
        wy1, wy2 = w * y1w, w * y2w
        return dict(
            y1w=y1w, y2w=y2w,
            Xd_y1=wctx['Xd_w'].T @ wy1, Xd_y2=wctx['Xd_w'].T @ wy2,
            Xs_y1=wctx['Xs_w'].T @ wy1, Xs_y2=wctx['Xs_w'].T @ wy2,
            y11=float(y1w @ wy1), y12=float(y1w @ wy2), y22=float(y2w @ wy2),
        )

    def _weighted_ols_covariance(self, wstats: Dict[str, Any], wctx: Dict[str, Any]) -> np.ndarray:
        Kd, Ks = self._K
        beta = scipy.linalg.cho_solve(wctx['XdXd_chol'], wstats['Xd_y1'], check_finite=False) if Kd else np.zeros(0)
        gamma = scipy.linalg.cho_solve(wctx['XsXs_chol'], wstats['Xs_y2'], check_finite=False) if Ks else np.zeros(0)
        e11 = wstats['y11'] - 2 * beta @ wstats['Xd_y1'] + beta @ wctx['XdXd'] @ beta
        e22 = wstats['y22'] - 2 * gamma @ wstats['Xs_y2'] + gamma @ wctx['XsXs'] @ gamma
        e12 = wstats['y12'] - beta @ wstats['Xd_y2'] - gamma @ wstats['Xs_y1'] + beta @ wctx['XdXs'] @ gamma
        return np.array([[e11, e12], [e12, e22]]) / self.n_effective

    def _weighted_residual_crossproducts(
            self, wstats: Dict[str, Any], wctx: Dict[str, Any], beta: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        e11 = wstats['y11'] - 2 * beta @ wstats['Xd_y1'] + beta @ wctx['XdXd'] @ beta
        e22 = wstats['y22'] - 2 * gamma @ wstats['Xs_y2'] + gamma @ wctx['XsXs'] @ gamma
        e12 = wstats['y12'] - beta @ wstats['Xd_y2'] - gamma @ wstats['Xs_y1'] + beta @ wctx['XdXs'] @ gamma
        return np.array([[e11, e12], [e12, e22]])

    def _collapsed_weighted(
            self, wstats: Dict[str, Any], wctx: Dict[str, Any], covariance: np.ndarray) -> Optional[Dict[str, Any]]:
        """Exact collapsed log-likelihood given (Sigma, w) with flat-prior FEs and conjugate
        linear parameters (beta, gamma) analytically integrated out. Identical to Gaussian
        BayesianBLP._collapsed when w == 1."""
        inverse, logdet = _inverse_2x2(covariance)
        if not np.isfinite(logdet):
            return None
        p11, p12, p22 = inverse[0, 0], inverse[0, 1], inverse[1, 1]
        Kd, Ks = self._K
        quadratic = p11 * wstats['y11'] + 2 * p12 * wstats['y12'] + p22 * wstats['y22'] + self._prior_quadratic
        value = -0.5 * self.n_effective * logdet
        if Kd + Ks == 0:
            return {'log_likelihood': float(value - 0.5 * quadratic), 'mean': np.zeros(0), 'factor': np.zeros((0, 0))}
        precision = np.empty((Kd + Ks, Kd + Ks))
        precision[:Kd, :Kd] = p11 * wctx['XdXd']
        precision[:Kd, Kd:] = p12 * wctx['XdXs']
        precision[Kd:, :Kd] = precision[:Kd, Kd:].T
        precision[Kd:, Kd:] = p22 * wctx['XsXs']
        precision += self._prior_precision
        rhs = np.empty(Kd + Ks)
        rhs[:Kd] = p11 * wstats['Xd_y1'] + p12 * wstats['Xd_y2']
        rhs[Kd:] = p12 * wstats['Xs_y1'] + p22 * wstats['Xs_y2']
        rhs += self._prior_precision_mean
        try:
            factor = np.linalg.cholesky(precision)
        except np.linalg.LinAlgError:
            return None
        mean = scipy.linalg.cho_solve((factor, True), rhs, check_finite=False)
        value -= 0.5 * (quadratic - rhs @ mean) + np.log(np.diag(factor)).sum()
        return {'log_likelihood': float(value), 'mean': mean, 'factor': factor}

    def _theta_log_target(
            self, prior: float, evaluation: Dict[str, Any], state: types.SimpleNamespace,
            ols_factor: Optional[np.ndarray] = None) -> Tuple[float, Optional[np.ndarray], Optional[Dict]]:
        """Gaussian or weighted-Student-t log target for theta, including DAT buyer-income likelihood."""
        dat_ll = float(evaluation.get('dat_ll', 0.0))
        if self.student_t:
            wctx = state.wctx
            wstats = self._weighted_stats(evaluation['y1'], evaluation['y2'], wctx)
            if self.rescale_covariance:
                factor = _cholesky_2x2(self._weighted_ols_covariance(wstats, wctx)) if ols_factor is None else ols_factor
                if factor is None:
                    return -np.inf, None, None
                covariance = factor @ state.psi @ factor.T
            else:
                factor = None
                covariance = state.covariance
            collapsed = self._collapsed_weighted(wstats, wctx, covariance)
            if collapsed is None:
                return -np.inf, None, None
            value = prior + evaluation['log_jacobian'] + dat_ll + collapsed['log_likelihood']
            if self.rescale_covariance:
                value += self._log_inverse_wishart(covariance) + 3.0 * (np.log(factor[0, 0]) + np.log(factor[1, 1]))
            return float(value), covariance, collapsed

        # Gaussian path (exact match to BayesianBLP + dat_ll)
        val, cov, col = super()._theta_log_target(prior, evaluation, state, ols_factor=ols_factor)
        if not np.isfinite(val):
            return -np.inf, None, None
        return float(val + dat_ll), cov, col

    def _log_p_nu(self, nu: float, sum_log_w: float, sum_w: float, n_obs: int) -> float:
        lo, hi = self.nu_bounds
        if not (lo <= nu <= hi):
            return -np.inf
        a_pr, b_pr = self.nu_prior
        lp_prior = (a_pr - 1.0) * np.log(nu) - b_pr * nu
        half = 0.5 * nu
        lp_w = n_obs * (half * np.log(half) - scipy.special.gammaln(half)) + (half - 1.0) * sum_log_w - half * sum_w
        return float(lp_prior + lp_w)

    def _update_nu(self, nu_cur: float, w: np.ndarray, rng: np.random.Generator, n_steps: int = 6) -> float:
        """Exact 1D random-walk MH update on log(nu - 2) given non-singleton latent weights w."""
        w_use = w[~self._fe_projector.singleton_mask] if self._fe_projector is not None else w
        n_obs = int(w_use.size)
        sum_log_w = float(np.log(np.maximum(w_use, 1e-300)).sum())
        sum_w = float(w_use.sum())
        nu = nu_cur
        cur_lp = self._log_p_nu(nu, sum_log_w, sum_w, n_obs) + np.log(nu - 2.0)  # Jacobian for z = log(nu - 2)
        for _ in range(n_steps):
            z_prop = np.log(nu - 2.0) + 0.12 * rng.standard_normal()
            nu_prop = 2.0 + np.exp(z_prop)
            if self.nu_bounds[0] <= nu_prop <= self.nu_bounds[1]:
                prop_lp = self._log_p_nu(nu_prop, sum_log_w, sum_w, n_obs) + z_prop
                if np.log(rng.random()) < prop_lp - cur_lp:
                    nu, cur_lp = nu_prop, prop_lp
        return float(nu)

    def _run_chain(
            self, start: np.ndarray, seed: np.random.SeedSequence, warmup: int, draws: int, thin: int,
            target_acceptance: Optional[float], adapt_covariance: bool, delayed_acceptance: bool = False,
            report: Optional[Callable] = None) -> Dict:
        """Metropolis-within-Gibbs chain supporting both Gaussian (with DAT) and exact
        Student-t scale-mixture (with weighted-GLS FE integration, latent weights w, and nu)."""
        rng = np.random.default_rng(seed)
        counts = {'evaluations': 0, 'failed': 0, 'prior_zero': 0}
        warm = types.SimpleNamespace(current=self.delta.copy(), candidate=None)
        state = types.SimpleNamespace(
            covariance=None, psi=np.eye(2),
            w=np.ones(self.problem.N, np.float64),
            wctx=self._weighted_context(np.ones(self.problem.N, np.float64)) if self.student_t else None,
            nu=self.nu_start,
        )
        df, scale = self.covariance_prior
        Kd = self._K[0]
        output: Dict[str, Any] = {}

        def log_target(theta: np.ndarray) -> Tuple[float, Any]:
            prior = self.log_prior_density(theta)
            if not np.isfinite(prior):
                counts['prior_zero'] += 1
                return -np.inf, None
            counts['evaluations'] += 1
            evaluation = self._evaluate_theta(theta, warm.current)
            if evaluation is None:
                counts['failed'] += 1
                warm.candidate = None
                return -np.inf, None
            warm.candidate = evaluation['delta']
            if self.student_t:
                wstats = self._weighted_stats(evaluation['y1'], evaluation['y2'], state.wctx)
                ols_factor = _cholesky_2x2(self._weighted_ols_covariance(wstats, state.wctx)) if self.rescale_covariance else None
            else:
                wstats = None
                ols_factor = _cholesky_2x2(self._ols_covariance(evaluation['stats'])) if self.rescale_covariance else None
            if self.rescale_covariance and ols_factor is None:
                counts['failed'] += 1
                return -np.inf, None
            value, _, collapsed = self._theta_log_target(prior, evaluation, state, ols_factor=ols_factor)
            if not np.isfinite(value):
                counts['failed'] += 1
                return -np.inf, None
            return value, {
                'prior': prior, 'log_jacobian': evaluation['log_jacobian'], 'dat_ll': evaluation['dat_ll'],
                'stats': evaluation['stats'], 'y1': evaluation['y1'], 'y2': evaluation['y2'],
                'wstats': wstats, 'collapsed': collapsed, 'ols_factor': ols_factor,
            }

        def on_accept() -> None:
            if warm.candidate is not None:
                warm.current = warm.candidate

        def gibbs(theta: np.ndarray, extra: Dict) -> Tuple[float, Dict]:
            collapsed = extra['collapsed']
            ols_factor = extra['ols_factor']

            # 1. Draw linear parameters (beta, gamma) given (theta, Sigma, w)
            linear = collapsed['mean'].copy()
            if linear.size > 0:
                linear += scipy.linalg.solve_triangular(
                    collapsed['factor'].T, rng.standard_normal(linear.size), lower=False, check_finite=False
                )
            beta_d, gamma_s = linear[:Kd], linear[Kd:]

            # 2. Draw Sigma given (theta, beta, gamma, w) using collapsed FE cross-products
            if self.student_t:
                wstats = self._weighted_stats(extra['y1'], extra['y2'], state.wctx)
                crossproducts = self._weighted_residual_crossproducts(wstats, state.wctx, beta_d, gamma_s)
            else:
                crossproducts = self._residual_crossproducts(extra['stats'], beta_d, gamma_s)
            covariance = _invwishart_2x2(df + self.n_effective, scale + crossproducts, rng)
            state.covariance = covariance
            if self.rescale_covariance:
                l00, l10, l11 = float(ols_factor[0, 0]), float(ols_factor[1, 0]), float(ols_factor[1, 1])
                factor_inverse = np.array([[1.0 / l00, 0.0], [-l10 / (l00 * l11), 1.0 / l11]])
                state.psi = factor_inverse @ covariance @ factor_inverse.T

            # 3. Student-t latent weights w_jt and degrees of freedom nu
            if self.student_t:
                R_raw = np.column_stack([
                    extra['y1'] - (self._X_demand @ beta_d if Kd else 0.0),
                    extra['y2'] - (self._X_second @ gamma_s if self._K[1] else 0.0),
                ])
                E_full = R_raw if self._fe_projector is None else self._fe_projector.sample_residuals(R_raw, covariance, rng)
                inv_sig, _ = _inverse_2x2(covariance)
                q_n = (
                    inv_sig[0, 0] * (E_full[:, 0] ** 2)
                    + 2.0 * inv_sig[0, 1] * E_full[:, 0] * E_full[:, 1]
                    + inv_sig[1, 1] * (E_full[:, 1] ** 2)
                )
                nu = state.nu
                w_new = np.ones(self.problem.N, np.float64)
                ns = slice(None) if self._fe_projector is None else ~self._fe_projector.singleton_mask
                w_new[ns] = rng.gamma(0.5 * (nu + 2.0), scale=2.0 / (nu + np.maximum(q_n[ns], 0.)))
                nu_new = self._update_nu(nu, w_new, rng)
                state.w = w_new
                state.nu = nu_new
                state.wctx = self._weighted_context(w_new)
                wstats_new = self._weighted_stats(extra['y1'], extra['y2'], state.wctx)
                ols_factor_new = _cholesky_2x2(self._weighted_ols_covariance(wstats_new, state.wctx)) if self.rescale_covariance else None
                if self.rescale_covariance and ols_factor_new is not None:
                    l00, l10, l11 = float(ols_factor_new[0, 0]), float(ols_factor_new[1, 0]), float(ols_factor_new[1, 1])
                    finv = np.array([[1.0 / l00, 0.0], [-l10 / (l00 * l11), 1.0 / l11]])
                    state.psi = finv @ covariance @ finv.T
            else:
                ols_factor_new = ols_factor
                wstats_new = None

            # 4. Recompute current theta's log density under the new conditioning
            evaluation = {
                'log_jacobian': extra['log_jacobian'], 'dat_ll': extra['dat_ll'],
                'stats': extra['stats'], 'y1': extra['y1'], 'y2': extra['y2'],
            }
            value, _, new_collapsed = self._theta_log_target(extra['prior'], evaluation, state, ols_factor=ols_factor_new)
            inverse, logdet = _inverse_2x2(covariance)
            log_weight_factor = log_weight_prior = 0.
            if self.student_t:
                # Record the same conditional state as the saved (Sigma, nu) draw.
                crossproducts = self._weighted_residual_crossproducts(wstats_new, state.wctx, beta_d, gamma_s)
                log_weight_factor = state.wctx['log_weight_factor']
                weights = state.w[ns]
                log_weight_prior = self._log_p_nu(state.nu, np.log(weights).sum(), weights.sum(), weights.size)
            log_likelihood = extra['log_jacobian'] + extra['dat_ll'] + log_weight_factor - 0.5 * self.n_effective * (
                logdet + 2 * np.log(2 * np.pi)
            ) - 0.5 * (
                inverse[0, 0] * crossproducts[0, 0] + 2.0 * inverse[0, 1] * crossproducts[0, 1]
                + inverse[1, 1] * crossproducts[1, 1]
            )
            log_prior_linear = -0.5 * (
                linear @ self._prior_precision @ linear - 2 * linear @ self._prior_precision_mean
            ) if linear.size else 0.0
            kept = {
                'prior': extra['prior'],
                'log_jacobian': extra['log_jacobian'],
                'dat_ll': extra['dat_ll'],
                'stats': extra['stats'],
                'y1': extra['y1'],
                'y2': extra['y2'],
                'wstats': wstats_new,
                'collapsed': new_collapsed,
                'ols_factor': ols_factor_new,
                'linear': linear,
                'linear_mean': collapsed['mean'],
                'covariance': covariance,
                'nu': float(state.nu) if self.student_t else float('inf'),
                'log_likelihood': float(log_likelihood),
                'log_posterior': float(
                    extra['prior'] + log_likelihood + log_prior_linear + log_weight_prior + self._log_inverse_wishart(covariance)
                ),
            }
            return value, kept

        chain_start = np.asarray(start, np.float64)
        evaluation = None
        if np.isfinite(self.log_prior_density(chain_start)):
            evaluation = self._evaluate_theta(chain_start, warm.current)
        if evaluation is None:
            output['note'] = "density zero at the dispersed start; started at the centre instead"
            chain_start = self.start.copy()
            evaluation = self._evaluate_theta(chain_start, warm.current)
        warm.current = evaluation['delta']
        state.covariance = self._ols_covariance(evaluation['stats'])
        output['start'] = chain_start

        if self.checkpoint_dir is None:
            output.update(_adaptive_metropolis(
                log_target, chain_start, self.lower, self.upper, self.covariance, rng, warmup, draws, thin,
                target_acceptance, adapt_covariance, report, on_accept, gibbs, delayed_acceptance=delayed_acceptance
            ))
        else:
            ckpt_dir = Path(self.checkpoint_dir)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            seed_tag = "_".join(str(x) for x in (seed.spawn_key if hasattr(seed, 'spawn_key') else (seed,)))
            ckpt_path = ckpt_dir / f"chain_{seed_tag or '0'}_ckpt.pkl"
            output.update(self._run_metropolis_chunked(
                log_target, chain_start, rng, warmup, draws, thin, target_acceptance, adapt_covariance,
                report, on_accept, gibbs, delayed_acceptance, warm, state, counts, ckpt_path
            ))
        extra = output.pop('extra')
        output['linear'] = np.array([e['linear'] for e in extra]).reshape(draws, sum(self._K))
        output['linear_mean'] = np.array([e['linear_mean'] for e in extra]).reshape(draws, sum(self._K))
        output['covariance'] = np.array([e['covariance'] for e in extra]).reshape(draws, 2, 2)
        output['nu'] = np.array([e['nu'] for e in extra], np.float64)
        output['dat_ll'] = np.array([e['dat_ll'] for e in extra], np.float64)
        output['log_likelihood'] = np.array([e['log_likelihood'] for e in extra], np.float64)
        output['log_posterior'] = np.array([e['log_posterior'] for e in extra], np.float64)
        output.update(counts)
        return output

    def _run_metropolis_chunked(
            self, log_target, start, rng, warmup, draws, thin, target_acceptance, adapt_covariance,
            report, on_accept, gibbs, delayed_acceptance, warm, state, counts, ckpt_path: Path) -> Dict:
        """Exact adaptive random-walk Metropolis-within-Gibbs (matching pyblp.bayes._adaptive_metropolis)
        with atomic chunked checkpointing every self.chunk_size post-warmup draws (and after warmup)
        so interrupted chains resume without restarting."""
        dimension = start.size
        target = _default_target_acceptance(dimension) if target_acceptance is None else float(target_acceptance)
        window1, window2, window3 = int(0.15 * warmup), int(0.45 * warmup), int(0.9 * warmup)
        update_every = max(25, 2 * dimension)
        minimum_window = max(20, 2 * dimension + 1)
        prior_draws = 5 * dimension ** 2
        covariance = self.covariance
        lower, upper = self.lower, self.upper
        initial_scales = np.sqrt(np.diag(covariance))
        initial_correlation = covariance / np.outer(initial_scales, initial_scales)
        constant = 2.38 / np.sqrt(dimension)
        total = warmup + draws * thin

        def _strip_extra_for_keep(e: Dict) -> Dict:
            return {
                'linear': e['linear'], 'linear_mean': e['linear_mean'],
                'covariance': e['covariance'], 'nu': e['nu'],
                'dat_ll': e['dat_ll'], 'log_likelihood': e['log_likelihood'],
                'log_posterior': e['log_posterior'],
            }

        start_iter = 0
        elapsed_prev = 0.0
        if ckpt_path.exists():
            with ckpt_path.open('rb') as f:
                ck = pickle.load(f)
            ck_draws = int(ck.get('draws', 0))
            if ck.get('warmup') == warmup and ck.get('thin', 1) == thin and ck_draws <= draws:
                start_iter = int(ck['next_iter'])
                theta = ck['theta']
                log_density = ck['log_density']
                warm.current = ck['warm_delta']
                state.covariance = ck['state_covariance']
                state.psi = ck['state_psi']
                state.w = ck['state_w']
                state.nu = ck['state_nu']
                if self.student_t:
                    state.wctx = self._weighted_context(state.w)
                if start_iter < total:
                    _, extra = log_target(theta)
                    if on_accept is not None:
                        on_accept()
                else:
                    extra = None
                base = ck['base']
                factor = ck['factor']
                log_scale = ck['log_scale']
                gain_counter = ck['gain_counter']
                accumulator = ck['accumulator']
                if ck_draws == draws:
                    kept_theta = ck['kept_theta']
                    kept_log_density = ck['kept_log_density']
                    kept_extra = ck['kept_extra']
                else:
                    # Seamless chain extension: preserve all previously saved draws and extend buffers
                    kept_theta = np.empty((draws, dimension))
                    kept_log_density = np.empty(draws)
                    kept_extra = [None] * draws
                    kept_theta[:ck_draws] = ck['kept_theta']
                    kept_log_density[:ck_draws] = ck['kept_log_density']
                    kept_extra[:ck_draws] = ck['kept_extra']
                accepted_warmup = ck['accepted_warmup']
                accepted_sampling = ck['accepted_sampling']
                outside = ck['outside']
                screened = ck['screened']
                counts.update(ck['counts'])
                rng.bit_generator.state = ck['rng_state']
                elapsed_prev = float(ck['elapsed'])
                surrogate = _gaussian_surrogate(accumulator, base, theta) if (delayed_acceptance and start_iter >= warmup) else None
                ext_msg = f" (extending {ck_draws}->{draws} draws)" if ck_draws < draws else ""
                print(f"  [resume {ckpt_path.name}] iter {start_iter}/{total}{ext_msg} ({elapsed_prev:.1f}s elapsed)", flush=True)

        if start_iter == 0:
            theta = np.asarray(start, np.float64).copy()
            log_density, extra = log_target(theta)
            if not np.isfinite(log_density):
                raise ValueError("The posterior density is zero at the starting value of the chain.")
            if on_accept is not None:
                on_accept()
            if gibbs is not None:
                log_density, extra = gibbs(theta, extra)
            base = covariance.copy()
            factor = _cholesky(base)
            if factor is None:
                raise ValueError("The initial proposal covariance is not positive definite.")
            log_scale = 0.0
            gain_counter = 0
            accumulator = _RunningCovariance(dimension)
            kept_theta = np.empty((draws, dimension))
            kept_log_density = np.empty(draws)
            kept_extra = [None] * draws
            accepted_warmup = accepted_sampling = outside = screened = 0
            surrogate = None

        t_session = time.time()

        def _save_ckpt(next_it: int) -> None:
            ck_obj = {
                'total': total, 'draws': draws, 'warmup': warmup, 'thin': thin, 'next_iter': next_it,
                'theta': theta, 'log_density': log_density, 'warm_delta': warm.current,
                'state_covariance': state.covariance, 'state_psi': state.psi,
                'state_w': state.w, 'state_nu': state.nu,
                'base': base, 'factor': factor, 'log_scale': log_scale,
                'gain_counter': gain_counter, 'accumulator': accumulator,
                'kept_theta': kept_theta, 'kept_log_density': kept_log_density, 'kept_extra': kept_extra,
                'accepted_warmup': accepted_warmup, 'accepted_sampling': accepted_sampling,
                'outside': outside, 'screened': screened, 'counts': dict(counts),
                'rng_state': rng.bit_generator.state,
                'elapsed': elapsed_prev + (time.time() - t_session),
            }
            tmp = ckpt_path.with_suffix('.pkl.tmp')
            with tmp.open('wb') as f:
                pickle.dump(ck_obj, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(ckpt_path)

        for iteration in range(start_iter, total):
            if delayed_acceptance and iteration == warmup:
                surrogate = _gaussian_surrogate(accumulator, base, theta)
            proposal = theta + np.exp(log_scale) * constant * (factor @ rng.standard_normal(dimension))
            if np.any(proposal < lower) or np.any(proposal > upper):
                outside += 1
                log_ratio = -np.inf
                proposal_density, proposal_extra = -np.inf, None
            else:
                screen_ratio = 0.0
                passed = True
                if surrogate is not None:
                    screen_ratio = surrogate(proposal) - surrogate(theta)
                    passed = bool(np.log(rng.uniform()) < screen_ratio)
                if passed:
                    proposal_density, proposal_extra = log_target(proposal)
                    log_ratio = (
                        proposal_density - log_density - screen_ratio if np.isfinite(proposal_density) else -np.inf
                    )
                else:
                    screened += 1
                    log_ratio = -np.inf
                    proposal_density, proposal_extra = -np.inf, None
            accept = np.log(rng.uniform()) < log_ratio
            if accept:
                theta, log_density, extra = proposal, proposal_density, proposal_extra
                if on_accept is not None:
                    on_accept()
            if gibbs is not None:
                log_density, extra = gibbs(theta, extra)

            if iteration < warmup:
                accepted_warmup += accept
                if iteration in (window1, window2, window3):
                    gain_counter = 0
                gain_counter += 1
                probability = np.exp(min(0.0, log_ratio))
                log_scale = float(np.clip(log_scale + (probability - target) / gain_counter ** 0.6, -12, 6))
                if adapt_covariance and window1 <= iteration < window3:
                    if iteration == window2:
                        accumulator = _RunningCovariance(dimension)
                    accumulator.add(theta)
                    end_of_window = iteration in (window2 - 1, window3 - 1)
                    if accumulator.n >= minimum_window and (end_of_window or accumulator.n % update_every == 0):
                        candidate = _regularize(accumulator.covariance(), accumulator.n, covariance)
                        weight = accumulator.n / (accumulator.n + prior_draws)
                        scales = np.sqrt(np.diag(candidate))
                        correlation = weight * candidate / np.outer(scales, scales) + (1 - weight) * initial_correlation
                        candidate = correlation * np.outer(scales, scales)
                        candidate_factor = _cholesky(candidate)
                        if candidate_factor is not None:
                            base, factor = candidate, candidate_factor
                if iteration == warmup - 1:
                    _save_ckpt(iteration + 1)
            else:
                accepted_sampling += accept
                index, remainder = divmod(iteration - warmup + 1, thin)
                if remainder == 0:
                    kept_theta[index - 1] = theta
                    kept_log_density[index - 1] = log_density
                    kept_extra[index - 1] = _strip_extra_for_keep(extra)
                    if self.chunk_size > 0 and (index % self.chunk_size == 0 or index == draws):
                        _save_ckpt(iteration + 1)
                        print(f"  [ckpt {ckpt_path.name}] draw {index}/{draws} "
                              f"(acc={accepted_sampling / max(iteration - warmup + 1, 1):.2f}, "
                              f"t={elapsed_prev + time.time() - t_session:.0f}s)", flush=True)
            if report is not None:
                report(iteration + 1, total, elapsed_prev + time.time() - t_session)

        evaluated_stage2 = max(draws * thin - screened - outside, 1)
        return {
            'theta': kept_theta,
            'log_density': kept_log_density,
            'extra': kept_extra,
            'acceptance': accepted_sampling / max(draws * thin, 1),
            'second_stage_acceptance': accepted_sampling / evaluated_stage2,
            'warmup_acceptance': accepted_warmup / max(warmup, 1),
            'outside': outside,
            'screened': screened,
            'scale': float(np.exp(log_scale) * constant),
            'proposal_covariance': np.exp(2 * log_scale) * constant ** 2 * base,
            'time': elapsed_prev + (time.time() - t_session),
        }

    def _make_results(
            self, outputs: List[Dict], warmup: int, thin: int, total_time: float,
            linear_seed: np.random.SeedSequence) -> BayesianBLPResults:
        res = BayesianBLPResults(self, outputs, warmup, thin, total_time)
        res.nu = np.array([o['nu'] for o in outputs], np.float64)
        res.dat_ll = np.array([o['dat_ll'] for o in outputs], np.float64)
        res.second_stage_acceptance = np.array([o.get('second_stage_acceptance', o['acceptance']) for o in outputs], np.float64)
        res.screened = np.array([o.get('screened', 0) for o in outputs], np.int64)
        return res

    def decompose(self, theta: Sequence[float], start_delta: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Exact log-likelihood breakdown (matching Table tab:lldecomp): residual fit,
        demand share Jacobian, supply pass-through Jacobian, log-cost Jacobian, DAT term,
        and prior, plus OLS residuals (xi, omega) for kurtosis/skewness/AR(1) diagnostics."""
        th = np.asarray(theta, np.float64)
        d0 = self.delta if start_delta is None else start_delta
        ev = self._evaluate_theta(th, d0)
        if ev is None:
            raise ValueError(f"Likelihood failed to evaluate at theta={th}")
        stats = ev['stats']
        S_ols = self._ols_covariance(stats)
        col = self._collapsed(stats, S_ols)
        b_hat, g_hat = self._ols_coefficients(stats)
        xi = ev['y1'] - (self._X_demand @ b_hat if self._K[0] else 0.0)
        om = ev['y2'] - (self._X_second @ g_hat if self._K[1] else 0.0)
        _, logdetS = np.linalg.slogdet(S_ols)
        gauss_fit = float(-0.5 * self.n_effective * logdetS)
        prior_val = float(self.log_prior_density(th))
        return dict(
            theta=th.tolist(),
            residual_fit=float(col['log_likelihood']),
            gauss_neg_half_n_logdetS=gauss_fit,
            dem_jac=ev['dem_jac'],
            sup_pt_jac=ev['sup_pt_jac'],
            logcost_jac=ev['logcost_jac'],
            const_jac=float(self._constant_log_jacobian),
            total_jac=ev['log_jacobian'],
            dat_ll=ev['dat_ll'],
            prior=prior_val,
            total_collapsed_log_post=float(col['log_likelihood'] + ev['log_jacobian'] + ev['dat_ll'] + prior_val),
            sd_xi=float(np.sqrt(S_ols[0, 0])),
            sd_om=float(np.sqrt(S_ols[1, 1])),
            corr=float(S_ols[0, 1] / np.sqrt(S_ols[0, 0] * S_ols[1, 1])),
            dat_by_yr=ev['dat_by_yr'],
            xi=xi,
            om=om,
            delta=ev['delta'],
        )
