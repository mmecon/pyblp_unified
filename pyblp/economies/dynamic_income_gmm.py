"""GMM wrapper for DynamicProblem with DAT buyer-income and holding-period micro moments.

Implements the pre-registered Task D4 (P1 & P2) micro-moment interface on top of DynamicProblem:
  - Six DAT buyer-income moments (2020-2025, N = 1,000 convention, matching income_engine.py).
  - P1 holding-period micro moment(s):
      * Primary: 2025 mean holding period of previous car bought NEW = 78.0 months
        (DATReport2026_PRESSE.pdf, p. 33 Grafik P4; SE = 2.7 months).
      * Sensitivity: pooled 2020-2025 DAT Table Z6 series [71, 78, 74, 72, 77, 77] months
        (SE = 2.9 months/yr, under explicit equality assumption).
  - Enforces costs_type='log' on supply-side problems (no silent linear fallback).
  - Supports an optional CO2 regulatory cost shift (c_tech = c_B - shift) so that at
    discount_factor = 0.0 and exit_hazard = 1.0, this reproduces static Spec B (Table 11, col. 3)
    to machine precision.
"""
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
import numpy as np
import scipy.linalg

from ..configurations.iteration import Iteration
from ..configurations.optimization import Optimization
from .dynamic_problem import DynamicProblem

from ..data import DAT_BUYER_INCOME

DAT_N_CONVENTION: int = 1000

# Pre-registered P1 holding-period targets (months)
DAT_HOLD_PRIMARY_2025: Dict[int, Tuple[float, float]] = {
    2025: (78.0, 2.7),   # DATReport2026_PRESSE.pdf p. 33 Grafik P4 (prior car bought NEW); SE = 2021-2025 SD
}
DAT_HOLD_POOLED_2020_2025: Dict[int, Tuple[float, float]] = {
    2020: (71.0, 2.9),
    2021: (78.0, 2.9),
    2022: (74.0, 2.9),
    2023: (72.0, 2.9),
    2024: (77.0, 2.9),
    2025: (77.0, 2.9),
}


class DynamicIncomeGMM:
    """GMM objective combining DynamicProblem aggregate demand/supply moments with DAT
    buyer-income and P1 holding-period micro moments."""

    def __init__(
            self,
            problem: DynamicProblem,
            product_data: Any,
            agent_data: Any,
            panel_id: Any = 'DE',
            cost_shift: Optional[np.ndarray] = None,
            income_targets: Optional[Mapping[int, float]] = None,
            holding_targets: Optional[Mapping[int, Tuple[float, float]]] = None,
            dat_n: int = DAT_N_CONVENTION,
            income_col: str = 'y',
            iteration: Optional[Iteration] = None) -> None:
        if problem.K3 > 0 and problem.costs_type != 'log' and not getattr(problem, '_allow_linear_costs', False):
            raise AssertionError(
                f"DynamicIncomeGMM requires costs_type='log' on supply problems (got '{problem.costs_type}')."
            )
        self.problem = problem
        self.supply = problem.K3 > 0
        self.panel_id = panel_id
        self.dat_n = int(dat_n)
        self.iteration = iteration or Iteration('squarem', {'atol': 1e-12, 'max_evaluations': 100})
        self.shift = None if cost_shift is None else np.asarray(cost_shift, float).reshape(-1, 1)

        P = problem.products
        self.ZD = np.asarray(P.ZD, float)
        self.X1 = np.asarray(P.X1, float)
        self.N = problem.N
        self.kD = self.ZD.shape[1]
        if self.supply:
            self.ZS = np.asarray(P.ZS, float)
            self.X3 = np.asarray(P.X3, float)
            self.X = np.vstack([
                np.c_[self.X1, np.zeros_like(self.X3)],
                np.c_[np.zeros_like(self.X1), self.X3],
            ])
            self.Z = scipy.linalg.block_diag(self.ZD, self.ZS)
        else:
            self.X = self.X1
            self.Z = self.ZD
        self.XZ = self.X.T @ self.Z
        self.W_dummy = np.eye(problem.MD + (problem.MS if self.supply else 0))

        # Product clustering IDs for clustered W (matching income_engine.py)
        pids = np.asarray(product_data['product_ids'])
        _, self.cluster_inv = np.unique(pids, return_inverse=True)
        self.n_clusters = int(self.cluster_inv.max() + 1)

        # Panel market ordering and year lookup
        panel_struct = problem._dynamic_panels[panel_id]
        self.panel_markets = list(panel_struct.market_ids)
        mk_to_yr = {}
        for m, yr in zip(product_data['market_ids'], product_data['year']):
            mk_to_yr[m] = int(yr)
        self.panel_years = [mk_to_yr[m] for m in self.panel_markets]
        self.year_to_t = {yr: t for t, yr in enumerate(self.panel_years)}

        # Agent monthly income (EUR 1k) matrix (T x I), aligned with panel_markets
        T = len(self.panel_markets)
        ag_mkts = np.asarray(agent_data['market_ids'])
        ag_y = np.asarray(agent_data[income_col], float)
        y_rows = []
        for m in self.panel_markets:
            y_rows.append(ag_y[ag_mkts == m])
        self.y_ti = np.vstack(y_rows)  # T x I
        assert self.y_ti.shape[0] == T

        self.income_targets = dict(DAT_BUYER_INCOME) if income_targets is None else dict(income_targets)
        self.holding_targets = dict(DAT_HOLD_PRIMARY_2025) if holding_targets is None else dict(holding_targets)
        self.income_years = sorted(yr for yr in self.income_targets if yr in self.year_to_t)
        self.holding_years = sorted(yr for yr in self.holding_targets if yr in self.year_to_t)
        self.se_income: Optional[np.ndarray] = None
        self._last_delta: Optional[np.ndarray] = None

    def W_initial(self) -> np.ndarray:
        WD = np.linalg.inv(self.ZD.T @ self.ZD / self.N)
        if self.supply:
            WS = np.linalg.inv(self.ZS.T @ self.ZS / self.N)
            return scipy.linalg.block_diag(WD, WS)
        return WD

    def update_W(self, ev: Dict[str, Any]) -> np.ndarray:
        G = ev['G']
        Gc = G - G.mean(axis=0, keepdims=True)
        S_cl = np.zeros((self.n_clusters, G.shape[1]))
        np.add.at(S_cl, self.cluster_inv, Gc)
        W = np.linalg.inv(S_cl.T @ S_cl / self.N)
        if self.income_years:
            self.se_income = np.asarray(ev['income_sd'], float) / np.sqrt(self.dat_n)
        return W

    def compute_buyer_income_and_holding(
            self, delta: np.ndarray, sigma: np.ndarray, pi: np.ndarray,
            inclusive_values: Optional[Mapping[Any, np.ndarray]] = None) -> Dict[str, Any]:
        """Compute model-implied mean/SD buyer income and P1 holding duration directly from
        DynamicProblem.compute_dynamics (simulated buyer distribution)."""
        dyn = self.problem.compute_dynamics(delta, sigma=sigma, pi=pi, inclusive_values=inclusive_values)[self.panel_id]
        if 'buying' in dyn:
            buying = np.asarray(dyn['buying'], float)             # T x I (exact, including burn-in stock)
        else:
            pprob = np.asarray(dyn['purchase_probabilities'], float)
            hld = np.asarray(dyn['holdings'], float)
            buying = hld.sum(axis=2) * pprob

        inc_mean, inc_sd = [], []
        for yr in self.income_years:
            t = self.year_to_t[yr]
            w = buying[t]
            w_sum = float(w.sum())
            y = self.y_ti[t]
            mu = float(np.sum(w * y) / max(w_sum, 1e-300))
            sd = float(np.sqrt(np.sum(w * (y - mu) ** 2) / max(w_sum, 1e-300)))
            inc_mean.append(mu)
            inc_sd.append(sd)

        hold_all = np.asarray(dyn['holding_months_by_period'], float)
        repl_all = np.asarray(dyn['repeat_buyer_share_by_period'], float)
        hold_vals = [float(hold_all[self.year_to_t[yr]]) for yr in self.holding_years]

        return dict(
            dynamics=dyn,
            income_values=np.asarray(inc_mean, float),
            income_sd=np.asarray(inc_sd, float),
            holding_values=np.asarray(hold_vals, float),
            holding_months_by_period=hold_all,
            repeat_buyer_share_by_period=repl_all,
        )

    def evaluate(
            self,
            theta: Sequence[float],
            W: np.ndarray,
            use_income: bool = True,
            use_holding: bool = True,
            se_income_override: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Evaluate aggregate + DAT buyer-income + P1 holding-period GMM objective at
        theta = (pi_p, sigma_p, pi_y)."""
        pi_p, sigma_p, pi_y = float(theta[0]), float(theta[1]), float(theta[2])
        sigma = np.array([[sigma_p]], float)
        pi = np.array([[pi_p, pi_y]], float)

        kw: Dict[str, Any] = dict(
            sigma=sigma, pi=pi, W=self.W_dummy, method='1s',
            iteration=self.iteration,
            optimization=Optimization('return', compute_gradient=False),
            check_optimality='gradient',
        )
        if self.supply:
            kw['costs_bounds'] = (1e-12, None)
        if self._last_delta is not None:
            kw['delta'] = self._last_delta
        res = self.problem.solve(**kw)
        delta = np.asarray(res.delta, float)
        self._last_delta = delta
        delta_abs = delta
        if self.problem._absorb_demand_ids is not None:
            delta_abs, errors = self.problem._absorb_demand_ids(delta)
            self.problem._handle_errors(errors, 'raise')

        if self.supply:
            # res.tilde_costs is already log(c_B) (for costs_type='log') computed inside problem.solve()!
            if self.problem.costs_type == 'log' and res.tilde_costs is not None and np.all(np.isfinite(res.tilde_costs)):
                c_B = np.exp(np.asarray(res.tilde_costs, float)).reshape(-1, 1)
            else:
                c_B = np.asarray(res.compute_costs(), float).reshape(-1, 1)
            c_tech = c_B if self.shift is None else (c_B - self.shift)
            floor = float((c_tech <= 0.001).mean())
            tilde = np.log(np.clip(c_tech, 0.001, None))
            if self.problem._absorb_supply_ids is not None:
                tilde, errors = self.problem._absorb_supply_ids(tilde)
                self.problem._handle_errors(errors, 'raise')
            y = np.vstack([delta_abs, tilde])
        else:
            c_B = None
            floor = 0.0
            y = delta_abs

        XZW = self.XZ @ W
        b = np.linalg.solve(XZW @ self.XZ.T, XZW @ (self.Z.T @ y))
        u = y - self.X @ b
        Gm = np.hstack([self.ZD * u[:self.N], self.ZS * u[self.N:]]) if self.supply else (self.ZD * u)
        gbar = Gm.mean(axis=0)
        q_agg = float(self.N * (gbar @ W @ gbar))
        q_sup = float(self.N * (gbar[self.kD:] @ W[self.kD:, self.kD:] @ gbar[self.kD:])) if self.supply else 0.0

        warm_p = self.problem._dynamic_warm.get(self.panel_id)
        x_cached = {self.panel_id: warm_p[0]} if (warm_p is not None and warm_p[0] is not None) else None
        micro = self.compute_buyer_income_and_holding(delta, sigma, pi, inclusive_values=x_cached)

        q_inc = 0.0
        z_inc = np.zeros(len(self.income_years), float)
        if use_income and self.income_years:
            targets_inc = np.array([self.income_targets[yr] for yr in self.income_years], float)
            if se_income_override is not None:
                se_inc = np.asarray(se_income_override, float)
            elif self.se_income is not None:
                se_inc = self.se_income
            else:
                se_inc = micro['income_sd'] / np.sqrt(self.dat_n)
                self.se_income = se_inc
            z_inc = (micro['income_values'] - targets_inc) / se_inc
            q_inc = float(z_inc @ z_inc)

        q_hold = 0.0
        z_hold = np.zeros(len(self.holding_years), float)
        if use_holding and self.holding_years:
            targets_h = np.array([self.holding_targets[yr][0] for yr in self.holding_years], float)
            se_h = np.array([self.holding_targets[yr][1] for yr in self.holding_years], float)
            z_hold = (micro['holding_values'] - targets_h) / se_h
            q_hold = float(z_hold @ z_hold)

        return dict(
            theta=np.array([pi_p, sigma_p, pi_y], float),
            objective=q_agg + q_inc + q_hold,
            aggregate=q_agg,
            supply_block=q_sup,
            micro_income=q_inc,
            micro_holding=q_hold,
            micro=q_inc + q_hold,
            income_values=micro['income_values'],
            income_sd=micro['income_sd'],
            income_z=z_inc,
            holding_values=micro['holding_values'],
            holding_z=z_hold,
            holding_months_by_period=micro['holding_months_by_period'],
            repeat_buyer_share_by_period=micro['repeat_buyer_share_by_period'],
            floor=floor,
            b=b.ravel(),
            G=Gm,
            delta=delta,
            c_B=c_B,
            fp_converged=bool(np.all(res.fp_converged)),
            fp_evals=int(res.contraction_evaluations.sum()),
            results=res,
            dynamics=micro['dynamics'],
        )
