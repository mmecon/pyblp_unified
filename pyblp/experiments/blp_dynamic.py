#!/usr/bin/env python3
"""
Dynamic BLP (BLP95 with a dynamic outside option) — pure Python NFP + GMM
adapted to the provided CSV data and your initial Sigma:

    initial_sigma = np.diag([3.612, 0, 4.628, 1.818, 1.050, 2.056])

This script reads two CSVs that match the common BLP auto dataset layout:
  - /mnt/data/blp_products.csv  (product-level data across markets)
  - /mnt/data/blp_agents.csv    (agent draws and weights)

By default **supply-side instruments are EXCLUDED** from Z because we are estimating
only **demand-side** moments. You can explicitly include them with a flag
*only if* you also define supply moments.

Key columns expected in blp_products.csv (existing in your file):
  market_ids, shares, prices, hpwt, air, mpd, mpg, space, trend,
  demand_instruments0.. (supply_instruments* ignored unless flag)
Key columns expected in blp_agents.csv:
  market_ids, weights, nodes0..nodes4, income (income is not required here)

Run (Linux/macOS/Windows PowerShell):
  python blp_dynamic.py --use-csv --tol-blp 1e-3 --tol-bellman 1e-5

Options:
  --sigma-diag 3.612 0 4.628 1.818 1.050 2.056   # starting values (default = yours)
  --fix-air                                      # keep the second diag at 0
  --include-supply-z                             # include supply instruments in Z (only if supply moments present)
  --aggregate-state                              # use ONE aggregate inclusive-value state & ONE Bellman per BLP iter
  --no-opt                                       # evaluate objective at given sigma without optimizing

Dependencies: numpy, scipy, pandas
"""
from __future__ import annotations

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from numpy.linalg import cholesky, solve
from scipy.optimize import minimize

try:
    import blp_dynamic_rs as _rs  # Rust backend (optional)
    _HAS_RUST = True
except Exception:
    _rs = None
    _HAS_RUST = False

try:
    from blp_numba import blp_dynamic_map_numba as _nb_map  # Numba backend (optional)
    _HAS_NUMBA = True
except Exception:
    _nb_map = None
    _HAS_NUMBA = False

# --------------------------
# Globals / defaults
# --------------------------
BETA = 0.99
GRID_S = 50           # number of grid points for inclusive value
MAX_IT_BELLMAN = 5000
VARPSI_FLOOR = 1e-6

# Random-coefficient feature order (6 dims to match your Sigma)
# Index 1 ('air') is the one with zero variance in your initial Sigma.
RC_ORDER: List[str] = ['hpwt','air','mpd','space','prices','mpg']

# X1 (mean utility) regressors = constant + these columns
X1_ORDER: List[str] = ['prices','hpwt','air','mpd','mpg','space','trend']

# Instruments: demand_* and supply_* plus some exogenous X's
ADD_X_TO_Z: List[str] = ['hpwt','air','mpd','mpg','space','trend']

# --------------------------
# Helpers
# --------------------------
@dataclass
class MarketIndex:
    market_ids: np.ndarray                 # (T,)
    groups: List[np.ndarray]               # list of index arrays per market (variable J_t)

@dataclass
class DataCSV:
    # All arrays are stacked across markets in product order
    shares: np.ndarray     # (N,)
    prices: np.ndarray     # (N,)
    X1: np.ndarray         # (N, K1) with leading constant column
    Z: np.ndarray          # (N, L)
    B: np.ndarray          # (N, K2) RC feature matrix in RC_ORDER
    market: MarketIndex
    agents_nodes: np.ndarray  # (M, K2) standard normal draws aligned with RC_ORDER; zeros where unavailable
    agents_w: np.ndarray      # (M,) nonnegative weights (sum to 1)

    @property
    def N(self): return self.shares.shape[0]
    @property
    def K1(self): return self.X1.shape[1]
    @property
    def L(self): return self.Z.shape[1]
    @property
    def K2(self): return self.B.shape[1]
    @property
    def T(self): return len(self.market.groups)

# Stable SPD inverse

def cholesky_inverse_sym(A: np.ndarray) -> np.ndarray:
    L = cholesky(A)
    Linv = solve(L, np.eye(L.shape[0]))
    return Linv.T @ Linv

# --------------------------
# Load CSV data
# --------------------------

def build_market_index(df_products: pd.DataFrame) -> MarketIndex:
    markets = np.array(sorted(df_products['market_ids'].unique()))
    groups = []
    for m in markets:
        idx = np.flatnonzero(df_products['market_ids'].values == m)
        groups.append(idx)
    return MarketIndex(market_ids=markets, groups=groups)


def load_from_csv(products_path: str, agents_path: str, include_supply_z: bool = False) -> DataCSV:
    prod = pd.read_csv(products_path)
    ag = pd.read_csv(agents_path)

    # Sort by market for reproducible ordering
    prod = prod.sort_values(['market_ids','car_ids']).reset_index(drop=True)

    # Build market index (variable number of products per market)
    mkt = build_market_index(prod)

    # Observed shares and prices
    shares = prod['shares'].to_numpy(float)
    prices = prod['prices'].to_numpy(float)

    # X1 regressors: constant + listed columns
    X_cols = []
    for c in X1_ORDER:
        if c not in prod.columns:
            raise KeyError(f"Missing X1 column '{c}' in products CSV")
        X_cols.append(prod[c].to_numpy(float))
    const = np.ones_like(shares)
    X1 = np.column_stack([const] + X_cols)

    # Instruments: demand_* + supply_* + selected exogenous X
    demand_cols = [c for c in prod.columns if c.startswith('demand_instruments')]
    supply_cols = [c for c in prod.columns if c.startswith('supply_instruments')]
    if include_supply_z:
        Z_cols = [prod[c].to_numpy(float) for c in demand_cols + supply_cols + ADD_X_TO_Z]
    else:
        Z_cols = [prod[c].to_numpy(float) for c in demand_cols + ADD_X_TO_Z]
    Z = np.column_stack(Z_cols)

    # RC feature matrix B in RC_ORDER
    B_cols = []
    for c in RC_ORDER:
        if c not in prod.columns:
            raise KeyError(f"Missing RC column '{c}' in products CSV")
        B_cols.append(prod[c].to_numpy(float))
    B = np.column_stack(B_cols)

    # Agents: nodes0..nodes4 -> 5 normals; we need 6 dims (air is zero variance)
    node_cols = [c for c in ag.columns if c.startswith('nodes')]
    node_cols = sorted(node_cols, key=lambda s: int(s.replace('nodes','')))
    nodes = ag[node_cols].to_numpy(float)
    M = nodes.shape[0]
    if nodes.shape[1] < 5:
        raise ValueError("Expected at least 5 node columns (nodes0..nodes4)")

    # Map 5 nodes to the 5 nonzero-variance dims of Sigma; 'air' (index 1) gets zeros
    # Nonzero var indices = [0,2,3,4,5]
    agents_nodes = np.zeros((M, 6))
    agents_nodes[:, 0] = nodes[:, 0]   # hpwt
    agents_nodes[:, 2] = nodes[:, 1]   # mpd
    agents_nodes[:, 3] = nodes[:, 2]   # space
    agents_nodes[:, 4] = nodes[:, 3]   # prices
    agents_nodes[:, 5] = nodes[:, 4]   # mpg

    # Weights (normalize to sum to 1)
    if 'weights' in ag.columns:
        w = ag['weights'].to_numpy(float)
        w = np.clip(w, 0.0, None)
        s = w.sum()
        agents_w = w / s if s > 0 else np.full(M, 1.0/M)
    else:
        agents_w = np.full(M, 1.0/M)

    return DataCSV(
        shares=shares, prices=prices, X1=X1, Z=Z, B=B, market=mkt,
        agents_nodes=agents_nodes, agents_w=agents_w
    )

# --------------------------
# Dynamic blocks (variable J_t across markets)
# --------------------------

def estimate_lambda_and_varpsi(w: np.ndarray) -> Tuple[np.ndarray, float]:
    Y = w[1:]
    X = np.column_stack([np.ones_like(Y), w[:-1]])
    XtX = X.T @ X
    XtY = X.T @ Y
    lam = solve(XtX, XtY)
    resid = Y - X @ lam
    varPsi = float(resid @ resid / max(len(Y) - 2, 1))
    return lam, varPsi


def build_wgrid(w: np.ndarray, varPsi: float, S: int) -> np.ndarray:
    pad = 2.575829 * math.sqrt(max(varPsi, 1e-12))
    return np.linspace(float(w.min()) - pad, float(w.max()) + pad, S)


def trans_prob_matrix(wgrid: np.ndarray, lam: np.ndarray, varPsi: float) -> np.ndarray:
    cond = lam[0] + lam[1] * wgrid[:, None]
    dif = wgrid[None, :] - cond
    W = np.exp(-0.5 * (dif * dif) / max(varPsi, 1e-12))
    W /= W.sum(axis=1, keepdims=True)
    return W


def bellman_operator(v_in: np.ndarray, wgrid: np.ndarray, W: np.ndarray) -> np.ndarray:
    v0 = BETA * (W @ v_in)
    return np.log1p(np.exp(wgrid - v0)) + v0


def nfp_bellman(v0: np.ndarray, wgrid: np.ndarray, W: np.ndarray, tol: float, max_it: int) -> np.ndarray:
    v = v0.copy()
    for _ in range(max_it):
        v_new = bellman_operator(v, wgrid, W)
        if np.max(np.abs(v_new - v)) <= tol:
            v = v_new
            break
        v = v_new
    return v


def expected_value_at_w(v: np.ndarray, w: np.ndarray, wgrid: np.ndarray, lam: np.ndarray, varPsi: float) -> np.ndarray:
    cond = lam[0] + lam[1] * w[:, None]
    dif = wgrid[None, :] - cond
    W = np.exp(-0.5 * (dif * dif) / max(varPsi, 1e-12))
    W /= W.sum(axis=1, keepdims=True)
    return W @ v

# --------------------------
# BLP contraction with dynamic outside option (variable J_t)
# --------------------------

def compute_w_series(expDelta: np.ndarray, expMu: np.ndarray, groups: List[np.ndarray]) -> np.ndarray:
    # For each market t, w_t = log(sum_j expDelta_j * expMu_j)
    T = len(groups)
    w = np.zeros(T)
    for t in range(T):
        idx = groups[t]
        w[t] = np.log(np.clip((expDelta[idx] * expMu[idx]).sum(), 1e-300, None))
    return w

# --- Aggregate-state helpers (GR2012-style) ---

def compute_expMu_bar(B: np.ndarray, agents_nodes: np.ndarray, sigma_diag: np.ndarray, agents_w: np.ndarray) -> np.ndarray:
    """Weighted average of exp(mu_i) across draws i: expMu_bar[n] = sum_i w_i * exp(B_n @ (sigma_diag * nodes_i))."""
    coefs = agents_nodes * sigma_diag[None, :]        # (M,K2)
    expMu_NM = np.exp(B @ coefs.T)                    # (N,M)
    return expMu_NM @ agents_w                        # (N,)


def compute_w_series_aggregate(expDelta: np.ndarray, expMu_bar: np.ndarray, groups: List[np.ndarray]) -> np.ndarray:
    T = len(groups)
    w = np.zeros(T)
    for t in range(T):
        idx = groups[t]
        w[t] = np.log(np.clip((expDelta[idx] * expMu_bar[idx]).sum(), 1e-300, None))
    return w


def _accumulate_shares(expDelta: np.ndarray, expMu_i: np.ndarray, EV_next: np.ndarray,
                       groups: List[np.ndarray], w_i: float, ms_pred: np.ndarray,
                       entry_init: str) -> None:
    """GR2012 steady-flow share accumulation for a single consumer type i.

    active_t = mass of type-i non-adopters at the start of period t.
    Recursion: active_{t+1} = 1 + active_t * outside_t / den_t   (unit entry per period).
    Contribution to predicted share of j in t: w_i * active_t * num_j / den_t.
    """
    T = len(groups)
    if entry_init == 'stationary':
        # Under stationarity with unit entry per period, the ergodic active mass is
        # 1 / (1 - mean exit rate). We initialize with a one-step approximation using
        # period-0 exit rate to stay conservative; refined by the recursion thereafter.
        idx0 = groups[0]
        num0 = expDelta[idx0] * expMu_i[idx0]
        outside0 = math.exp(BETA * EV_next[0])
        den0 = num0.sum() + outside0
        exit0 = 1.0 - outside0 / den0 if den0 > 0 else 1.0
        active = 1.0 / max(exit0, 1e-8)
    else:
        active = 1.0
    for t in range(T):
        idx = groups[t]
        num = expDelta[idx] * expMu_i[idx]
        outside = math.exp(BETA * EV_next[t])
        den = num.sum() + outside
        if den <= 0:
            continue
        ms_pred[idx] += w_i * active * (num / den)
        if t < T - 1:
            active = 1.0 + active * outside / den


def _flatten_groups(groups: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    sizes = np.array([g.size for g in groups], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
    indices = np.concatenate(groups).astype(np.int64) if groups else np.empty(0, dtype=np.int64)
    return offsets, indices


def blp_dynamic_map(expDelta: np.ndarray, v_init: np.ndarray, sigma_diag: np.ndarray, data: DataCSV,
                     tol_bellman: float, entry_init: str = 'stationary') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-draw state version (one Bellman per draw i) — GR2012 IVS-faithful.
    Returns (expDelta_out, v_out, ms_pred). Uses Rust backend when available.
    """
    if _HAS_RUST:
        offsets, indices = _flatten_groups(data.market.groups)
        ms_pred, v_out = _rs.blp_dynamic_map_rust(
            np.ascontiguousarray(expDelta, dtype=np.float64),
            np.ascontiguousarray(data.B, dtype=np.float64),
            np.ascontiguousarray(data.agents_nodes, dtype=np.float64),
            np.ascontiguousarray(data.agents_w, dtype=np.float64),
            np.ascontiguousarray(sigma_diag, dtype=np.float64),
            offsets, indices,
            np.ascontiguousarray(v_init, dtype=np.float64),
            float(BETA), float(tol_bellman), int(MAX_IT_BELLMAN), int(v_init.shape[1]),
            entry_init,
        )
        expDelta_out = expDelta * (data.shares / np.clip(ms_pred, 1e-300, None))
        return expDelta_out, v_out, ms_pred
    if _HAS_NUMBA:
        offsets, indices = _flatten_groups(data.market.groups)
        ms_pred, v_out = _nb_map(
            np.ascontiguousarray(expDelta, dtype=np.float64),
            np.ascontiguousarray(data.B, dtype=np.float64),
            np.ascontiguousarray(data.agents_nodes, dtype=np.float64),
            np.ascontiguousarray(data.agents_w, dtype=np.float64),
            np.ascontiguousarray(sigma_diag, dtype=np.float64),
            offsets, indices,
            np.ascontiguousarray(v_init, dtype=np.float64),
            float(BETA), float(tol_bellman), int(MAX_IT_BELLMAN), int(v_init.shape[1]),
            entry_init == 'stationary',
        )
        expDelta_out = expDelta * (data.shares / np.clip(ms_pred, 1e-300, None))
        return expDelta_out, v_out, ms_pred

    N, M = data.N, data.agents_nodes.shape[0]
    T = data.T
    S = v_init.shape[1]

    ms_pred = np.zeros(N)
    v_out = np.zeros_like(v_init)

    # Pre-construct EV multipliers: coefs_i = sigma_diag * nodes_i
    coefs = data.agents_nodes * sigma_diag[None, :]

    for i in range(M):
        # expMu for all products: exp(B @ coefs_i)
        mu_i = data.B @ coefs[i, :]
        expMu_i = np.exp(mu_i)

        # Inclusive value series across markets for this i
        w = compute_w_series(expDelta, expMu_i, data.market.groups)
        lam, varPsi = estimate_lambda_and_varpsi(w)
        wgrid = build_wgrid(w, varPsi, S)
        W = trans_prob_matrix_stable(wgrid, lam, varPsi)
        v_i = nfp_bellman(v_init[i, :], wgrid, W, tol_bellman, MAX_IT_BELLMAN)
        v_out[i, :] = v_i
        EV_next = expected_value_at_w_stable(v_i, w, wgrid, lam, varPsi)

        _accumulate_shares(expDelta, expMu_i, EV_next, data.market.groups,
                           float(data.agents_w[i]), ms_pred, entry_init)

    # Fixed-point update: expDelta <- expDelta * (ms_obs / ms_pred)
    expDelta_out = expDelta * (data.shares / np.clip(ms_pred, 1e-300, None))
    return expDelta_out, v_out, ms_pred

def trans_prob_matrix_stable(wgrid, lam, varPsi):
    varPsi = float(max(varPsi, VARPSI_FLOOR))
    cond = lam[0] + lam[1] * wgrid[:, None]     # (S,1)
    dif  = wgrid[None, :] - cond                # (S,S)
    logits = -0.5 * (dif * dif) / varPsi
    logits -= logits.max(axis=1, keepdims=True)
    W = np.exp(logits)
    s = W.sum(axis=1, keepdims=True)

    # --- FIX: row-wise boolean mask (S,), then index rows
    row_bad = (~np.isfinite(s)).ravel() | (s.ravel() <= 0)
    if np.any(row_bad):
        jstar = np.argmin(np.abs(wgrid[None, :] - cond), axis=1)  # (S,)
        rows = np.nonzero(row_bad)[0]
        W[rows, :] = 0.0
        W[rows, jstar[rows]] = 1.0
        s = W.sum(axis=1, keepdims=True)

    return W / s


def expected_value_at_w_stable(v, w, wgrid, lam, varPsi):
    varPsi = float(max(varPsi, VARPSI_FLOOR))
    cond = lam[0] + lam[1] * w[:, None]         # (T,1)
    dif  = wgrid[None, :] - cond                # (T,S)
    logits = -0.5 * (dif * dif) / varPsi
    logits -= logits.max(axis=1, keepdims=True)
    W = np.exp(logits)
    s = W.sum(axis=1, keepdims=True)

    # --- FIX: row-wise boolean mask (T,), then index rows
    row_bad = (~np.isfinite(s)).ravel() | (s.ravel() <= 0)
    if np.any(row_bad):
        jstar = np.argmin(np.abs(wgrid[None, :] - cond), axis=1)  # (T,)
        rows = np.nonzero(row_bad)[0]
        W[rows, :] = 0.0
        W[rows, jstar[rows]] = 1.0
        s = W.sum(axis=1, keepdims=True)

    W /= s
    return W @ v



def blp_dynamic_map_aggregate(expDelta: np.ndarray, v_init: np.ndarray, sigma_diag: np.ndarray, data: DataCSV,
                               tol_bellman: float, entry_init: str = 'stationary') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Approximate aggregate-state version — NOT GR2012 IVS.
    Uses E_i[exp(mu_i)] as a representative consumer to form a single inclusive value
    and solves ONE Bellman. This is a computational shortcut; the GR2012-faithful
    branch is `blp_dynamic_map`.
    - Estimate ONE AR(1) on the aggregate inclusive value series
    - Solve ONE Bellman for v(w)
    - Reuse the same EV_next across all draws for choice probs
    Returns (expDelta_out, v_out, ms_pred).
    """
    N, M = data.N, data.agents_nodes.shape[0]
    T = data.T
    S = v_init.shape[1]

    # 1) Aggregate inclusive value series using expMu_bar
    expMu_bar = compute_expMu_bar(data.B, data.agents_nodes, sigma_diag, data.agents_w)  # (N,)
    w = compute_w_series_aggregate(expDelta, expMu_bar, data.market.groups)               # (T,)

    # 2) Transition and single value function v(w)
    lam, varPsi = estimate_lambda_and_varpsi(w)
    wgrid = build_wgrid(w, varPsi, S)
    W = trans_prob_matrix_stable(wgrid, lam, varPsi)
    
    v_common = nfp_bellman(v_init[0, :], wgrid, W, tol_bellman, MAX_IT_BELLMAN)
    EV_next = expected_value_at_w_stable(v_common, w, wgrid, lam, varPsi)

    # 3) Compute shares with common outside option for all i
    ms_pred = np.zeros(N)
    for i in range(M):
        mu_i = data.B @ (data.agents_nodes[i, :] * sigma_diag)
        expMu_i = np.exp(mu_i)
        _accumulate_shares(expDelta, expMu_i, EV_next, data.market.groups,
                           float(data.agents_w[i]), ms_pred, entry_init)

    # 4) Fixed-point update
    expDelta_out = expDelta * (data.shares / np.clip(ms_pred, 1e-300, None))

    # Tile v_common to keep shape compatible with callers
    v_out = np.tile(v_common, (M, 1))
    return expDelta_out, v_out, ms_pred


def run_nfp_delta(sigma_diag: np.ndarray, data: DataCSV, tol_blp: float, tol_bellman: float,
                   aggregate_state: bool = False, entry_init: str = 'stationary') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nested fixed point on delta.
    Note: observed `data.shares` must be purchases-per-period / potential-buyer-population M_t
    (GR2012 §4 convention). Predicted shares use the steady-flow cohort recursion with unit
    entry per period when entry_init='stationary'; entry_init='fresh' reproduces the legacy
    single-cohort behavior.
    """
    # Outside share per market
    ms0 = np.zeros(data.T)
    for t, idx in enumerate(data.market.groups):
        ms0[t] = max(1.0 - float(data.shares[idx].sum()), 1e-8)

    # Starting values: expDelta = ms / ms0_t
    expDelta = np.zeros(data.N)
    for t, idx in enumerate(data.market.groups):
        expDelta[idx] = data.shares[idx] / ms0[t]

    v = np.zeros((data.agents_nodes.shape[0], GRID_S))

    dist = np.inf
    it = 0
    map_fn = blp_dynamic_map_aggregate if aggregate_state else blp_dynamic_map
    while dist > tol_blp and it < 5000:
        expDelta_new, v_new, ms_pred = map_fn(expDelta, v, sigma_diag, data, tol_bellman, entry_init)
        ratio = np.maximum(expDelta, 1e-300) / np.maximum(expDelta_new, 1e-300)
        dist = float(np.max(np.abs(np.log(ratio))))
        expDelta, v = expDelta_new, v_new
        it += 1
    delta = np.log(np.clip(expDelta, 1e-300, None))
    return delta, v, ms_pred

# --------------------------
# GMM (one- and two-step)
# --------------------------

def _stable_inv(A: np.ndarray, pinv_tol: float = 1e-10, ridge: float = 0.0) -> np.ndarray:
    """SPD inverse with Cholesky; falls back to pinv on failure. Symmetrizes and optionally
    ridges for numerical stability."""
    A = 0.5 * (A + A.T)
    if ridge > 0:
        A = A + ridge * np.eye(A.shape[0])
    try:
        return cholesky_inverse_sym(A)
    except Exception:
        return np.linalg.pinv(A, rcond=pinv_tol)


def build_projection(X1: np.ndarray, Z: np.ndarray, W: np.ndarray, *,
                     pinv_tol: float = 1e-10, ridge: float = 0.0) -> np.ndarray:
    """Given GMM weight W (L,L), return projection P such that theta1 = P @ delta.
       P = (X1'Z W Z'X1)^{-1} X1'Z W Z'."""
    XZ = X1.T @ Z
    XZW = XZ @ W
    A = XZW @ XZ.T
    Ainv = _stable_inv(A, pinv_tol=pinv_tol, ridge=ridge)
    return Ainv @ XZW @ Z.T


def efficient_weight(Z: np.ndarray, resid: np.ndarray, *, pinv_tol: float = 1e-10,
                     ridge: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Heteroskedasticity-robust efficient weight for step 2.
    Returns (W_eff, Omega) where Omega = Z' diag(eps^2) Z / n  and  W_eff = Omega^{-1}.
    """
    n = Z.shape[0]
    Zr = Z * resid[:, None]
    Omega = (Zr.T @ Zr) / n
    W_eff = _stable_inv(Omega, pinv_tol=pinv_tol, ridge=ridge)
    return W_eff, Omega


def precompute_XZPHIZXZ(X1: np.ndarray, Z: np.ndarray, *, pinv_tol: float = 1e-10, ridge: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Robustly compute invPHI=(Z'Z)^{-1} (or its pseudo-inverse) and
    XZPHIZXZ = ig[(X'Z W Z'X)^{-1} X'Z W Z'ig] with W = invPHI.
    Falls back to SVD-based pseudo-inverses if matrices are near-singular and
    optionally adds a small ridge to stabilize inversions.
    """
    # PHI = Z'Z
    PHI = Z.T @ Z
    if ridge > 0:
        PHI = PHI + ridge * np.eye(PHI.shape[0])
    # Try Cholesky; if it fails, use SVD pinv on Z to build inv(Z'Z)
    try:
        invPHI = cholesky_inverse_sym(PHI)
    except Exception:
        # SVD of Z for a stable (Z'Z)^+ = V diag(1/s^2) V'
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        s2 = s * s
        cutoff = pinv_tol * (s2.max() if s2.size else 1.0)
        inv_s2 = np.where(s2 > cutoff, 1.0 / s2, 0.0)
        invPHI = (Vt.T * inv_s2) @ Vt

    XZ = X1.T @ Z
    ZX = XZ.T
    XZPHI = XZ @ invPHI
    XZPHIZX = XZPHI @ ZX
    # Symmetrize and ridge-stabilize the K1xK1 block before inversion
    XZPHIZX = 0.5 * (XZPHIZX + XZPHIZX.T) + (ridge * np.eye(XZPHIZX.shape[0]))
    try:
        XZPHIZXinv = cholesky_inverse_sym(XZPHIZX)
    except Exception:
        XZPHIZXinv = np.linalg.pinv(XZPHIZX, rcond=pinv_tol)

    XZPHIZXZ = XZPHIZXinv @ XZPHI @ Z.T
    return invPHI, XZPHIZXZ


def two_step_gmm(data: 'DataCSV', sigma0: np.ndarray, bounds, tol_blp: float, tol_bellman: float,
                 *, aggregate_state: bool = False, entry_init: str = 'stationary',
                 print_every: int = 1, maxiter: int = 200, ftol: float = 1e-6,
                 se_rel_eps: float = 1e-4):
    """Run two-step GMM with Hansen J-test and sandwich standard errors.

    Returns a dict with sigma1, sigma2, theta1_1, theta1_2, obj1, obj2, J_stat, J_pvalue,
    se_sigma, se_theta1, and the step-2 weight W_eff.
    """
    from scipy.optimize import minimize
    from scipy.stats import chi2

    # Step 1: W = (Z'Z)^{-1}
    W1 = _stable_inv(data.Z.T @ data.Z)
    proj1 = build_projection(data.X1, data.Z, W1)

    def obj_with(W, proj):
        def f(sigma):
            delta, _, _ = run_nfp_delta(sigma, data, tol_blp, tol_bellman,
                                        aggregate_state=aggregate_state, entry_init=entry_init)
            theta1 = proj @ delta
            resid = delta - data.X1 @ theta1
            g = data.Z.T @ resid
            return float(g.T @ W @ g)
        return f

    print("[GMM] step 1: W = (Z'Z)^-1")
    counter = {'n': 0}
    def wrap(f):
        def g(s):
            v = f(s); counter['n'] += 1
            if print_every and counter['n'] % print_every == 0:
                print(f"  f={counter['n']:3d}  J={v:.6e}  sigma={np.asarray(s)}")
            return v
        return g

    res1 = minimize(wrap(obj_with(W1, proj1)), sigma0, method='L-BFGS-B',
                    bounds=bounds, options={'maxiter': maxiter, 'ftol': ftol})
    sigma1 = res1.x
    delta1, _, _ = run_nfp_delta(sigma1, data, tol_blp, tol_bellman,
                                 aggregate_state=aggregate_state, entry_init=entry_init)
    theta1_1 = proj1 @ delta1
    resid1 = delta1 - data.X1 @ theta1_1

    # Step 2: W_eff from step-1 residuals
    print("\n[GMM] step 2: W = (Z' diag(eps^2) Z / n)^-1")
    W2, Omega_hat = efficient_weight(data.Z, resid1)
    proj2 = build_projection(data.X1, data.Z, W2)
    counter['n'] = 0
    res2 = minimize(wrap(obj_with(W2, proj2)), sigma1, method='L-BFGS-B',
                    bounds=bounds, options={'maxiter': maxiter, 'ftol': ftol})
    sigma2 = res2.x
    delta2, _, ms_pred2 = run_nfp_delta(sigma2, data, tol_blp, tol_bellman,
                                        aggregate_state=aggregate_state, entry_init=entry_init)
    theta1_2 = proj2 @ delta2
    resid2 = delta2 - data.X1 @ theta1_2

    # Hansen J: at efficient weight, J ~ chi^2(L - K_theta)
    n = data.N
    g2_mean = (data.Z.T @ resid2) / n
    J_stat = float(n * g2_mean.T @ W2 @ g2_mean)
    df = max(data.L - (sigma2.size + theta1_2.size), 1)
    J_p = float(1.0 - chi2.cdf(J_stat, df))

    # Sandwich SEs: theta = [sigma; theta1], moments g_i(theta) = z_i (delta_i(sigma) - x_i' theta1)
    # G = (1/n) dg/dtheta. Columns: ddelta/dsigma (numerical), -X1 (analytical).
    Ks = sigma2.size
    K1 = theta1_2.size
    # Numerical derivative of delta wrt sigma via central differences
    ddelta = np.zeros((data.N, Ks))
    for k in range(Ks):
        h = max(1e-6, se_rel_eps * max(1.0, abs(sigma2[k])))
        sp = sigma2.copy(); sp[k] += h
        sm = sigma2.copy(); sm[k] -= h
        dp, _, _ = run_nfp_delta(sp, data, tol_blp, tol_bellman,
                                 aggregate_state=aggregate_state, entry_init=entry_init)
        dm, _, _ = run_nfp_delta(sm, data, tol_blp, tol_bellman,
                                 aggregate_state=aggregate_state, entry_init=entry_init)
        ddelta[:, k] = (dp - dm) / (2.0 * h)

    # G_sigma = (1/n) Z' ddelta   (L x Ks)
    # G_theta1 = -(1/n) Z' X1      (L x K1)
    G = np.hstack([(data.Z.T @ ddelta) / n, -(data.Z.T @ data.X1) / n])
    # Avar: (G'WG)^{-1} G' W Omega W G (G'WG)^{-1} / n
    GWG = G.T @ W2 @ G
    GWG_inv = _stable_inv(GWG)
    meat = G.T @ W2 @ Omega_hat @ W2 @ G
    avar = GWG_inv @ meat @ GWG_inv / n
    se = np.sqrt(np.clip(np.diag(avar), 0.0, None))
    se_sigma = se[:Ks]
    se_theta1 = se[Ks:]

    return {
        'sigma1': sigma1, 'sigma2': sigma2,
        'theta1_1': theta1_1, 'theta1_2': theta1_2,
        'obj1': float(res1.fun), 'obj2': float(res2.fun),
        'J_stat': J_stat, 'J_df': df, 'J_pvalue': J_p,
        'se_sigma': se_sigma, 'se_theta1': se_theta1,
        'W2': W2, 'Omega': Omega_hat,
        'delta2': delta2, 'ms_pred2': ms_pred2,
        'avar': avar,
    }


def gmm_objective_sigma(sigma_diag: np.ndarray, data: DataCSV, invPHI: np.ndarray, XZPHIZXZ: np.ndarray,
                        tol_blp: float, tol_bellman: float, aggregate_state: bool = False,
                        entry_init: str = 'stationary') -> float:
    delta, _, _ = run_nfp_delta(sigma_diag, data, tol_blp, tol_bellman,
                                aggregate_state=aggregate_state, entry_init=entry_init)
    theta1 = XZPHIZXZ @ delta
    resid = delta - data.X1 @ theta1
    g = data.Z.T @ resid
    obj = float(g.T @ (invPHI @ g))
    return obj

# --------------------------
# Diagnostics helpers (for verbose reporting)
# --------------------------

def numerical_grad(fun, x, rel_eps: float = 1e-4, abs_eps: float = 1e-6,
                   max_workers: int = None) -> np.ndarray:
    """Central-difference gradient of a scalar function at x, parallelized.

    Each of the 2*len(x) perturbed evaluations runs in its own thread. The Rust
    backend releases the GIL during its inner loop, so threads actually parallelize.
    """
    x = np.asarray(x, dtype=float)
    hs = np.array([max(abs_eps, rel_eps * max(1.0, abs(xk))) for xk in x])
    jobs = []
    for k in range(x.size):
        xp = x.copy(); xp[k] += hs[k]
        xm = x.copy(); xm[k] -= hs[k]
        jobs.append(xp); jobs.append(xm)
    workers = max_workers or min(len(jobs), 8)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        vals = list(ex.map(fun, jobs))
    g = np.zeros_like(x)
    for k in range(x.size):
        g[k] = (vals[2 * k] - vals[2 * k + 1]) / (2.0 * hs[k])
    return g


def compute_moment_stats(delta: np.ndarray, theta1: np.ndarray, data: DataCSV, invPHI: np.ndarray) -> Tuple[float, float, float, float]:
    """Return (J, ||g||_2, ||g||_inf, ||resid||_2) where g = Z'(delta - X1 theta1)."""
    resid = delta - data.X1 @ theta1
    g = data.Z.T @ resid
    J = float(g.T @ (invPHI @ g))
    g2 = float(np.linalg.norm(g))
    ginf = float(np.max(np.abs(g)))
    r2 = float(np.linalg.norm(resid))
    return J, g2, ginf, r2


def share_error_stats(ms_obs: np.ndarray, ms_pred: np.ndarray) -> Tuple[float, float, float]:
    """Return (max_abs_err, mean_abs_err, rmse) across all products."""
    err = ms_obs - ms_pred
    mae = float(np.mean(np.abs(err)))
    mx = float(np.max(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    return mx, mae, rmse

# --------------------------
# CLI
# --------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--use-csv', action='store_true', help='read /mnt/data/blp_products.csv and blp_agents.csv')
    ap.add_argument('--products', type=str, default='/mnt/data/blp_products.csv')
    ap.add_argument('--agents', type=str, default='/mnt/data/blp_agents.csv')
    ap.add_argument('--tol-blp', type=float, default=1e-3)
    ap.add_argument('--tol-bellman', type=float, default=1e-5)
    ap.add_argument('--include-supply-z', action='store_true', help='include supply-side instruments in Z (only if supply moments present)')
    ap.add_argument('--sigma-diag', type=float, nargs=6, default=[3.612, 0.0, 4.628, 1.818, 1.050, 2.056])
    ap.add_argument('--fix-air', action='store_true', help='keep the second variance (air) fixed at 0')
    ap.add_argument('--no-opt', action='store_true', help='evaluate objective at given sigma without optimizing')
    ap.add_argument('--approx-aggregate-state', '--aggregate-state', dest='aggregate_state', action='store_true',
                    help='APPROXIMATION (not GR2012 IVS): use one aggregate inclusive-value state and one Bellman per BLP iter. --aggregate-state is a deprecated alias.')
    ap.add_argument('--entry-init', choices=['stationary', 'fresh'], default='stationary',
                    help='GR2012 steady-flow entry (stationary, default) or legacy single-cohort (fresh).')
    ap.add_argument('--two-step', action='store_true',
                    help='Run two-step efficient GMM with Hansen J-test and sandwich standard errors.')
    ap.add_argument('--print-every', type=int, default=1, help='print objective each k-th evaluation (1 = every)')
    args = ap.parse_args()

    if not args.use_csv:
        raise SystemExit('This run mode expects --use-csv; the old txt loader is disabled in this build.')

    data = load_from_csv(args.products, args.agents, include_supply_z=args.include_supply_z)
    invPHI, XZPHIZXZ = precompute_XZPHIZXZ(data.X1, data.Z)

    sigma0 = np.array(args.sigma_diag, dtype=float)

    # Bounds: nonnegative std devs; keep air at 0 if requested
    bnds = []
    for k in range(6):
        if args.fix_air and k == 1:
            bnds.append((0.0, 0.0))
        else:
            bnds.append((0.0, 10.0))

    def obj(sdiag):
        sdiag = np.asarray(sdiag)
        return gmm_objective_sigma(sdiag, data, invPHI, XZPHIZXZ, args.tol_blp, args.tol_bellman,
                                   aggregate_state=args.aggregate_state, entry_init=args.entry_init)

    if args.no_opt:
        J0 = obj(sigma0)
        delta0, _, ms_pred0 = run_nfp_delta(sigma0, data, args.tol_blp, args.tol_bellman,
                                            aggregate_state=args.aggregate_state, entry_init=args.entry_init)
        theta10 = XZPHIZXZ @ delta0
        grad0 = numerical_grad(obj, sigma0)
        mx, mae, rmse = share_error_stats(data.shares, ms_pred0)
        J, g2, ginf, r2 = compute_moment_stats(delta0, theta10, data, invPHI)
        at_bound = [
            ('LB' if abs(sigma0[k] - bnds[k][0]) < 1e-8 else 'UB' if abs(sigma0[k] - bnds[k][1]) < 1e-8 else '-')
            for k in range(6)
        ]
        print('=== Dynamic BLP (CSV) diagnostics at provided sigma ===')
        print('sigma (diag):', sigma0, '| bound hits:', at_bound)
        print(f'Objective J(sigma): {J0:.6e}  ||grad J||_inf≈{np.max(np.abs(grad0)):.3e}  ||grad J||_2≈{np.linalg.norm(grad0):.3e}')
        print(f'Moments: J={J:.6e}  ||g||_2={g2:.3e}  ||g||_inf={ginf:.3e}  ||resid||_2={r2:.3e}')
        print(f'Share error: max={mx:.3e}  MAE={mae:.3e}  RMSE={rmse:.3e}')
        print('theta1 (given sigma):', theta10)
        return

    if args.two_step:
        result = two_step_gmm(
            data, sigma0, bnds, args.tol_blp, args.tol_bellman,
            aggregate_state=args.aggregate_state, entry_init=args.entry_init,
            print_every=int(args.print_every),
        )
        print('\n=== Two-step GMM results ===')
        for k, (s1, s2, se) in enumerate(zip(result['sigma1'], result['sigma2'], result['se_sigma'])):
            print(f'  sigma[{k}]   step1={s1:+.4f}   step2={s2:+.4f}   SE={se:.4f}')
        print()
        for k, (t1, t2, se) in enumerate(zip(result['theta1_1'], result['theta1_2'], result['se_theta1'])):
            print(f'  theta1[{k}]  step1={t1:+.4f}   step2={t2:+.4f}   SE={se:.4f}')
        print(f"\nObjective step1 = {result['obj1']:.6e}   step2 = {result['obj2']:.6e}")
        print(f"Hansen J = {result['J_stat']:.4f}  df = {result['J_df']}  p-value = {result['J_pvalue']:.4f}")
        return

    # Wrap objective to print progress
    eval_counter = {'n': 0}
    def obj_wrapped(s):
        val = obj(s)
        eval_counter['n'] += 1
        if eval_counter['n'] % max(1, int(args.print_every)) == 0:
            s = np.asarray(s)
            print(f"f_eval={eval_counter['n']:3d}  J={val:.6e}  sigma={s}")
        return val

    res = minimize(obj_wrapped, sigma0, method='L-BFGS-B', bounds=bnds,
                   options={'maxiter': 200, 'ftol': 1e-6})

    sigma_hat = res.x
    obj_val = res.fun

    # Recover delta and theta1 at optimum and diagnostics
    delta_hat, _, ms_pred = run_nfp_delta(sigma_hat, data, args.tol_blp, args.tol_bellman,
                                          aggregate_state=args.aggregate_state, entry_init=args.entry_init)
    theta1_hat = XZPHIZXZ @ delta_hat
    grad_hat = numerical_grad(obj, sigma_hat)
    mx, mae, rmse = share_error_stats(data.shares, ms_pred)
    J, g2, ginf, r2 = compute_moment_stats(delta_hat, theta1_hat, data, invPHI)

    # Bound status per parameter
    at_bound = [
        ('LB' if abs(sigma_hat[k] - bnds[k][0]) < 1e-8 else 'UB' if abs(sigma_hat[k] - bnds[k][1]) < 1e-8 else '-')
        for k in range(6)
    ]

    print('=== Dynamic BLP (CSV) results ===')
    print('success         :', res.success, '| msg:', res.message)
    print('nit / nfev      :', res.nit, '/', res.nfev)
    print('sigma_hat (diag):', sigma_hat, '| bound hits:', at_bound)
    print(f'Objective J*    : {obj_val:.6e}')
    print(f'||grad J*||_inf : {np.max(np.abs(grad_hat)):.3e}  ||grad J*||_2: {np.linalg.norm(grad_hat):.3e}')
    print(f'Moments: J={J:.6e}  ||g||_2={g2:.3e}  ||g||_inf={ginf:.3e}  ||resid||_2={r2:.3e}')
    print(f'Share error     : max={mx:.3e}  MAE={mae:.3e}  RMSE={rmse:.3e}')
    print('theta1_hat      :', theta1_hat)

if __name__ == '__main__':
    main()
