"""Elasticity-profile lab: test price functional forms without running GMM.

WHAT THIS DOES
--------------
For each candidate price-utility function u_price(p, y, nu):

  1. Build mu_ij = (non-price random-coefficient utilities, held fixed at
     reference estimates) + u_price for every agent i and product j.
  2. Re-solve delta_jt by the BLP contraction so predicted shares equal the
     OBSERVED shares exactly, market by market.
  3. Compute own-price elasticities
     e_jj = -(p_j / s_j) * sum_i w_i (-du/dp)_ij s_ij (1 - s_ij).
  4. Calibrate the candidate's free level constant `a` (secant search on a
     3-year subset) so the share-weighted mean elasticity matches TARGET.
  5. Report median elasticities by price bin + a monotonicity flag.

Because shares are always fit exactly, the resulting elasticity-vs-price
profile is a property of the FUNCTIONAL FORM, not of estimation noise. This
answers "what pattern *can* this family express on my data?" in about a
minute per candidate, instead of a 1.5h GMM run. It is how the V shape was
diagnosed (linear-price families cannot keep cars below ~0.3M NOK elastic,
because agent incomes are floored at ~0.22M NOK) and how the log-price
alternatives were selected.

WHAT IT DOES NOT DO
-------------------
- It does not estimate anything: the level is calibrated, the tilt
  parameters are whatever you type. GMM may choose a different tilt.
- CRITICAL BLIND SPOT (learned the hard way, 2026-07-29): the lab
  CALIBRATES the level to the target, which hands every candidate a
  freedom that GMM does not. A one-parameter family whose single
  parameter must set BOTH the level and the tilt can therefore screen
  beautifully and still fail in estimation. Verified example:
  alpha_i = pi / y_i on -ln(p) screens as a clean monotone decline
  (-5.1 -> -2.2), but its mean elasticity is pinned at about -1.72 * pi
  with the tilt frozen at the 1/y shape, so it cannot be steep and high
  at once; estimated, GMM chose pi ~ 0.89, i.e. mean elasticity -1.8 and
  implied Lerner indices of 0.43-0.78 (implausible margins), losing to
  the two- and three-parameter versions on the GMM objective
  (671 vs 544 vs 526). RULE: before trusting a screening pass, check the
  family has a level parameter that is free of the tilt parameters
  (i.e. at least two), or expect the level to be whatever the tilt
  implies.
- Non-price heterogeneity (sigma on 1/EV/SUV/pow) is held at reference
  estimates; a very different candidate could shift those in estimation.
- No supply side: this is a demand-side shape check only.

HOW TO ADD YOUR OWN CANDIDATE
-----------------------------
Add an entry to CANDIDATES below. A candidate is a function make(a) that
returns fn(p, y, nu) -> (u_price, du_dp), where
    p  : (J,) product prices in million NOK
    y  : (I,) agent incomes in million NOK
    nu : (I,) the agents' price-node column (truncated chi-square(3))
    u_price : (J, I) price part of utility
    du_dp   : (J, I) its derivative with respect to price
and `a` is the level constant the lab calibrates for you. Follow any
existing entry as a template.

USAGE
-----
  python3 elasticity_profile_lab.py                       # run defaults
  python3 elasticity_profile_lab.py --list                # show candidates
  python3 elasticity_profile_lab.py --candidates logp_over_income,taylor2
  python3 elasticity_profile_lab.py --target -3.4 --plot profiles.png
  python3 elasticity_profile_lab.py --tastes ce_model

Requires sketch_products_national.csv / sketch_agents_national.csv (create
them with export_sketch_datasets.py).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reference non-price taste loadings (sigma diagonals on 1, EV, SUV, pow),
# from converged runs of this project. Chosen with --tastes.
# ---------------------------------------------------------------------------
TASTE_PROFILES = {
    # so_far_best_supply_side_with_2-Copy1 (linear price, quadratic income)
    "linear_price_model": {"1": 0.533, "EV": 1.29, "SUV": 0.244, "pow": 5.10},
    # constant-expenditure notebook, optimal-IV stage (sigma_pow collapsed)
    "ce_model": {"1": 3.316, "EV": 0.0, "SUV": 0.284, "pow": 0.0},
}

PRICE_BINS = [0, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, np.inf]
CALIBRATION_YEARS = (2012, 2016, 2019)


# ---------------------------------------------------------------------------
# Candidate price-utility families. Each is make(a) -> fn(p, y, nu).
# ---------------------------------------------------------------------------
def linear_income_exponent(pi1=-4.58, pi2=0.699):
    """Current linear-price family: alpha_i = exp(a + pi1*y + pi2*y^2)."""
    def make(a):
        def fn(p, y, nu):
            alpha = np.exp(a + pi1 * y + pi2 * y ** 2)
            u = alpha[None, :] * (-p[:, None])
            du = -np.broadcast_to(alpha[None, :], u.shape).copy()
            return u, du
        return fn
    return make


def linear_power_income(kappa=-1.0):
    """alpha_i = exp(a) * y^kappa on linear price (kappa=-1 is BLP's a/y)."""
    def make(a):
        def fn(p, y, nu):
            alpha = np.exp(a + kappa * np.log(y))
            u = alpha[None, :] * (-p[:, None])
            du = -np.broadcast_to(alpha[None, :], u.shape).copy()
            return u, du
        return fn
    return make


def linear_chi2_tail(scale=0.5):
    """alpha_i = exp(a + scale*nu) on linear price: fat one-sided tail."""
    def make(a):
        def fn(p, y, nu):
            alpha = np.exp(a + scale * nu)
            u = alpha[None, :] * (-p[:, None])
            du = -np.broadcast_to(alpha[None, :], u.shape).copy()
            return u, du
        return fn
    return make


def taylor2():
    """2nd-order expansion of BLP ln(y-p): -pi[(p/y) + (1/2)(p/y)^2]."""
    def make(a):
        pi = np.exp(a)
        def fn(p, y, nu):
            r = p[:, None] / y[None, :]
            u = -pi * (r + r ** 2 / 2)
            du = -pi * (1.0 / y[None, :] + p[:, None] / y[None, :] ** 2)
            return u, du
        return fn
    return make


def blp95_exact():
    """Exact BLP (1995) pi*ln(1 - p/y). Infeasible if p > max income."""
    def make(a):
        pi = np.exp(a)
        def fn(p, y, nu):
            ratio = p[:, None] / y[None, :]
            afford = ratio < 1 - 1e-9
            with np.errstate(divide="ignore", invalid="ignore"):
                u = np.where(
                    afford,
                    pi * np.log1p(-np.minimum(ratio, 1 - 1e-12)),
                    -np.inf,
                )
                du = np.where(afford, -pi / (y[None, :] - p[:, None]), 0.0)
            return u, du
        return fn
    return make


def logp_flat():
    """Constant-expenditure with a common coefficient: flat elasticities."""
    def make(a):
        alpha = np.exp(a)
        def fn(p, y, nu):
            u = alpha * (-np.log(p))[:, None] * np.ones((1, y.size))
            du = -alpha / p[:, None] * np.ones((1, y.size))
            return u, du
        return fn
    return make


def logp_over_income():
    """Model 6: u = -pi * ln(p) / y. One parameter, monotone declining."""
    def make(a):
        pi = np.exp(a)
        def fn(p, y, nu):
            alpha = pi / y
            u = alpha[None, :] * (-np.log(p))[:, None]
            du = -alpha[None, :] / p[:, None]
            return u, du
        return fn
    return make


def logp_exp_income(pi1=-1.2, pi2=0.0):
    """Models 7 / main CE: alpha_i = exp(a + pi1*y + pi2*y^2) on -ln p."""
    def make(a):
        def fn(p, y, nu):
            alpha = np.exp(a + pi1 * y + pi2 * y ** 2)
            u = alpha[None, :] * (-np.log(p))[:, None]
            du = -alpha[None, :] / p[:, None]
            return u, du
        return fn
    return make


CANDIDATES = {
    "baseline_linear": linear_income_exponent(),          # the V
    "linear_blp_1_over_y": linear_power_income(-1.0),     # opposite pattern
    "linear_chi2_tail": linear_chi2_tail(0.5),
    "taylor2": taylor2(),
    "blp95_exact": blp95_exact(),                         # infeasible here
    "logp_flat": logp_flat(),
    "logp_over_income": logp_over_income(),               # Model 6
    "logp_exp_linear": logp_exp_income(-1.2, 0.0),        # Model 7
    "logp_exp_quadratic": logp_exp_income(-3.733, 1.051), # estimated main CE
}
DEFAULT_RUN = [
    "baseline_linear", "linear_blp_1_over_y", "taylor2",
    "logp_flat", "logp_over_income", "logp_exp_linear", "logp_exp_quadratic",
]


# ---------------------------------------------------------------------------
# Engine.
# ---------------------------------------------------------------------------
def resolve_existing_path(*candidates):
    for candidate in candidates:
        candidate = Path(candidate)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"None of these paths exists: {[str(c) for c in candidates]}. "
        "Run export_sketch_datasets.py first."
    )


def load_markets(tastes):
    products = pd.read_csv(resolve_existing_path(
        "sketch_products_national.csv",
        "code_python/with_supply/sketch_products_national.csv",
    ))
    agents = pd.read_csv(resolve_existing_path(
        "sketch_agents_national.csv",
        "code_python/with_supply/sketch_agents_national.csv",
    ))
    cost_shifters = np.column_stack([
        np.log(products["length"].to_numpy(float)),
        np.log(products["pow"].to_numpy(float)),
        np.log(products["hp"].to_numpy(float)),
        np.log(products["weight_1000kg"].to_numpy(float)),
    ])
    markets = []
    for year, prod in products.groupby("market_ids"):
        ag = agents.loc[agents["market_ids"].eq(year)]
        markets.append({
            "year": int(year),
            "p": prod["prices"].to_numpy(float),
            "s_obs": prod["shares"].to_numpy(float),
            "x_lin": (
                tastes["1"] * ag["nodes0"].to_numpy(float)[None, :]
                + tastes["EV"] * np.outer(prod["EV"].to_numpy(float),
                                          ag["nodes2"].to_numpy(float))
                + tastes["SUV"] * np.outer(prod["SUV"].to_numpy(float),
                                           ag["nodes3"].to_numpy(float))
                + tastes["pow"] * np.outer(prod["pow"].to_numpy(float),
                                           ag["nodes4"].to_numpy(float))
            ),
            "w": ag["weights"].to_numpy(float),
            "y": ag["income_best"].to_numpy(float),
            "nu": ag["nodes1"].to_numpy(float),
            "firm_ids": prod["firm_ids"].to_numpy(),
            "cost_shifters": cost_shifters[prod.index.to_numpy()],
        })
    return markets


def supply_diagnostics(markets, fn):
    """Invert Bertrand FOCs at the candidate's calibrated demand.

    For each market, solve Delta @ eta = s with
    Delta[j, k] = -Ownership[j, k] * ds_k/dp_j, giving markups eta and
    implied marginal costs c = p - eta — the objects the supply-side GMM
    moments discipline. Reports cost positivity, Lerner indices by price
    group, and how well log costs are explained by the project's log cost
    shifters (year-demeaned R^2).
    """
    rows = []
    for market in markets:
        u_price, du_dp = fn(market["p"], market["y"], market["nu"])
        mu = market["x_lin"] + u_price
        delta = np.log(market["s_obs"]) - np.log(1 - market["s_obs"].sum())
        log_s_obs = np.log(market["s_obs"])
        for _ in range(4000):
            u = delta[:, None] + mu
            u_max = np.maximum(u.max(axis=0), 0.0)
            e = np.exp(u - u_max[None, :])
            s_ij = e / (np.exp(-u_max) + e.sum(axis=0))[None, :]
            s_pred = s_ij @ market["w"]
            diff = log_s_obs - np.log(s_pred)
            delta += diff
            if np.max(np.abs(diff)) < 1e-10:
                break
        # ds_k/dp_j = 1{j=k} sum_i B_ij - (B @ S')_{jk},  B_ij = w_i d_ij s_ij
        B = du_dp * s_ij * market["w"][None, :]
        jacobian = np.diag(B.sum(axis=1)) - B @ s_ij.T
        ownership = (
            market["firm_ids"][:, None] == market["firm_ids"][None, :]
        ).astype(float)
        markups = np.linalg.solve(-ownership * jacobian, s_pred)
        costs = market["p"] - markups
        rows.append(pd.DataFrame({
            "prices": market["p"],
            "lerner": markups / market["p"],
            "cost": costs,
            "shifters": list(market["cost_shifters"]),
            "year": market["year"],
        }))
    out = pd.concat(rows, ignore_index=True)

    positive = out["cost"] > 0
    lerner_groups = {
        "cheap<0.3": out.loc[out["prices"] <= 0.3, "lerner"].median(),
        "mid": out.loc[out["prices"].between(0.3, 0.7), "lerner"].median(),
        "expensive>0.7": out.loc[out["prices"] > 0.7, "lerner"].median(),
    }
    # Year-demeaned R^2 of log implied costs on the log cost shifters.
    valid = out.loc[positive].copy()
    log_cost = np.log(valid["cost"].to_numpy(float))
    shifters = np.vstack(valid["shifters"].to_numpy())
    years = valid["year"].to_numpy()
    for year in np.unique(years):
        mask = years == year
        log_cost[mask] -= log_cost[mask].mean()
        shifters[mask] -= shifters[mask].mean(axis=0)
    coef, *_ = np.linalg.lstsq(shifters, log_cost, rcond=None)
    residual = log_cost - shifters @ coef
    r_squared = 1.0 - residual.var() / log_cost.var()
    return {
        "share_nonpositive_costs": float((~positive).mean()),
        "lerner": lerner_groups,
        "cost_shifter_r2": float(r_squared),
    }


def market_elasticities(market, fn, tol):
    """Invert observed shares for delta, then return own elasticities."""
    u_price, du_dp = fn(market["p"], market["y"], market["nu"])
    mu = market["x_lin"] + u_price
    finite = np.isfinite(mu)
    if not finite.all():
        mu = np.where(finite, mu, -np.inf)
    delta = np.log(market["s_obs"]) - np.log(1 - market["s_obs"].sum())
    log_s_obs = np.log(market["s_obs"])
    error = np.inf
    for _ in range(4000):
        u = delta[:, None] + mu
        u_max = np.maximum(u.max(axis=0), 0.0)
        e = np.exp(u - u_max[None, :])
        s_ij = e / (np.exp(-u_max) + e.sum(axis=0))[None, :]
        s_pred = s_ij @ market["w"]
        with np.errstate(divide="ignore"):
            diff = log_s_obs - np.log(s_pred)
        if not np.isfinite(diff).all():
            return None, np.inf  # infeasible (some product unreachable)
        delta += diff
        error = np.max(np.abs(diff))
        if error < tol:
            break
    grad = ((-du_dp) * s_ij * (1 - s_ij)) @ market["w"]
    return -(market["p"] / s_pred) * grad, error


def mean_elasticity(markets, fn):
    values = []
    for market in markets:
        elasticities, error = market_elasticities(market, fn, 1e-8)
        if elasticities is None:
            return np.nan
        values.append(np.average(elasticities, weights=market["s_obs"]))
    return float(np.mean(values))


def calibrate_level(make, subset, target):
    """Secant search on the level constant `a` for the target mean."""
    a0, a1 = 0.0, 1.0
    f0 = mean_elasticity(subset, make(a0)) - target
    f1 = mean_elasticity(subset, make(a1)) - target
    for _ in range(24):
        if not np.isfinite(f1):
            return None
        if abs(f1) < 0.01 or f1 == f0:
            break
        a2 = float(np.clip(a1 - f1 * (a1 - a0) / (f1 - f0), a1 - 3, a1 + 3))
        a0, f0 = a1, f1
        a1, f1 = a2, mean_elasticity(subset, make(a2)) - target
    return a1


def profile(markets, fn):
    frames = []
    for market in markets:
        elasticities, error = market_elasticities(market, fn, 1e-10)
        if elasticities is None:
            return None
        frames.append(pd.DataFrame({
            "prices": market["p"],
            "shares": market["s_obs"],
            "elasticity": elasticities,
        }))
    out = pd.concat(frames, ignore_index=True)
    out["price_bin"] = pd.cut(out["prices"], PRICE_BINS)
    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--candidates", default=",".join(DEFAULT_RUN),
                        help="comma-separated candidate names")
    parser.add_argument("--target", type=float, default=-3.4,
                        help="target share-weighted mean own elasticity")
    parser.add_argument("--tastes", default="linear_price_model",
                        choices=sorted(TASTE_PROFILES))
    parser.add_argument("--plot", default=None, metavar="FILE.png",
                        help="save a binned-median comparison figure")
    parser.add_argument("--csv", default=None, metavar="FILE.csv",
                        help="save the binned-median table")
    parser.add_argument("--supply", action="store_true",
                        help="also invert Bertrand FOCs and report implied "
                             "costs/Lerner indices (the supply-side check)")
    parser.add_argument("--list", action="store_true",
                        help="list candidate names and exit")
    args = parser.parse_args()

    if args.list:
        for name in CANDIDATES:
            print(name)
        return

    markets = load_markets(TASTE_PROFILES[args.tastes])
    subset = [m for m in markets if m["year"] in CALIBRATION_YEARS]

    bin_labels = [str(b) for b in pd.cut(pd.Series([]), PRICE_BINS).cat.categories]
    print(f"target mean elasticity: {args.target}   tastes: {args.tastes}")
    print(f"{'candidate':24s} {'a':>7s} {'mean':>6s} mono "
          + " ".join(f"{lab:>10s}" for lab in bin_labels))

    table_rows = {}
    for name in [c.strip() for c in args.candidates.split(",") if c.strip()]:
        make = CANDIDATES[name]
        a = calibrate_level(make, subset, args.target)
        if a is None:
            print(f"{name:24s}   INFEASIBLE on this data "
                  "(some products unreachable at any level)")
            continue
        out = profile(markets, make(a))
        medians = out.groupby("price_bin", observed=True)["elasticity"].median()
        mean = float(np.average(out["elasticity"], weights=out["shares"]))
        monotone = bool(np.all(np.diff(medians.to_numpy()) >= 0))
        flag = "YES " if monotone else "no  "
        print(f"{name:24s} {a:7.2f} {mean:6.2f} {flag}"
              + " ".join(f"{v:10.2f}" for v in medians))
        table_rows[name] = medians
        if args.supply:
            supply = supply_diagnostics(markets, make(a))
            lerner = supply["lerner"]
            print(f"{'':24s} supply: nonpositive costs "
                  f"{supply['share_nonpositive_costs']:.1%}, "
                  f"median Lerner cheap/mid/expensive = "
                  f"{lerner['cheap<0.3']:.2f}/{lerner['mid']:.2f}/"
                  f"{lerner['expensive>0.7']:.2f}, "
                  f"cost-shifter R2 = {supply['cost_shifter_r2']:.3f}")

    if table_rows:
        result = pd.DataFrame(table_rows).T
        if args.csv:
            result.to_csv(args.csv)
            print("saved", args.csv)
        if args.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            midpoints = [
                (interval.left + min(interval.right, 2.3)) / 2
                for interval in result.columns
            ]
            fig, ax = plt.subplots(figsize=(9, 6))
            for name, row in result.iterrows():
                ax.plot(midpoints, row.to_numpy(), marker="o", ms=4, label=name)
            ax.set_xscale("log")
            ax.set_xlabel("price bin midpoint (million NOK, log scale)")
            ax.set_ylabel("median own-price elasticity")
            ax.set_title("Candidate price functional forms at fixed observed shares")
            ax.legend(frameon=False, fontsize=8)
            ax.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(args.plot, dpi=150)
            print("saved", args.plot)


if __name__ == "__main__":
    main()
