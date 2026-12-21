"""End-to-end workflow: choose a price functional form, then estimate it.

===========================================================================
THE WORKFLOW
===========================================================================

Step 0 — data (once, or whenever the pipeline changes):
    python3 export_sketch_datasets.py
  writes sketch_products_national.csv / sketch_agents_national.csv from the
  exact pipeline in so_far_best_supply_side_with_2-Copy1.ipynb. Both stages
  below run off these two files only.

Step 1 — SCREEN candidate functional forms (seconds per candidate, no GMM):
    python3 functional_form_workflow.py screen --supply
  For every registered form this holds observed shares fixed, re-inverts
  mean utilities (BLP contraction), and reports the own-price-elasticity
  profile the form produces once its level is calibrated to a common mean
  elasticity. Because shares are always fit exactly, the profile is a
  fingerprint of the functional form itself. --supply additionally inverts
  the multiproduct Bertrand FOCs and reports implied costs and Lerner
  indices — the objects the supply-side GMM moments will discipline.

  How to read the screen:
    - monotone = YES and largest |elasticity| in the cheapest bin
      -> the form can express the target pattern (cheap cars most elastic);
    - nonpositive costs ~ 0 and a high cost-shifter R^2
      -> the supply side will not fight the form;
    - between forms that pass both, prefer the fewest parameters.

Step 2 — ESTIMATE the chosen form properly (hours):
    python3 functional_form_workflow.py estimate --form logp_over_income
  Runs the full model: complete X1 with C(year)+C(brand) absorbed, the
  log-cost supply block with its fixed effects, two-step GMM with clustered
  weighting/SEs, cost bounds — identical settings to the main notebooks.
  Add --optimal-iv for a second stage with Chamberlain (1987) feasible
  optimal instruments (Reynaert & Verboven 2014): recommended for the final
  specification. Results, a JSON summary, a diagnostics report, and an
  elasticity figure are written to workflow_<form>_* files.

Step 3 — REPORT on a finished run (seconds; also runs automatically after
estimate):
    python3 functional_form_workflow.py report --form logp_over_income
  Elasticity profile + monotonicity check, supply-side sanity (implied
  costs, Lerner), and welfare. Welfare uses the correct formula per form:
  log-price forms get the exact constant-expenditure closed form
  CS_i = y_i (1 - exp(-IV_i / alpha_i)); linear-price forms get the
  standard Small-Rosen logsum / alpha_i. PyBLP's compute_consumer_surpluses
  is never used (invalid under log price).

===========================================================================
ADDING A NEW FUNCTIONAL FORM
===========================================================================
Register a FunctionalForm at the bottom of the FORMS section. You provide:
  - screen(a):      the share-inversion closure (level `a` is calibrated),
  - x2/agent formulations, rc_types, initial sigma/pi and pi bounds
                    (set estimable=False to make a form screening-only),
  - alpha(pi, sigma, y, nu): the price coefficient per agent at estimates,
                    used by the report stage for welfare,
  - price_in_logs:  chooses the correct welfare formula.
Everything else (screening, estimation, report) is generic.

Sign conventions: price enters X2 as I(-prices) or I(-log(prices)), so
coefficients are positive; `pi` rows follow the X2 row order
[1, price term, EV, SUV, pow].
"""
import argparse
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

import pyblp

from . import elasticity_profile_lab as lab

pyblp.options.digits = 3

PRICE_BINS = lab.PRICE_BINS

# Full specifications shared by every estimated model (identical to the
# main notebooks).
X1_FORMULATION = pyblp.Formulation(
    "1 + length + pow + transmission + "
    "inversefuelecon + EV:national_charging_log + "
    "Diesel + Gasoline + PHEV + COM + SED",
    absorb="C(year) + C(brand)",
)
X3_FORMULATION = pyblp.Formulation(
    "0 + log(length)+ log(pow) + log(hp) + log(I(1+displacement)) + "
    "log(weight_1000kg) + log(I(0.001+fueleconomy))",
    absorb="C(year) + C(model) + C(fuel) + C(body)",
)
SUPPLY_SHIFTERS = pyblp.Formulation(
    "0 + log(length) + log(pow) + log(hp) + log(I(1 + displacement)) + "
    "log(weight_1000kg) + log(I(0.001 + fueleconomy))"
)
DEMAND_SHIFTERS = pyblp.Formulation(
    "0 + length + pow + transmission + inversefuelecon"
)
ITERATION = pyblp.Iteration("squarem", {"atol": 1e-12}, universal_display=False)
OPTIMIZATION = pyblp.Optimization(
    "l-bfgs-b", {"gtol": 1e-3, "ftol": 1e-12, "maxiter": 500}
)


@dataclass
class FunctionalForm:
    name: str
    description: str
    screen: Callable  # make(a) -> fn(p, y, nu) -> (u_price, du_dp)
    price_in_logs: bool
    estimable: bool = True
    x2: str = ""
    rc_types: tuple = ()
    agent_formulation: str = ""
    initial_sigma: Optional[np.ndarray] = None
    initial_pi: Optional[np.ndarray] = None
    pi_lower: Optional[np.ndarray] = None
    pi_upper: Optional[np.ndarray] = None
    demographics: Callable = None       # d(y) -> (I, D) matrix
    alpha: Callable = None              # (pi, sigma, y, nu) -> (I,) coefficient
    notes: str = ""


def _diag5():
    return np.diag([1.0, 0.0, 0.8, 1.2, 1.5])


def _zeros_except(rows, values, columns):
    out = np.zeros((5, columns))
    for (r, c), v in zip(rows, values):
        out[r, c] = v
    return out


FORMS = {}


def register(form):
    FORMS[form.name] = form


# --- 1. The old linear-price model (comparison / the V) --------------------
register(FunctionalForm(
    name="linear_quadratic",
    description="linear price, alpha_i = exp(pi0 + pi1*y + pi2*y^2) "
                "(the source model; produces the V)",
    screen=lab.linear_income_exponent(),
    price_in_logs=False,
    x2="1 + I(-prices) + EV + SUV + pow",
    rc_types=("linear", "log", "linear", "linear", "linear"),
    agent_formulation="1 + income_best + I(income_best ** 2)",
    initial_sigma=_diag5(),
    initial_pi=_zeros_except([(1, 0), (1, 1), (1, 2)], [3.0, -0.5, 0.02], 3),
    pi_lower=_zeros_except([(1, 0), (1, 1)], [-np.inf, -np.inf], 3),
    pi_upper=_zeros_except([(1, 0), (1, 2)], [np.inf, np.inf], 3),
    demographics=lambda y: np.column_stack([np.ones_like(y), y, y ** 2]),
    alpha=lambda pi, sigma, y, nu: np.exp(
        pi[1, 0] + pi[1, 1] * y + pi[1, 2] * y ** 2 + sigma[1, 1] * nu
    ),
    notes="Kept for comparison; verified to reproduce the V on this data.",
))

# --- 2. One-parameter log price over income (Model 6) ----------------------
register(FunctionalForm(
    name="logp_over_income",
    description="u += -pi * ln(p) / y  (one parameter; monotone declining)",
    screen=lab.logp_over_income(),
    price_in_logs=True,
    x2="1 + I(-log(prices)) + EV + SUV + pow",
    rc_types=("linear", "linear", "linear", "linear", "linear"),
    agent_formulation="0 + I(1/income_best)",
    initial_sigma=_diag5() * np.array([1, 0, 1, 1, 1])[:, None],
    # pi = 2.0 calibrated against the fitted log-price tastes
    # (elasticity_profile_lab.py --tastes ce_model): mean elasticity ~ -3.6.
    # Starting much lower (e.g. 0.9) parks the optimizer in a flat,
    # inelastic region where the objective barely moves.
    initial_pi=_zeros_except([(1, 0)], [2.0], 1),
    pi_lower=np.zeros((5, 1)),
    pi_upper=_zeros_except([(1, 0)], [np.inf], 1),
    demographics=lambda y: (1.0 / y)[:, None],
    alpha=lambda pi, sigma, y, nu: pi[1, 0] / y + sigma[1, 1] * nu,
))

# --- 3. Log price, lognormal coefficient, linear income (Model 7) ----------
register(FunctionalForm(
    name="logp_exp_linear",
    description="alpha_i = exp(pi0 + pi1*y) on -ln p (two parameters)",
    screen=lab.logp_exp_income(-1.2, 0.0),
    price_in_logs=True,
    x2="1 + I(-log(prices)) + EV + SUV + pow",
    rc_types=("linear", "log", "linear", "linear", "linear"),
    agent_formulation="1 + income_best",
    initial_sigma=_diag5(),
    initial_pi=_zeros_except([(1, 0), (1, 1)], [1.9, -1.2], 2),
    pi_lower=_zeros_except([(1, 0), (1, 1)], [-np.inf, -np.inf], 2),
    pi_upper=_zeros_except([(1, 0)], [np.inf], 2),
    demographics=lambda y: np.column_stack([np.ones_like(y), y]),
    alpha=lambda pi, sigma, y, nu: np.exp(
        pi[1, 0] + pi[1, 1] * y + sigma[1, 1] * nu
    ),
))

# --- 4. Log price, lognormal coefficient, quadratic income (main CE) -------
register(FunctionalForm(
    name="logp_exp_quadratic",
    description="alpha_i = exp(pi0 + pi1*y + pi2*y^2) on -ln p "
                "(the estimated constant-expenditure notebook)",
    screen=lab.logp_exp_income(-3.733, 1.051),
    price_in_logs=True,
    x2="1 + I(-log(prices)) + EV + SUV + pow",
    rc_types=("linear", "log", "linear", "linear", "linear"),
    agent_formulation="1 + income_best + I(income_best ** 2)",
    initial_sigma=_diag5(),
    initial_pi=_zeros_except([(1, 0), (1, 1), (1, 2)], [2.4, -2.7, 0.4], 3),
    pi_lower=_zeros_except([(1, 0), (1, 1)], [-np.inf, -np.inf], 3),
    pi_upper=_zeros_except([(1, 0), (1, 2)], [np.inf, np.inf], 3),
    demographics=lambda y: np.column_stack([np.ones_like(y), y, y ** 2]),
    alpha=lambda pi, sigma, y, nu: np.exp(
        pi[1, 0] + pi[1, 1] * y + pi[1, 2] * y ** 2 + sigma[1, 1] * nu
    ),
    notes="Nested reference; see the dedicated notebook for optimal-IV run.",
))

# --- Screening-only forms (no estimation mapping) --------------------------
register(FunctionalForm(
    name="linear_blp_1_over_y",
    description="alpha/y on linear price (BLP linearization) — verified "
                "to give the OPPOSITE gradient on this data",
    screen=lab.linear_power_income(-1.0),
    price_in_logs=False, estimable=False,
))
register(FunctionalForm(
    name="taylor2",
    description="2nd-order ln(y-p) expansion — verified opposite gradient",
    screen=lab.taylor2(),
    price_in_logs=False, estimable=False,
))
register(FunctionalForm(
    name="logp_flat",
    description="log price, common coefficient — flat benchmark",
    screen=lab.logp_flat(),
    price_in_logs=True, estimable=False,
))


# ===========================================================================
# Stage 1: screen.
# ===========================================================================
def run_screen(args):
    markets = lab.load_markets(lab.TASTE_PROFILES[args.tastes])
    subset = [m for m in markets if m["year"] in lab.CALIBRATION_YEARS]
    names = ([n.strip() for n in args.forms.split(",")]
             if args.forms else list(FORMS))
    print(f"screen: target mean elasticity {args.target}, tastes {args.tastes}")
    header_bins = " ".join(f"{str(b):>10s}" for b in pd.cut(
        pd.Series(dtype=float), PRICE_BINS).cat.categories)
    print(f"{'form':22s} {'mean':>6s} mono {header_bins}")
    for name in names:
        form = FORMS[name]
        a = lab.calibrate_level(form.screen, subset, args.target)
        if a is None:
            print(f"{name:22s}  INFEASIBLE on this data")
            continue
        out = lab.profile(markets, form.screen(a))
        medians = out.groupby("price_bin", observed=True)["elasticity"].median()
        mean = float(np.average(out["elasticity"], weights=out["shares"]))
        monotone = bool(np.all(np.diff(medians.to_numpy()) >= 0))
        print(f"{name:22s} {mean:6.2f} {'YES ' if monotone else 'no  '}"
              + " ".join(f"{v:10.2f}" for v in medians))
        if args.supply:
            supply = lab.supply_diagnostics(markets, form.screen(a))
            lerner = supply["lerner"]
            print(f"{'':22s} supply: nonpositive costs "
                  f"{supply['share_nonpositive_costs']:.1%}, Lerner "
                  f"{lerner['cheap<0.3']:.2f}/{lerner['mid']:.2f}/"
                  f"{lerner['expensive>0.7']:.2f}, "
                  f"cost R2 {supply['cost_shifter_r2']:.3f}")
        if not form.estimable:
            print(f"{'':22s} (screening-only: no estimation mapping)")
    print("\nDecision rule: require mono=YES with the largest |elasticity| in"
          "\nthe cheapest bin, ~0% nonpositive costs, high cost R2; among the"
          "\nsurvivors prefer the fewest parameters, then estimate.")


# ===========================================================================
# Stage 2: estimate.
# ===========================================================================
def load_estimation_data():
    products = pd.read_csv(lab.resolve_existing_path(
        "sketch_products_national.csv",
        "code_python/with_supply/sketch_products_national.csv",
    ))
    agents = pd.read_csv(lab.resolve_existing_path(
        "sketch_agents_national.csv",
        "code_python/with_supply/sketch_agents_national.csv",
    ))
    # Cluster at year x model x fuel x body, as in the main notebooks.
    products["clustering_ids"] = (
        products["year"].astype(str) + "|" + products["model"].astype(str)
        + "|" + products["fuel"].astype(str) + "|" + products["body"].astype(str)
    )
    return products, agents


def run_estimate(args):
    form = FORMS[args.form]
    if not form.estimable:
        raise SystemExit(f"{form.name} is screening-only; pick an estimable "
                         f"form: {[n for n, f in FORMS.items() if f.estimable]}")
    products, agents = load_estimation_data()
    stem = args.output_stem or f"workflow_{form.name}_supply"

    problem = pyblp.Problem(
        (X1_FORMULATION, pyblp.Formulation(form.x2), X3_FORMULATION),
        products,
        pyblp.Formulation(form.agent_formulation),
        agents,
        costs_type="log",
        rc_types=list(form.rc_types),
    )
    print(problem)

    optimization = (pyblp.Optimization("return") if args.smoke else OPTIMIZATION)
    solve_options = dict(
        sigma=form.initial_sigma,
        pi=form.initial_pi,
        pi_bounds=(form.pi_lower, form.pi_upper),
        optimization=optimization,
        iteration=ITERATION,
        method="1s" if args.smoke else "2s",
        initial_update=True,
        W_type="clustered",
        se_type="clustered",
        costs_bounds=(0.000001, None),
        check_optimality="gradient",
    )
    results = problem.solve(**solve_options)
    print(results)
    with open(f"{stem}_stage1_results.pkl", "wb") as handle:
        pickle.dump(results, handle)
    final_results = results

    if args.optimal_iv:
        instrument_results = results.compute_optimal_instruments(
            method="approximate"
        )
        updated_problem = instrument_results.to_problem(
            supply_shifter_formulation=SUPPLY_SHIFTERS,
            demand_shifter_formulation=DEMAND_SHIFTERS,
        )
        # Nudge free parameters off exact zeros (PyBLP fixes zero starts).
        sigma2 = np.asarray(results.sigma, float).copy()
        for i in range(sigma2.shape[0]):
            if form.initial_sigma[i, i] != 0 and sigma2[i, i] == 0:
                sigma2[i, i] = 1e-4
        pi2 = np.asarray(results.pi, float).copy()
        free = (form.initial_pi != 0)
        for r, c in zip(*np.nonzero(free)):
            if pi2[r, c] == 0.0:
                pi2[r, c] = 1e-4 if form.pi_upper[r, c] > 0 else -1e-4
        solve_options.update(sigma=sigma2, pi=pi2, method="1s")
        final_results = updated_problem.solve(**solve_options)
        print(final_results)

    with open(f"{stem}_results.pkl", "wb") as handle:
        pickle.dump({"form": form.name, "stage1": results,
                     "final": final_results}, handle)
    print("saved", f"{stem}_results.pkl")
    # Report every stage that was estimated, each to its own labelled files.
    run_report_core(form, results, products, agents, stem, "stage1")
    if args.optimal_iv:
        run_report_core(form, final_results, products, agents, stem,
                        "optimal_iv")
        print("\nNOTE: compare the two stage reports. If the optimal-IV "
              "stage\nlogged absorption or convergence warnings, prefer "
              "stage 1.")


# ===========================================================================
# Stage 3: report (diagnostics + welfare with the correct formula).
# ===========================================================================
def run_report_core(form, results, products, agents, stem, stage_label="stage1"):
    """Write a report for ONE stage. Outputs are stage-labelled, because the
    stage-1 and optimal-IV estimates can differ materially (and the
    optimal-IV stage sometimes fails to absorb fixed effects or converge)."""
    prices = products["prices"].to_numpy(float)
    own = results.extract_diagonals(results.compute_elasticities()).ravel()
    frame = pd.DataFrame({"prices": prices, "elasticity": own})
    frame["price_bin"] = pd.cut(frame["prices"], PRICE_BINS)
    medians = frame.groupby("price_bin", observed=True)["elasticity"].median()
    monotone = bool(np.all(np.diff(medians.to_numpy()) >= 0))

    costs = np.asarray(results.compute_costs()).ravel()
    lerner = np.asarray(results.compute_markups()).ravel()  # (p - c)/p

    report = {
        "form": form.name,
        "stage": stage_label,
        "converged": bool(results.converged),
        "objective": float(np.asarray(results.objective).item()),
        "mean_own_elasticity": float(np.mean(own)),
        "monotone_declining": monotone,
        "n_inelastic": int((own > -1).sum()),
        "n_nonpositive_costs": int((costs <= 0).sum()),
        "median_elasticity_by_bin": {str(k): float(v)
                                     for k, v in medians.items()},
        "median_lerner_by_bin": {
            str(k): float(v) for k, v in
            pd.Series(lerner).groupby(frame["price_bin"], observed=True)
            .median().items()
        },
    }

    # Welfare with the correct formula for the form.
    pi_hat = np.asarray(results.pi, float)
    sigma_hat = np.asarray(results.sigma, float)
    delta_hat = np.asarray(results.delta, float).ravel()
    cs_rows = []
    for market_id, index in products.groupby("market_ids").indices.items():
        prod = products.iloc[index]
        ag = agents.loc[agents["market_ids"].eq(market_id)]
        y = ag["income_best"].to_numpy(float)
        nu = ag["nodes1"].to_numpy(float)
        nodes = ag[[f"nodes{k}" for k in range(5)]].to_numpy(float)
        d = form.demographics(y)
        alpha = form.alpha(pi_hat, sigma_hat, y, nu)
        linear_rows = [0, 2, 3, 4]
        x2_linear = np.column_stack([
            np.ones(len(prod)), prod["EV"], prod["SUV"], prod["pow"],
        ]).astype(float)
        linear_coefficients = (
            nodes[:, linear_rows] @ sigma_hat[np.ix_(linear_rows, linear_rows)].T
            + d @ pi_hat[linear_rows].T
        )
        price_column = (
            -np.log(prod["prices"].to_numpy(float)) if form.price_in_logs
            else -prod["prices"].to_numpy(float)
        )
        utilities = (
            delta_hat[index][:, None]
            + x2_linear @ linear_coefficients.T
            + np.outer(price_column, alpha)
        )
        stabilizer = np.maximum(utilities.max(axis=0), 0.0)
        inclusive = stabilizer + np.log(
            np.exp(-stabilizer) + np.exp(utilities - stabilizer).sum(axis=0)
        )
        if form.price_in_logs:
            cs_agent = y * (1.0 - np.exp(-inclusive / alpha))     # exact CE
        else:
            cs_agent = inclusive / alpha                          # Small-Rosen
        w = ag["weights"].to_numpy(float)
        cs_rows.append({
            "year": int(market_id),
            "per_household_nok": float(cs_agent @ w) * 1_000_000,
            "total_billion_nok": float(cs_agent @ w)
            * float(prod["national_market_size"].iloc[0]) / 1e3,
        })
    report["consumer_surplus_by_year"] = cs_rows
    report["welfare_formula"] = ("exact constant-expenditure CV"
                                 if form.price_in_logs
                                 else "Small-Rosen logsum/alpha")

    with open(f"{stem}_{stage_label}_report.json", "w") as handle:
        json.dump(report, handle, indent=2)

    print(f"\n=== report: {form.name} [{stage_label}] ===")
    print("converged:", report["converged"],
          " objective:", round(report["objective"], 2))
    print("mean own elasticity:", round(report["mean_own_elasticity"], 3),
          " monotone declining:", monotone,
          " inelastic products:", report["n_inelastic"],
          " nonpositive costs:", report["n_nonpositive_costs"])
    print(pd.DataFrame({
        "median_elasticity": medians,
        "median_lerner": pd.Series(lerner).groupby(
            frame["price_bin"], observed=True).median(),
    }))
    print("consumer surplus (per household NOK / total bn NOK):")
    for row in cs_rows:
        print(f"  {row['year']}: {row['per_household_nok']:10.0f} "
              f"{row['total_billion_nok']:8.2f}")
    print("saved", f"{stem}_{stage_label}_report.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(prices, own, s=12, alpha=0.3, edgecolors="none")
    ax.axhline(0, lw=1, alpha=0.6)
    ax.set_xlabel("Price (million NOK)")
    ax.set_ylabel("Own-price elasticity")
    ax.set_title(f"{form.name} [{stage_label}]: prices vs. own-price "
                 f"elasticities")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(f"{stem}_{stage_label}_elasticities.png", dpi=150)
    print("saved", f"{stem}_{stage_label}_elasticities.png")


def run_report(args):
    form = FORMS[args.form]
    stem = args.output_stem or f"workflow_{form.name}_supply"
    with open(f"{stem}_results.pkl", "rb") as handle:
        saved = pickle.load(handle)
    products, agents = load_estimation_data()
    key = "stage1" if args.stage == "stage1" else "final"
    run_report_core(form, saved[key], products, agents, stem, args.stage)


# ===========================================================================
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="stage", required=True)

    p_screen = sub.add_parser("screen", help="share-inversion screening")
    p_screen.add_argument("--forms", default=None,
                          help="comma-separated form names (default: all)")
    p_screen.add_argument("--target", type=float, default=-3.4)
    p_screen.add_argument("--tastes", default="linear_price_model",
                          choices=sorted(lab.TASTE_PROFILES))
    p_screen.add_argument("--supply", action="store_true")
    p_screen.set_defaults(func=run_screen)

    p_est = sub.add_parser("estimate", help="full GMM estimation")
    p_est.add_argument("--form", required=True, choices=sorted(FORMS))
    p_est.add_argument("--optimal-iv", action="store_true",
                       help="add the Chamberlain/Reynaert-Verboven stage")
    p_est.add_argument("--output-stem", default=None)
    p_est.add_argument("--smoke", action="store_true",
                       help="single objective evaluation (validation only)")
    p_est.set_defaults(func=run_estimate)

    p_rep = sub.add_parser("report", help="diagnostics on a finished run")
    p_rep.add_argument("--form", required=True, choices=sorted(FORMS))
    p_rep.add_argument("--output-stem", default=None)
    p_rep.add_argument("--stage", default="stage1",
                       choices=["stage1", "optimal_iv"],
                       help="which stage to report (default: stage1, the "
                            "stage that is clean when optimal-IV absorption "
                            "or convergence warnings appear)")
    p_rep.set_defaults(func=run_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
