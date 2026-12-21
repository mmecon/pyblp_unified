# Unified PyBLP examples

Each script uses the installed package and generates its own data. Run these commands from the directory containing the scripts with the unified.6 wheel installed.

```sh
python repurchase.py
python bayesian_combinations.py
python quantity_pricing.py
```

These small exercises test calculations. Estimation on the synthetic panels cannot establish identification or empirical validity.

## Dynamic repurchase and expectations

[Repurchase](repurchase.py) generates four years of product sales for persistent consumer types. It recovers the known utilities from the simulated shares, fixing the nonlinear coefficients and the price coefficient at their generating values.

- With fitted AR(1) expectations, the joint mapping updates the inclusive values and the holding value functions together. The nested solver then refines the result or handles a failed joint start. The script compares the recovered utilities with a separate nested inversion.
- With a fixed but unknown regime, consumers update the probability of regime 1 after every realized transition. This specification uses nested inversion. The script verifies the posterior path, compares the quasi-Bayesian objective with GMM, and evaluates the full demand likelihood at the same parameters.

The fitted model adapts [Gowrisankaran and Rysman (2012), Dynamics of Consumer Demand for New Durable Goods](https://doi.org/10.1086/669540) and [Fukasawa (2025), Fast and simple inner-loop algorithms of static / dynamic BLP estimations, Section 6.2.2](https://arxiv.org/abs/2404.04494). The learning model adds a second state variable for posterior beliefs. These are synthetic illustrations of the estimators.

## One-time purchases and income sieves

[Bayesian combinations](bayesian_combinations.py) first computes posterior regime probabilities and evaluates a dynamic likelihood for a one-time purchase. It then fits a separate static income-sieve specification with a degree-three Bernstein polynomial. Both full likelihood and quasi-Bayesian GMM use the same starting coefficients and priors. The short seeded chains exercise posterior extraction. Inference requires longer runs and convergence diagnostics.

## Quantity demand, curvature and common prices

[Quantity pricing](quantity_pricing.py) simulates five local markets with common prices. A firm owns two of the three products. The script fits a Box–Cox demand model at a fixed power of one half, recovers common marginal costs, recomputes prices and checks the first-order conditions for both of that firm's prices by finite differences. It also reports local elasticities and own-price curvature. Stationarity alone does not establish a global profit maximum.

## Optional sparse MPEC

With CasADi installed, run the built-in experiment to compare a constrained dynamic program with a nested inversion and GMM estimation.

```sh
python -m pyblp.experiments.mpec --estimate --reuse-inversion
```

The two algorithms have different convergence criteria. The experiment checks residuals, prices and objectives against explicit tolerances.
