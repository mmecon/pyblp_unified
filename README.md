# Unified PyBLP

One distribution provides the static BLP model, dynamic purchase models, national pricing, income sieves, demand curvature and Bayesian estimation. All use the same `import pyblp`. The two worked specifications in [examples/bayesian_combinations.py](examples/bayesian_combinations.py) generate their own panel and run with NumPy and the installed package.

## Install and run

This research extension uses the same package name and import path as upstream PyBLP. Use Python 3.10 or later in a fresh environment. The commands below use macOS or Linux shell syntax.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install '.[test]'
.venv/bin/python -I -c "import pyblp; print(pyblp.__version__, pyblp.__file__)"
.venv/bin/python examples/repurchase.py
.venv/bin/python examples/bayesian_combinations.py
.venv/bin/python examples/quantity_pricing.py
.venv/bin/python benchmarks/verify_results.py
```

The version should read `1.3.0+unified.8`. Install `.[test,experiments]` to include additional research dependencies such as CasADi. See [the worked examples](examples/README.md), [paired measurements](benchmarks/unified-3.md), and [the independent Petrin adjoint](contributions/matheconlib/docs/petrin-micro/README.md). The [upstream PyBLP project](https://github.com/jeffgortmaker/pyblp) supplies the base API and sample datasets.

## Petrin demand, supply and micro moments

For the fixed Petrin tutorial on Apple Silicon, the [Broyden estimator](benchmarks/petrin-broyden.md) combines Victor Aguiar’s Rust solver with six persistent workers. A complete Python call took 1.66 seconds at the median on an M1 Pro. On that machine the numerical results matched the original MathEconLib implementation byte for byte. Broyden and SQUAREM give slightly different estimates. Use the existing SQUAREM path below to reproduce unified.7.

```python
import pyblp
pyblp.petrin.build_broyden()  # One-time build with rustc and macOS Accelerate
fit = pyblp.petrin.fit_broyden(workers=6)
print(fit.final.objective, fit.final.parameters.ravel(), fit.final.se)
```

The [Rust comparison](benchmarks/petrin-rust.md) measures the full two-step Petrin tutorial fit with ten CEX ratios. For Apple Silicon macOS with LP64 OpenBLAS, build once with Rust on your PATH. Run the shared-memory variant outside `pyblp.parallel`.

```sh
.venv/bin/python -c 'import pyblp; print(pyblp.petrin.build_rust())'
.venv/bin/python benchmarks/petrin_fit.py rust-six-processes.npz --rust --processes 6
.venv/bin/python benchmarks/petrin_fit.py rust-six-threads.npz --rust --threads 6
```

For your own tutorial script, use the ratios from `pyblp.petrin.micro_moments(targets)` and pass `petrin_rust=True, petrin_threads=6` to `problem.solve`. With an existing `pyblp.parallel(6)` process pool, use `petrin_rust=True` alone. These settings accelerate [Victor Aguiar’s combined adjoint](https://github.com/matheconlib/matheconlib/pull/959). Weighting updates and inference retain the full forward Jacobians. The optional kernels require the static tutorial specification and safe linear SQUAREM. The default solver is unchanged.

The [six-process benchmark](benchmarks/petrin-parallel.md) covers the original Python implementations. Run each fit with a new filename.

```sh
.venv/bin/python benchmarks/petrin_fit.py adjoint-six.npz --processes 6 --adjoint
.venv/bin/python benchmarks/petrin_fit.py forward-six.npz --processes 6 --persistent
```

Use `petrin_adjoint=True` for the Python adjoint or `petrin_parallel=True` for the forward derivative with persistent processes. Rust matches the adjoint reference on the benchmark Mac. Independent forward and adjoint fits still differ slightly in floating-point arithmetic. The [serial comparison](benchmarks/petrin-959.md) covers stock PyBLP, unified.4 and the first serial adjoint.

## Dynamic demand with Bayesian consumer beliefs

The [dynamic car demand benchmarks](benchmarks/repurchase-ar1/paired/README.md) compare paired Bellman solves on German cars and a runnable Petrin extension with ten micro-moments. Both use fitted AR(1) expectations.

The [repurchase benchmark](benchmarks/repurchase-ar1/README.md) includes a seven-point fitted AR(1) gradient check, Rust worker timings and an optional [Apple Silicon inner solver](benchmarks/repurchase-ar1/native/README.md) for twelve periods of repeat purchases with household exit.

Supply one market per panel-period, product shares relative to market size, and stable integration nodes, weights and agent ordering within each panel. The two regimes below specify alternative laws for next period's inclusive value. Each triple gives an intercept, an AR(1) slope and an innovation standard deviation. Choose values and a prior that describe the information consumers have in your application.

```python
import pyblp

beliefs = pyblp.BayesianBeliefs(
    regimes=((-1.0, 0.2, 0.5), (-0.2, 0.5, 0.8)),
    prior=0.4,
    belief_points=11,
)
dynamic = pyblp.DynamicProblem(
    (pyblp.Formulation("1 + x + prices"), pyblp.Formulation("0 + x")),
    products, agent_data=agents, model="repurchase", discount_factor=0.9,
    beliefs=beliefs,
)
fit = dynamic.solve(sigma=[[0.3]], beta=[None, None, -0.8])
panels = dynamic.compute_dynamics(fit.delta, fit.sigma, pi=fit.pi, beta=fit.beta)
posterior_by_period_and_type = panels[next(iter(panels))]["belief_probabilities"]
```

The regime is fixed but unknown. The initial prior is conditional on the first observation. After each observed transition, each type updates its odds using the two Gaussian transition densities. The Bellman equation integrates over future observations **and the updated beliefs those observations imply**. The posterior is part of the decision state. Both one-time purchases and repurchases support this model. The law parameters and prior are supplied by the researcher. The general belief-state formulation is described in [Chadès et al., *A primer on partially observable Markov decision processes*](https://doi.org/10.1111/2041-210X.13692).

Use `grid_points`, `belief_points` and `quadrature_nodes` to check discretization sensitivity. Optional `value_bounds=(low, high)` sets the inclusive-value grid in utility units. This solver uses nested inversion and bilinear interpolation with bounded grid endpoints. With `beliefs=None`, the existing fitted AR(1) model supports joint or nested inversion and linear or cubic interpolation. The dynamic-income defaults are log marginal costs and an OLS slope bound of 0.95. Earlier linear-cost, unrestricted-slope specifications can use `costs_type="linear", allow_linear_costs=True, ar1_slope_bound=None`. For the earlier nested solver, also set `share_inversion="nested"`.

Bayesian estimation of the **structural parameters** is a separate choice. Pass the dynamic fit to `pyblp.BayesianBLP(fit)` for the full likelihood or `pyblp.QuasiBayes(fit)` for the GMM quasi-posterior. For fixed Bayesian regimes and one-time purchases, the full likelihood uses the diagonal period blocks of the panel Jacobians. For repurchases and fitted transitions it retains the general full-panel calculation.

## Bayesian estimation with Bernstein and Chebyshev income sieves

Since unified.4, use `pyblp.IncomeSieveProblem` for all three bases. When updating a script from unified.3, change the income-sieve constructor and keep the same arguments. For previously pickled models, open them with the original version and export the inputs and fitted parameters before rebuilding the model.

The disposable-income specification follows [*Demand Estimation with Flexible Income Effect*](https://doi.org/10.1111/joie.12406).

The income effect is the difference between utility of disposable income after paying the price and utility of initial income. Supply agent `income` in the same units as product `prices`, integration nodes and weights, and excluded price instruments in product data. Omit price terms from the formulations because the sieve supplies the price effect. The degree requires at least that many independent excluded demand-instrument directions after partialling out controls and fixed effects.

```python
sieve = pyblp.IncomeSieveProblem(
    pyblp.Formulation("1 + x"), products, agents,
    basis="inverse_bernstein", degree=3,
)
fit = sieve.solve(increments=[1.1, 1.5, 1.7], method="2s")
priors = {k: pyblp.bayes.HalfNormal(3.0) for k in range(sieve.degree)}

full = pyblp.BayesianBLP(fit, priors=priors)
quasi = pyblp.QuasiBayes(fit, W=fit.W, priors=priors)
full_draws = full.sample(chains=4, warmup=1000, draws=1000, seed=7)
quasi_draws = quasi.sample(chains=4, warmup=1000, draws=1000, seed=7)
draw_fit = full_draws.results_at(chain=0, draw=0)
elasticities = draw_fit.compute_elasticities()
```

The full likelihood models demand shocks jointly with cost shocks if X3 is specified, or with a reduced-form price equation otherwise. The quasi-posterior uses the GMM criterion with a fixed weighting matrix. Both samplers enforce the sieve's shape restriction on every draw. They also accept a problem and starting parameters directly, as in the runnable example. That example uses short chains to demonstrate the interface. Use posterior summaries, split R-hat, and effective sample sizes to assess mixing in a fitted application.

| Income basis | Parameterization |
| --- | --- |
| `bernstein` | Monotone polynomial with nonnegative `increments`. Set `affordability=True` to exclude goods priced above income. |
| `inverse_bernstein` | Negative reciprocal of a monotone Bernstein polynomial. Requires strictly positive disposable income for a purchase. |
| `chebyshev` | Monotone cubic with three `coefficients`. The derivative constraint holds over the entire fitted interval. |

## Other existing entry points

| Capability | Interface |
| --- | --- |
| Static random coefficients, nested logit, micro moments, simulation, optimal instruments, importance sampling, bootstrap | `Problem`, `Simulation` and the standard PyBLP results classes |
| Common prices across demand markets, including municipality-level demand and national supply | `pricing_ids`, `product_ids`, and `market_sizes` in product data |
| Box–Cox multi-unit demand, quantity shares, curvature and post-estimation supply | `BoxCoxProblem`, `BoxCoxResults` |
| Static demand curvature | `results.compute_demand_curvature()` |
| Repurchase, exit and entry, pre-panel holdings, income and holding-period moments | `DynamicProblem`, `DynamicProblemResults`, `DynamicIncomeGMM` |
| Survey buyer-income likelihood, CO₂ cost shifts, Student-t shocks and weighted fixed effects | `IncomeLikelihoodBLP`, `WeightedTwoWayFE` |
| Full and quasi-Bayesian sampling, priors, diagnostics and post-estimation at draws | `BayesianBLP`, `QuasiBayes`, `pyblp.bayes` |
| Sparse MPEC repurchase experiment | `python -m pyblp.experiments.mpec --estimate --reuse-inversion` with the experiments extra |
| Functional-form screening and elasticity profiles | `python -m pyblp.experiments.functional_form_workflow --help` and `python -m pyblp.experiments.elasticity_profile_lab --help` |

For shared pricing across multiple demand markets, use GMM or quasi-Bayesian GMM. The full structural likelihood currently supports one demand market per pricing group and requires the same absorbed fixed-effect partitions in demand and supply. `BoxCoxProblem` estimates multi-unit demand by GMM and recovers costs after fitting. Student-t income estimation supports zero, one or two absorbed fixed-effect dimensions. Its saved likelihood is conditional on the draw of the latent scales and integrates out the fixed effects. The public profile at a parameter vector uses the Gaussian unit-weight reference. The MPEC module reproduces the original research benchmark on simulated data. The functional-form research workflows read their input CSVs from the working directory.

Fast kernels are optional. The wheel ships their sources and the Python implementation. On supported Unix systems the Bayesian and dynamic C kernels compile on demand when a C compiler is available. The optional Rust micro-moment kernel accepts a compiled library via `PYBLP_RUST_LIBRARY`.

## Optional Aguiar automobile fit

The wheel also contains a separate implementation of the fixed 200-draw, 20-market automobile fit from [Victor H. Aguiar’s MathEconLib contribution](https://github.com/matheconlib/matheconlib/pull/916). This engine runs on Apple Silicon with macOS Accelerate. It fits the supplied BLP automobile data with joint demand and supply. Petrin micro-moments, alternative data, and dynamic or Bayesian estimation continue to use the standard PyBLP interfaces.

With Clang and Rust on PATH, build the executable once on a compatible Mac and pass its path to the estimator.

```python
import pyblp
pyblp.options.digits = 3

exe = pyblp.automobile.build("automobile-build")
result = pyblp.automobile.fit(workers=7, executable=exe)
print(result.reported_objective, result.elapsed)
print(result.theta, result.beta, result.gamma, result.standard_errors)
print(result.output)
```

The build is offline and requires a new destination directory. Each fit writes a new directory containing all three stages, the optimizer trace and the log. The reported objective has the precision printed by the Rust engine. Parameter order follows the original example. The last nonlinear coefficient is the positive price-sensitivity magnitude. The bundled source, SciPy optimizer, and licenses are listed in [the attribution notice](pyblp/automobile/NOTICE.txt).

The example is opt-in. It uses a different numerical algorithm from PyBLP and has separate accuracy checks. Use `Problem.solve` for direct comparisons with existing PyBLP results.

## Numerical acceleration in unified.3

The [repurchase and static benchmarks](benchmarks/unified-3.md) compare unified.3 with the preceding release. The package uses the following changes automatically.

- For Bayesian consumer beliefs, the Bellman solver builds the sparse Newton matrix in a fixed column layout. It checks the factorization order against SuperLU on the same grid and falls back when that check fails or an entry underflows. It still factors each new numerical matrix. It uses the original quadrature, interpolation, tolerances and derivatives.
- During a repurchase inversion the flow utilities stay fixed until mean utilities change. The solver prepares the corresponding values once, then projects them onto the observed posterior paths. It can evaluate independent finite differences together. Large projections and failed Bellman solves use the original per-type evaluation. Final shares, buyer masses and price factors come from the same calculation.
- For fitted AR(1) beliefs the automatic native thread count accounts for the number and size of the systems. An explicit `pyblp.options.dynamic_threads` still takes priority.
- Static GMM reuses market data within a step and shares price derivatives between pricing and its gradient. It preserves the order of products in each firm. First-choice survey calculations verify category masks, reuse the existing analytical derivatives, and skip zero cross-products of disjoint categories. Survey callbacks still run at each trial. A portable compiled check runs on large contiguous double arrays when available. Other arrays use the NumPy checks.

To compare against unified.2, set `pyblp.options.dynamic_solver_fast_paths = False` and `pyblp.options.static_solver_fast_paths = False` in a fresh process. To measure only one group, leave the other enabled. The earlier `pyblp.options.unified_fast_paths = False` also disables both groups.

The standalone Rust estimator from the automobile benchmark has its own optimizer and numerical tolerances. The unified package keeps the PyBLP objective, parameter path and inference routines. The comparison scripts check numerical outputs independently of elapsed time.

## Numerical acceleration in unified.2

The existing constructors and estimation calls enable the following optimizations automatically.

- For one-time models with Bayesian beliefs, the determinant calculation groups central differences across periods. Each period retains its original incoming beliefs and buyer mass. Unequal product counts and nonlinear price effects are supported.
- Repurchase models reuse Bellman solutions for identical holding flows within each panel. The approximate memory budget is `pyblp.options.belief_cache_bytes` (64 MiB per active panel by default). Set it to zero to disable the local cache.
- Under ordinary firm ownership, large markup systems can be solved separately by firm. Batched full likelihood keeps the cross-firm determinant correction. Custom ownership, nesting and singular intermediate systems retain general solvers.
- Bernstein, inverse Bernstein and Chebyshev sieves support batched Bayesian contractions. The design includes affordability masks and the first two price derivatives for supply. The sampler checks the utility design at initialization and verifies batched supply against the general calculation. Unsupported configurations fall back to individual markets. A sieve contraction that fails to converge in a batch is retried market by market from the same starting values with the original tolerances before the sampler rejects the proposal.

For a reference run, set `pyblp.options.unified_fast_paths = False` before constructing and evaluating the problem and sampler. Set it back to `True` for accelerated runs. `batched=False` on a sampler only controls contraction batching. The algorithms keep the model, grids and tolerances fixed. Floating-point reduction and factorization order can change the last digits.

The [unified.3 report](benchmarks/unified-3.md) benchmarks unified.3 against unified.2 on public and synthetic data.

## Source coverage and verification

The shared implementation incorporates the fourteen local package trees.

| Family | Source projects |
| --- | --- |
| Static, functional forms and curvature | `pyblp_fast`, `pyblp_curvature`, `pyblp_fast_boxcox`, `pyblp_boxcox_curvature`, the fast income-sieve and income-sieve curvature projects |
| Supply, Bayes and household income | `pyblp_year_supply`, `pyblp_year_supply_bayes`, `pyblp_year_supply_bayes_fast`, `pyblp_likelihood_income` |
| Dynamics | `pyblp_dynamic`, `pyblp_dynamic_mpec`, `pyblp_dynamic_smooth`, `pyblp_dynamic_income` |

The two programs from the separate `functional form` folder are also available under `pyblp.experiments`. The bundled data include the BLP, Nevo and Petrin sample datasets.

Run the tests from this directory after installing the test extra.

```sh
./.venv/bin/python -m pytest -q tests/extensions/test_combinations.py
./.venv/bin/python -m pytest -q
```

The combination tests check Bayesian odds against Gaussian densities, solve the Bellman equation, verify dynamic share inversion and Jacobians, compare the structural likelihood to its static limit, and check both Bayesian targets against independent calculations for each sieve basis.
