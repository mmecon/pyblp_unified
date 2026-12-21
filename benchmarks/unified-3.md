# Unified PyBLP performance on the Apple M1 Pro

The benchmarks compare unified.2 and unified.3 with the same data, solver settings and initial values. They time complete fits for the two static models. For dynamic models they report the work timed in each row, including a fixed-seed sampler test. All times are elapsed seconds. The accompanying [summary CSV](unified-3/summary.csv) records the medians and percent of runtime saved.

## Results on this Mac

Each row reports the median of three runs of each version. The two static fits used one worker. Speedup is the old time divided by the new time.

| Workload | unified.2 (s) | unified.3 (s) | Speedup | Time saved |
|---|---:|---:|---:|---:|
| Petrin, 10 CEX moments, full fit | 64.99872 | 55.48533 | 1.17× | 14.6% |
| Static automobile BLP, full fit | 23.52705 | 19.44659 | 1.21× | 17.3% |
| Bayesian repurchase, one GMM evaluation | 8.66839 | 4.21666 | 2.06× | 51.4% |
| Bayesian repurchase, one joint likelihood | 2.72561 | 1.20533 | 2.26× | 55.8% |
| Bayesian repurchase, short quasi-Bayesian chain | 4.43480 | 2.03694 | 2.18× | 54.1% |
| Bayesian repurchase, short full-likelihood chain | 9.68137 | 4.27802 | 2.26× | 55.8% |
| Bayesian repurchase, 270 flows, cold cache | 0.24007 | 0.08672 | 2.77× | 63.9% |
| Bayesian repurchase, 24 flows, 550 states, cold cache | 1.14724 | 0.49746 | 2.31× | 56.6% |
| AR(1) repurchase, one GMM evaluation | 0.03941 | 0.02793 | 1.41× | 29.1% |
| AR(1) repurchase, one joint likelihood | 0.51541 | 0.47649 | 1.08× | 7.6% |

Across the two PyBLP versions, all **94 saved numerical outputs** matched in shape, data type and bytes. These include 13 outputs from Petrin, 39 across three automobile stages, and 42 across the dynamic cases. The entire static automobile optimizer trace agreed. This establishes numerical identity for these comparisons on this system. It does not bound rounding differences on other platforms or in other specifications.

A separate [six-worker Petrin check](unified-3/petrin-six.txt) took **29.34 s** on unified.2 and **23.52 s** on unified.3, a **1.25×** speedup. This was one pair of fits. The new six-worker output also matched the new one-worker output byte for byte.

## Conditions

The runs used Python 3.13.13, NumPy 2.5.1 and SciPy 1.18.0 on Apple Silicon. Each pair used fresh processes in alternating order. BLAS was limited to one thread. The regression suite ran separately from the timed comparisons. These are measurements on one Mac. The ranges in the logs show how much results varied.

## Petrin and the CEX survey

The [Petrin timing driver](petrin_pair.py) runs the [Petrin replication](petrin.py) with each installation selected by path. This specification comes from the original pyblp_fast benchmark. It reads the bundled 2,407 product observations and 13,000 agent rows across 13 markets. Ten CEX moments cover age and family size conditional on four vehicle categories, and new vehicle purchases conditional on two income groups. Each fit includes both GMM steps, the optimizer, Hessian calculations, clustered inference and all micro-moment evaluations. Data preparation and imports are outside the timer.

The original and updated runs use the same analytical derivatives and optimizer. The new implementation reuses market data during each GMM step and reuses pricing derivatives at the same parameter vector. For first-choice moments it verifies category membership and agent-only survey weights in compiled code when available. It skips a covariance product only when the two verified categories are disjoint and the contributions are finite. Arbitrary callbacks, other weight layouts and second choices retain their existing handling.

[Raw Petrin timings](unified-3/petrin.txt) and [saved Petrin arrays](unified-3/petrin.npz) include all ten micro-moment residuals, nonlinear and linear estimates, gradient, Hessian, weighting and parameter covariance matrices. The results archive retains a representative fit from each version.

### A separate adjoint experiment

The [Petrin contribution](../contributions/matheconlib/docs/petrin-micro/README.md) applies implicit differentiation to the ten conditional survey ratios. After inversion, one scalar gradient took 184.22 ms by forward differentiation and 44.58 ms by the adjoint, a 4.13× speedup over [nine alternating pairs](../contributions/matheconlib/docs/petrin-micro/timings.txt). The full fit above uses PyBLP's forward derivatives. This new experiment does not change the default solver. The experiment matched all 130 entries of PyBLP's residual Jacobian after reversing the sign, with a maximum absolute error of 7.04 × 10⁻¹⁵. A separate directional finite difference re-inverted demand after both perturbations.

## Static automobile comparison

The [automobile timing driver](automobile.py) runs the [published Python specification and independent Rust estimator](https://github.com/matheconlib/matheconlib/blob/9af71eb8acaa8b9aaec4d5695ed67d5e3ef0c287/docs/automobile-blp/README.md). Both input CSVs matched the published checksums. The sample has 2,217 product-years, 20 annual markets and 200 weighted draws per year. The timer includes the preliminary weight update, joint demand and supply estimation, two GMM optimizations and clustered inference for 27 parameters. Compilation, file input, design construction, validation and pricing experiments are excluded. This fit contains no Petrin survey moments or dynamic repurchase decisions.

### What the Aguiar implementation changes

PyBLP already factors non-nested share updates into two matrix-vector products and concentrates out linear coefficients. The specialized estimator carries an inverse Broyden approximation across nonlinear trials, switches to a Newton step when needed, and differentiates the scalar criterion by an adjoint calculation. It computes full forward derivatives separately for inference. Its workers divide independent markets between them. The updated PyBLP retains its original fixed-point iteration and forward sensitivity calculations to preserve its numerical path. Market and pricing inputs can still be reused within those calculations.

### Separate Rust fit

The times below are medians of five runs of Victor H. Aguiar’s original executable per worker count, on the same Mac. The two PyBLP baselines in this table both use one worker. Only the first row holds the worker count fixed.

| Rust workers | Rust time (s) | Speedup over unified.2 | Speedup over unified.3 |
|---:|---:|---:|---:|
| 1 | 2.78319 | 8.45× | 6.99× |
| 4 | 1.63482 | 14.39× | 11.90× |
| 7 | 1.36957 | 17.18× | 14.20× |

The optional `pyblp.automobile.fit` engine was compiled from the wheel and [checked against the original executable](unified-3/wheel-native.txt). All 24 stage arrays and the optimization trace matched byte for byte with one and seven workers. The engine is specific to the fixed 200-draw specification on Apple Silicon. The [source notice](../pyblp/automobile/NOTICE.txt) identifies the exact revision and optimizer.

The Rust and PyBLP estimators produced **different floating-point results**. All 51 upstream accuracy checks passed. The largest absolute differences were 5.49 × 10⁻⁶ in coefficients, 6.81 × 10⁻⁶ in standard errors and 4.17 × 10⁻⁶ in the objective. For the original PyBLP numerical path, use `Problem.solve`. The Rust timing cannot be extrapolated to Petrin, dynamic repurchases or posterior sampling.

[Raw automobile runs](unified-3/auto.txt) · [Timings](unified-3/auto-times.json) · [PyBLP stage results](unified-3/auto.npz) · [Independent Rust checks](unified-3/auto-accuracy.csv) · [Coefficient and standard-error gaps](unified-3/auto-estimates.csv)

## Dynamic repurchase

The self-contained [repurchase timing driver](repurchase.py) generates panels with a fixed seed. The two Bayesian regimes are fixed. The 270-flow test has six periods, nine products and five types. The larger value grid uses 50 inclusive-value points, 11 belief points, 15 quadrature nodes and a discount factor of 0.8. The other Bayesian tests use a 10 by 5 grid with five quadrature nodes and a discount factor of 0.4. The fitted AR(1) tests use the same products and types and estimate the transition law from the inclusive-value path.

Each cold panel measurement starts with empty grid and Bellman caches. The quasi-Bayesian objective evaluates one off-start parameter vector on the six-period, nine-product, five-type panel. Each full likelihood includes demand and supply on six periods, three products and four types. Its full change-of-variables calculation retains the original finite differences. The short chains use four periods, two products and three types, three warmup iterations and six saved draws, one chain and seed 82. They measure implementation consistency and throughput. They are too short for inference.

Profiling the old quasi-Bayesian evaluation attributed 12.16 of 12.48 profiled seconds to 9,419 Bellman cache misses. Profiling adds overhead. The elapsed times in the table come from separate unprofiled runs.

The Newton solver reuses a checked sparse layout and SuperLU column order, refactors all numerical values and leaves row pivoting to SuperLU. The solver repeats the original sparse construction if a structural zero appears. Interpolation retains the summation order. A solve at fixed mean utilities reuses the value function of each holding and can project independent perturbations together. The projection buffer is temporary and limited by a size check. The original routines handle oversized problems and failed Bellman solves.

[Raw dynamic timings and differences](unified-3/repurchase.txt) · [Saved dynamic output arrays](unified-3/repurchase.npz)

A separate [randomized test](repurchase_stress.py) compared independent grids with the dynamic optimizations switched off and on. It used 100 grids, six settings per grid, priors of 0, 0.4 and 1, high discounts, underflowing probabilities and exit hazards from 0 to 1. All [600 pairs](unified-3/stress.txt) converged with identical values, derivatives, iteration counts and flags.

## Reproduction

The [examples](../examples/README.md) also exercise common pricing and Box–Cox quantities, income sieves under both posterior targets, and joint versus nested repurchase inversion. The [example outputs](unified-3/examples.txt) include an optional sparse MPEC check. The MPEC and nested optimizers use separate tolerances. Their differences are excluded from the exact comparisons above.

Run from the unified project directory with NumPy, SciPy, the package dependencies and pandas installed. The paired drivers expect the previous installation in `.venv/previous/unified.2/site-packages`. All three paired drivers accept `--previous` and `--current` to select other installations. Use directories containing the respective `pyblp` packages. Each timing run creates its own output directory.

```sh
.venv/bin/python -B benchmarks/verify_results.py
.venv/bin/python -B benchmarks/petrin_reference.py
.venv/bin/python -B contributions/matheconlib/docs/petrin-micro/petrin.py
.venv/bin/python -B benchmarks/repurchase.py
.venv/bin/python -B benchmarks/repurchase_stress.py
.venv/bin/python -B benchmarks/petrin_pair.py
.venv/bin/python -B benchmarks/petrin_pair.py --processes 6 --runs 1
.venv/bin/python -B benchmarks/automobile.py
```

[Verify results](verify_results.py) checks the saved arrays, all ten medians and the Rust tolerances using NumPy alone. [Recompute the Petrin reference](petrin_reference.py) to compare the standalone example with the current PyBLP Jacobian. The sample-data calculation also runs with the original PyBLP sample independently of the unified package.

The automobile comparison uses the [pinned Python reference](automobile-reference/NOTICE.txt) and a separately compiled executable. To reproduce it on a second compatible Mac, build the executable with `pyblp.automobile.build` as described in the [package instructions](../README.md) and pass `benchmarks/automobile-reference` and the executable path as the two positional arguments. The ordinary Python package runs without Rust. The repository contains the new release. Supply the older installation separately for paired measurements.

See the [wheel test summary](unified-3/tests.txt) for regression counts. The focused checks cover sparse fallback, simultaneous solves, first-choice callbacks, price derivatives, active agent subsets, burn-in, and rejected or malformed inputs. The scripts validate numerical agreement independently of elapsed time.
