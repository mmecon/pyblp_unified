# Petrin with ten survey moments on an Apple M1 Pro

**The combined adjoint cut the one-worker median from 45.66 to 26.53 seconds, saving 19.12 seconds per complete fit (41.9%).** In this unified.5 comparison the fastest verified configuration was the existing forward solver with six workers at 16.69 seconds. It reproduced every saved forward output exactly. For a single worker, the new option speeds up the optimizer while giving slightly different last digits.

## Complete two-step estimation

| Method | Workers | Elapsed seconds by trial | Median seconds | Speedup over stock at one worker |
|---|---:|---|---:|---:|
| Stock PyBLP 1.3.0 | 1 | 909.90 | 909.90 | 1.00× |
| Unified.4 forward | 1 | 47.62, 45.66, 42.76 | 45.66 | 19.93× |
| Unified.5 combined adjoint | 1 | 26.88, 26.53, 25.88 | 26.53 | 34.29× |
| Unified.4 forward | 6 | 15.93, 17.07, 16.69 | 16.69 | Different worker count |

The incremental gain from [Victor H. Aguiar’s MathEconLib #959](https://github.com/matheconlib/matheconlib/pull/959) was **1.72×** versus the unified forward solver at the same worker count. The earlier [4.13× measurement](../contributions/matheconlib/docs/petrin-micro/README.md) covered the survey gradient after share inversion. The comparison above includes the full optimization and inference.

The [timings](petrin-959/timings.csv) record every comparison trial. Each started in a fresh interpreter. The clock ran from just before entering the worker context and calling `solve` through completion of the fit and exit from the worker context. Imports, reading CSV files, problem construction and writing results were outside the timer. The long stock run was measured once. The comparison runs were sequenced, with some unrelated development, testing and diagnostic work running on other cores during stock and some forward measurements. These are elapsed times on a working Mac. Performance can vary with CPU load, numerical libraries, specification and draw count.

All three methods used 2,407 product observations, 13 markets, 13,000 agent rows, 13 free nonlinear parameters and 10 CEX ratios. They used the same PyBLP Petrin files, formulation, start, integration draws, clustered weighting updates and clustered covariance estimation. BFGS used `gtol=1e-4`, SQUAREM used `atol=1e-13`, and the default Hessian checks were enabled. The initial weighting update, both GMM steps, finite differences and final forward Jacobians are included. Each method took 48 and 24 BFGS iterations with 55 and 31 objective evaluations as reported by PyBLP for the two optimization steps. All fixed points and both optimizations converged.

The threaded adjoint prototype took 18.99, 18.24 and 19.59 seconds with six workers. Its step-one iteration counts varied from 43 to 53 and the estimates changed across repetitions. It was slower than six-worker forward and failed the reproducibility test. It is excluded from the package and the timing ratios. The unified.5 adjoint ran serially. [Unified.6 adds a separate process-based solver](petrin-parallel.md). The standard forward method continues to support `pyblp.parallel`.

## Agreement and limits

| Method | Step 1 objective | Step 2 objective | Step 2 maximum absolute gradient |
|---|---:|---:|---:|
| Stock | 129.756770885142 | 182.719526007182 | 4.365 × 10⁻⁵ |
| Unified forward | 129.756770885047 | 182.719526314288 | 4.386 × 10⁻⁵ |
| Combined adjoint | 129.756770885034 | 182.719526313108 | 4.291 × 10⁻⁵ |

**Independent fits differ in floating-point arithmetic.** All 38 coefficients, all 38 standard errors, the objectives and the 10 predicted survey values passed NumPy’s `allclose` check with `rtol=1e-5, atol=1e-8` in both steps against both references. This is a numerical comparison of those quantities. Other fields, including finite-difference Hessians, have their own error scales. The largest coefficient change versus unified forward was 0.00000353 of its forward standard error. Even stock and unified forward differed by up to 1.63 × 10⁻⁶ in their final coefficients.

| Largest absolute difference in step 2 | Adjoint vs unified forward | Adjoint vs stock |
|---|---:|---:|
| Objective | 1.18 × 10⁻⁹ | 3.06 × 10⁻⁷ |
| Coefficients | 6.39 × 10⁻⁶ | 4.76 × 10⁻⁶ |
| Clustered standard errors | 1.03 × 10⁻⁶ | 8.96 × 10⁻⁷ |
| Survey residuals | 2.18 × 10⁻⁸ | 1.67 × 10⁻⁸ |
| Demand residuals | 1.01 × 10⁻⁶ | 1.06 × 10⁻⁶ |
| Supply residuals | 2.19 × 10⁻⁷ | 1.69 × 10⁻⁷ |
| Objective gradient | 9.51 × 10⁻⁷ | 7.37 × 10⁻⁷ |
| Finite-difference Hessian | 2.955 | 3.383 |

The [full comparison](petrin-959/differences.csv) covers all 56 fields from both steps, including the weighting matrices, covariance estimates, Jacobians and solver status. The [stock](petrin-959/stock-1.npz), [forward](petrin-959/unified-1.npz) and [adjoint](petrin-959/adjoint-1.npz) archives retain the first full result for each method. Each timing row includes a digest over shapes, data types and raw output bytes. Repetitions within each released method matched byte for byte. Across methods only 9 of 56 outputs matched exactly between forward and adjoint and 8 of 56 between stock and adjoint.

### Matched-input tests

In a separate [audit of 136 scalar evaluations](petrin-959/audit.csv), both methods independently inverted demand and recovered costs at the same parameters and weights. The optimizer received the forward results to hold its path fixed. This replay reproduced all 56 unified.4 outputs byte for byte. No calculation fell back to forward mode in the checked adjoint evaluations. Mean utilities and log marginal costs were identical at each point. Maximum absolute differences were 5.23 × 10⁻¹² for the objective, 6.53 × 10⁻⁹ for a gradient component and 8.08 × 10⁻¹⁴ for a survey residual. The replay is excluded from the timing comparisons.

We also measured one objective and gradient at each of seven common points using the unified forward step-two weighting matrix. Each evaluation reran share inversion and markup recovery. Median times were **6.777 s for stock**, **0.333 s for unified.4** and **0.200 s for the adjoint**, a 1.67× gain over unified.4. The maximum absolute component difference between adjoint and unified forward was 3.56 × 10⁻⁸. Compared with stock the maximum was 7.51 × 10⁻⁵ at the starting point, where the component was about 271.13. The existing unified forward implementation already differed from stock by 7.51 × 10⁻⁵ at that point. At the fitted point the stock-to-adjoint gradient gap was 7.72 × 10⁻⁶.

Along a fixed random direction at the midpoint between start and fitted parameters, the analytic adjoint derivative was 2.87544284. A fourth-order central difference of independently re-inverted forward objectives was 2.87544730, an absolute gap of 4.46 × 10⁻⁶. The raw [stock](petrin-959/stock-gradient.npz), [unified.4](petrin-959/base-gradient.npz) and [unified.5](petrin-959/work-gradient.npz) probes contain the seven parameter vectors, weighting matrix, scores, residuals and individual timings.

### Curvature check

PyBLP computes Hessians from gradients at offsets of about ±7.45 × 10⁻⁹. The smallest reported step-two eigenvalues were −0.24873 for stock, +0.36694 for unified forward and +0.23807 for the adjoint. This discrepancy matters for interpreting the second-order check. We [rechecked the stock direction](petrin-959/curvature.txt) at the stock solution and weighting matrix. At offsets of ±0.001 and ±0.0001, stock and both unified methods gave directional curvature close to **+0.703** from their gradients. Differences of objective values also gave positive curvature. With ±0.0001 for all 13 coordinates, the unified forward and adjoint Hessians had minimum eigenvalues of 0.3938791 and 0.3938797. This suggests numerical sensitivity at the default step. The reported fits above retain the original Hessian settings and outputs.

## Implementation

[The numerical code](../pyblp/petrin.py) implements the joint derivative from [the Lean example](https://github.com/matheconlib/matheconlib/blob/b9b469860fae6ce9e36f4f659986c45064006051/MathEconLibExamples/Econometrics/PetrinSurveyAdjoint.lean). The proof concerns the derivative under its mathematical hypotheses. Floating-point runs require separate validation.

With share matching, the eight age and family-size conditional means have denominators determined by observed vehicle shares. The other two denominators count the relevant income groups including nonbuyers. The combined derivative uses all entries of the current weighted moment vector, including cross-block terms. It applies the transposed markup inverse, adds the ten survey contributions to the utility equation, solves that equation once per market and contracts the result against the parameter directions. Direct price-slope and survey-numerator terms remain in the derivative.

Use `pyblp.petrin.micro_moments(targets)` for the tutorial ratios, then pass `petrin_adjoint=True` to `Problem.solve`. The implementation checks the survey and model structure. It falls back to forward derivatives on share mismatch, clipped shares, numerical errors or a failed adjoint solve. The scalar callback exposes the objective gradient, with unavailable observation-level and survey Jacobians marked as NaN. Full forward derivatives remain available for the weighting updates, standard errors and reported step results. The option is specific to this static tutorial. No inference about dynamic or Bayesian runtime follows from this benchmark.

## Reproduction

The Mac ran macOS 27.0.1 arm64, Python 3.13.13, NumPy 2.5.1, SciPy 1.18.0 and pandas 3.0.3. Stock was the PyPI 1.3.0 wheel with SHA-256 `f9a91786dad31436450c6455f9c3607a87b707bc9cac27b301b0f5bbaf66bca9`. The earlier unified source was [unified.4](https://github.com/mmecon/pyblp_unified/tree/7f0e6f11e839aa362c72ca8c7653985518841ffd). After excluding the threaded prototype, a separate check of the final wheel reproduced all 56 fields from the three serial adjoint trials and all 56 fields from the parallel forward trials. These validation runs took 26.79 s and 22.73 s respectively while other tests ran. They are outside the comparison medians.

From the project directory, check the saved evidence with

```sh
.venv/bin/python benchmarks/petrin_compare.py
.venv/bin/python benchmarks/petrin_verify.py
```

Adding `--strict` to the comparison command intentionally returns a failure for the cross-method byte differences. To run new fits with the same dependencies, set `STOCK` and `PREVIOUS` to the respective directories containing the stock and unified.4 `pyblp` folders. Use new output names on each trial.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
PYBLP_PATH="$STOCK" .venv/bin/python benchmarks/petrin_fit.py stock-1.npz
PYBLP_PATH="$PREVIOUS" .venv/bin/python benchmarks/petrin_fit.py unified-1.npz
PYBLP_PATH="$PWD" .venv/bin/python benchmarks/petrin_fit.py adjoint-1.npz --adjoint
PYBLP_PATH="$PREVIOUS" .venv/bin/python benchmarks/petrin_fit.py unified-six-1.npz --processes 6
.venv/bin/python benchmarks/petrin_compare.py .
.venv/bin/python benchmarks/petrin_audit.py unified-1.npz audit.csv
PYBLP_PATH="$STOCK" .venv/bin/python benchmarks/petrin_gradient.py unified-1.npz --forward-only --repeats 1 --output stock-gradient.npz
PYBLP_PATH="$PREVIOUS" .venv/bin/python benchmarks/petrin_gradient.py unified-1.npz --forward-only --repeats 1 --output base-gradient.npz
.venv/bin/python benchmarks/petrin_gradient.py unified-1.npz --repeats 1 --output work-gradient.npz
.venv/bin/python benchmarks/petrin_verify.py .
PYBLP_PATH="$STOCK" .venv/bin/python benchmarks/petrin_curvature.py stock-1.npz
PYBLP_PATH="$PREVIOUS" .venv/bin/python benchmarks/petrin_curvature.py stock-1.npz --matrix
.venv/bin/python benchmarks/petrin_curvature.py stock-1.npz --adjoint --matrix
```
