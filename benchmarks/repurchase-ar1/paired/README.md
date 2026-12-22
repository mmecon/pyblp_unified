# Faster estimation of dynamic car demand

The German car model took **8m 47.18s in an early run** and **4m 08.38s at the median of three later runs** on an M1 Pro. The elapsed time fell by 52.9% across several revisions and changes in machine load. The latest experiment asks a narrower question. Can we update the two sides of each household's value function together and reproduce the previous optimized fit exactly?

[Full-fit timings](results/timings.csv) · [Earlier runs](results/history.csv) · [Household trials](results/eight_pairs.csv) · [Petrin estimates and SEs](results/petrin_parameters.csv) · [German audit](results/german_audit.json)

## What the latest change saved

We ran each solver once for each model, sequentially, with the paired solver first. Other estimation jobs shared the Mac. Both versions used the same inputs, GMM weights protocol, stopping rules and clustered inference within each model.

| Dynamic model | Previous solver | Paired solver | Elapsed time saved | CPU time saved |
|---|---:|---:|---:|---:|
| German cars | 11m 46.84s | 10m 18.83s | 88.01s (12.5%) | 69.62 CPU-s (4.2%) |
| Petrin with ten micro-moments | 5m 12.91s | 4m 34.73s | 38.18s (12.2%) | 66.30 CPU-s (9.5%) |

The German paired run averaged 2.57 cores versus 2.35 for the previous solver. The extra capacity contributed to the wall-time gain. CPU seconds sum user and system time across cores, including process startup. The elapsed figures use the internal clocks defined below. See the [calculations](results/comparison.csv).

### Repeated household tests

We evaluated the same inputs with each implementation, alternating which ran first and keeping all trials. Both used eight workers. Savings compare the summed times across all pairs within a model. These measurements isolate the household update.

| Model | Input states | Paired trials | Elapsed time saved | CPU time saved | Lower CPU | Lower elapsed time |
|---|---:|---:|---:|---:|---:|---:|
| German cars | 3 | 60 | 8.9% | 6.0% | 57/60 | 40/60 |
| Dynamic Petrin | 4 | 64 | 13.2% | 13.6% | 63/64 | 50/64 |

Each pair in the [German](results/eight_de.json) and [Petrin](results/eight_us.json) records stores the previous solver first and the paired solver second, regardless of execution order. Each measurement holds elapsed and CPU seconds, in that order. Run `python3 check_results.py` on any platform to recompute the comparisons from the published records using only the standard library.

## What changed in the code

For each household the Bellman grid extends in both directions from zero. The two sides share a transition matrix but have different choice probabilities. The [paired solver](petrin/engine/paired/reuse4/bellman13.hpp) assigns the two sides to separate double-precision lanes of an Apple Silicon vector.

* The [linear algebra](petrin/engine/paired/reuse4/duo.hpp) factors two 25 × 25 Newton systems at once and preserves the operation order within each triangular solve.
* Each side keeps its own residual, step length and stopping test. The solver freezes a side that has converged. When one side exhausts its grid, the other finishes with the scalar routine.
* The code pairs Taylor calculations and year projections. Hermite interpolation processes adjacent years together. [Workers](petrin/engine/paired/reuse4/panel.cpp) retain allocated space, reset the state for each household and combine blocks in a fixed order.

Both Petrin versions already use the [two-output reverse pass](petrin/engine/optimized/paired7/reverse.cpp), [firm pricing factors](petrin/engine/optimized/cost_cache.py) and [ordered parallel products](petrin/engine/optimized/threaded.py). The new comparison changes the forward household solver. These additional benchmarks leave the library defaults unchanged.

## Scope of the clocks and numerical checks

**German cars, 2012–23.** Each run starts from the same saved 512-draw first-stage estimate. It times the entire 2,048-draw continuation with 6,116 products and 1,085 clusters, including setup, both weights and GMM stages, derivatives, clustered inference and checkpoints. The original 512-draw estimation is outside that clock.

The [historical sequence](results/history.csv) went from 527.18 to 437.57 and 291.85 seconds. Later changes included vectorized household calculations, annual products, pricing and fixed-effect precomputation. The next three runs took 232.41, 248.38 and 454.54 seconds. **All three count** toward the 248.38-second median. They predate the paired solver. Only one broke four minutes.

The two shared-load fits match the 291.85-second accelerated reference across 31 stored fields at each endpoint, 375 evaluations, 127 optimizer iterations and 43 checkpoints after removing timings. Each used 4,099 fixed-point passes. All 34 free estimates and their clustered SEs matched in each stage. The older research archive stopped at a slightly different endpoint, with a maximum relative SE difference of about 1.95%. The [public audit](results/german_audit.json) reports field differences and counts. We keep the original German data, fitted levels, checkpoints and compiler training profile private. The public German code tests the two household implementations on synthetic data without the private profile. It cannot reproduce the full German estimation independently.

**Dynamic Petrin, 1981–93.** This is a dynamic extension of the public [minivan sample](https://pyblp.readthedocs.io/en/stable/_notebooks/tutorial/petrin.html), with 2,407 products, 1,000 household types and [ten CEX micro-moments](results/petrin_micro.csv). We match each year's cross-section to 1981 by minimizing squared rank distances over tastes, income and demographics. This imposes persistence while preserving the annual draws. Actual ownership histories are unobserved. Both applications use fitted AR(1) expectations. The [four-year example with Bayesian learning](../README.md) is a separate exercise.

The [Petrin clock](petrin/engine/timed.py) begins with a static SQUAREM starting vector and includes a new dynamic pilot, both clustered GMM stages, strict second-stage refinement, derivatives, inference and output. It excludes the static fit, compilation, Python startup and post-fit checks. We retain all 13 nonlinear and 25 profiled linear coefficients. At the final weight the objective is 206.42981521587527. The inside intercept is −0.7282361553 with clustered SE 1.7535483247. Its change from the refined reference is zero. An earlier gap of roughly 0.83 standard errors involved a different stopping point.

The [reference check](verify_fit.py) compares both the initial and refined outputs with [saved fingerprints](results/petrin_reference.json). It checks data types, shapes and bytes of saved arrays, the non-timing columns of 98 evaluation and 87 derivative records, derivative and refinement logs, convergence flags, 1,051 nonlinear passes and 519 perturbations. Both versions matched, including every reported coefficient, SE and micro-moment in each stage. Numerical identity applies to the checked outputs and toolchain. Different math libraries, compilers or hardware can change rounding.

## Run the public examples

The native examples require Apple Silicon macOS and Apple Clang with Accelerate. Use a fresh checkout. From the repository root, in a Python environment with Unified PyBLP's dependencies installed, run the following.

```bash
python3 -m pip install . pandas threadpoolctl
cd benchmarks/repurchase-ar1/paired
python3 check_results.py
bash build.sh
python3 -B german/compare.py
bash run.sh test_paired paired
python3 -B verify_fit.py test_paired
bash run.sh test_previous previous
python3 -B verify_fit.py test_previous test_paired
```

The build retains existing binaries and runs a check of 10,000 paired factorizations and 120,000 scalar solutions. The synthetic German test compares six configurations with one or eight workers, including the full grid. Each new Petrin fit needs an unused tag. The runner reads the four static inputs in [squarem6.npz](petrin/squarem6.npz) and the four Petrin CSVs shipped in [pyblp/data](../../../pyblp/data). It reads no saved dynamic solution. It writes into `petrin/engine/TAG` and `petrin/engine/TAG_final`. Use `uninterrupted_seconds` in the latter's `continuous.json` for the total. The reference check runs separately and fails on any mismatch.

Tested on an Apple M1 Pro with macOS 27.0.1, Apple Clang 21, Python 3.13.13, Unified PyBLP 1.3.0+unified.8, NumPy 2.5.1, SciPy 1.18.0, pandas 3.0.3, threadpoolctl 3.6.0 and OpenBLAS 0.3.33 with OpenMP. A generic pip install can select a different BLAS. The script sets the thread counts and requires assertions enabled. Use a clean build directory if you change compiler options.

## Can dynamic Petrin stay under two minutes?

Three earlier runs of the previous optimized solver took 110.03, 108.86 and 111.91 seconds on a lighter workload. The shared-load comparison above shows why it is important to record CPU availability. A useful next test would be two sets of seven fresh fits on a dedicated Mac, reporting every time and checking each against the same refined reference. The target would be **all 14 under 120 seconds**.

The [component timings](results/petrin_profile.json) put 132.73 seconds into the objective and inversion and 66.07 seconds into perturbed paths and projection. Together those operations account for 72.4% of the paired run. These component clocks span stages and should not be added to the stage totals.

For background on the joint inversion, see [Takeshi Fukasawa, Fast and Simple Inner-loop Algorithms of Static / Dynamic BLP Estimations, §6.2.2](https://arxiv.org/abs/2404.04494v5). The [MathEconLib discussion](https://github.com/matheconlib/matheconlib/pull/957) covers the related small-example checks and derivatives.
 
## Clean package check

We rebuilt both public solvers and ran the example above against the public data. Both fresh Petrin fits passed the same reference check. The paired fit ran first (257.05 seconds), followed by the previous solver (287.63 seconds). This [separate check](results/package_check.json) saved 30.58 seconds, or 10.6%, on a shared machine. We kept it separate from the instrumented full-fit comparison. Both German kernels matched on all six synthetic configurations, each taking 21 cycles.
