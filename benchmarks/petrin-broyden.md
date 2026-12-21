# Full two-step Petrin estimation with persistent Rust workers

See also the [two seven-pair series against MathEconLib’s newer persistent workers](petrin-workers.md), including the component timings at all seven common points.

On an Apple M1 Pro, five fresh fits took **1.626 seconds** at the median inside the estimator and **1.657 seconds** through Python. The persistent version finished first in all five pairs against [Victor H. Aguiar’s MathEconLib implementation](https://github.com/matheconlib/matheconlib/tree/3debf748983c124ca3d96f4dc796520d3fe2db9c/docs/petrin). The native median fell by 0.179 seconds (9.9%, or 1.11×). These numbers describe the fixed Petrin tutorial.

| Six workers | Pair 1 | Pair 2 | Pair 3 | Pair 4 | Pair 5 | Median seconds |
|---|---:|---:|---:|---:|---:|---:|
| Original Rust and Broyden | 1.7944 | 1.8542 | 1.8453 | 1.8056 | 1.7942 | **1.8056** |
| Unified.8 Rust and Broyden | 1.6264 | 1.5917 | 1.7138 | 1.6763 | 1.6073 | **1.6264** |
| Same unified.8 fits from Python | 1.6574 | 1.6248 | 1.7493 | 1.7118 | 1.6400 | **1.6574** |

The [paired trials](petrin-broyden/timings.csv) alternate which implementation runs first. Each trial starts a fresh process. Both internal timers start after reading data and building the design. They include the pilot, worker startup, two BFGS optimizations, share inversion, supply, ten CEX ratios, clustered weighting updates, forward Jacobians, standard errors and both finite-difference Hessians. Persistent worker shutdown is included. Result serialization and post-fit price diagnostics are outside both internal timers. The Python call additionally includes checking the three input hashes, starting the executable, loading data, constructing the design, transferring results and validating the output. It excludes importing Python modules and the one-time build. The Python row measures the same five fits as the second row.

## What changed

[PR #959](https://github.com/matheconlib/matheconlib/pull/959) supplies the Rust estimator, safeguarded inverse Broyden inversion, combined adjoint, profiled IV and full inference. Broyden uses warm starts, an initial outside-share correction and Newton fallback. The inner residual tolerance is 5e-14 and BFGS uses a gradient target of 1e-4. The estimator uses the 13 original markets, 2,407 products and 1,000 draws per market. There are 13 nonlinear and 25 linear parameters.

The [worker pool](../pyblp/petrin_native/src/workers.rs) carries the existing persistent-market approach into Rust. Each thread owns a fixed set of markets balanced by product count squared. It retains the solved probabilities and markup state between the forward and reverse passes. The main thread combines results in market order. The [pricing code](../pyblp/petrin_native/src/market.rs) reuses the utility matrix and firm buffers, accumulates the diagonal contiguously and computes each household’s slope weight once. The [adjoint](../pyblp/petrin_native/src/adjoint.rs) processes four draws together while retaining the order of sums. No fit uses a previous trial’s estimates.

The [early prototype](petrin-broyden/prototype.csv) with persistent workers and utility reuse took 1.918 seconds versus 1.894 for the original in a separate series. That version showed no speed gain. The reported gain applies to the complete set of changes.

## Numerical audit

**Against the pinned Rust source** all 73 non-timing result groups from the pilot and both steps matched byte for byte in all ten fits. This includes the Hessians, standard errors and convergence counts. The digest is `58fff012b751bb48b9e9eb7115ce419e7cd655d78a081cf4c02c4c5278ed1a68`. Step one reached 129.756770883518 after 48 iterations and 55 evaluations. Step two reached 182.719526404442 after 24 iterations and 31 evaluations, with maximum absolute gradient 4.35e-5. Its largest log share residual was 3.73e-14.

Separate instrumented builds compared [136 adjoint score calls](petrin-broyden/calls.csv), including the Hessian probes, and [seven common points](petrin-broyden/common.csv). The inputs, objective, gradient, inverted utilities, transformed costs, survey errors and weighted moments were byte-identical between Rust versions. The seven independent forward evaluations also matched. The [largest forward versus adjoint gradient discrepancy](petrin-broyden/seven.csv) was 6.02e-10. Against the older PyBLP archive at the same seven points the maximum objective and gradient differences were 9.24e-10 and 3.73e-5 respectively.

**Against unified.7** the new method changes arithmetic, including share inversion, linear algebra through Accelerate and IV residual refinement. Only 8 of 56 saved fields matched exactly. In both steps all 38 coefficients, their standard errors, the ten micro predictions and the objective passed `rtol=1e-5, atol=1e-8`. The table gives maximum absolute differences from the [archived adjoint fit](petrin-959/adjoint-1.npz). The [complete comparison](petrin-broyden/versus-unified7.csv) includes every saved field.

| Quantity | Step 1 | Step 2 |
|---|---:|---:|
| Coefficients | 2.56e-7 | 3.53e-6 |
| Standard errors | 4.27e-8 | 7.38e-7 |
| Micro predictions | 5.20e-10 | 1.29e-8 |
| Objective | 1.52e-9 | 9.13e-8 |
| Gradient | 2.53e-8 | 6.22e-7 |
| Diagnostic Hessian | 0.8541 | 1.1876 |

The Hessian uses a central half-step of approximately 7.45e-9, so small gradient changes can affect curvature diagnostics. Standard errors come from the full moment Jacobian and clustered covariance. For strict unified.7 replication use `petrin_rust=True` inside `pyblp.parallel(6)`. A new SQUAREM fit took 6.963 seconds and matched all 56 fields and the entire [139-call trace](petrin-broyden/squarem.csv) byte for byte. Its [previous six-run median](petrin-rust.md) was 6.873 seconds. The ratio to 1.657 seconds is about 4.15× across different solvers and timing series.

## Use and reproduce

This opt-in API supports the bundled static tutorial on Apple Silicon macOS with Accelerate. The wheel includes source and [attribution](../pyblp/petrin_native/NOTICE.txt). The measurements used macOS 27.0.1 arm64, rustc 1.100.1, Python 3.13.13, NumPy 2.5.1 and SciPy 1.18.0. Linear algebra threads were limited to one per worker. Different math libraries, processors and toolchains can change rounding or timing.

```python
import pyblp
pyblp.petrin.build_broyden()  # Once per installation, with rustc on PATH
result = pyblp.petrin.fit_broyden(workers=6)
print(result.elapsed, result.wall_time, result.final.objective)
print(result.final.parameters.ravel(), result.final.se)
print(result.pilot.updated_W.shape, result.first.converged, result.final.converged)
```

From the project directory, set `SRC` to an absolute path to the original `docs/petrin/src` at commit `3debf748983c124ca3d96f4dc796520d3fe2db9c`. Use fresh output directories. The audit adds tracing only to separate copies of the sources.

```sh
ROOT="$PWD"
(cd "$SRC" && shasum -a 256 -c "$ROOT/benchmarks/petrin-broyden/upstream-sha256.txt")
rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C codegen-units=1 -D warnings "$SRC/main.rs" -o victor-fit
python benchmarks/petrin_broyden.py fresh --victor ./victor-fit
python benchmarks/petrin_broyden_audit.py fresh-audit --original "$SRC"
python benchmarks/verify_petrin_broyden.py --fits fresh --audit fresh-audit --raw fresh
python benchmarks/verify_petrin_broyden.py
```

The last command checks the published summaries. Supplying `--raw` also verifies the saved arrays, logged times and all field differences. The local raw benchmark files are separate from the source distribution.
