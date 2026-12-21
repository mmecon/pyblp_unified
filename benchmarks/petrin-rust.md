# Full two-step Petrin estimation with Rust on an Apple M1 Pro

With the original six-process setup, Rust completed the full estimation in **6.87 seconds** at the median. Against the [original six-worker result](petrin-parallel.md) of 9.331990 seconds, it saved **2.46 seconds (26.3%)**, a **1.36× speedup**. Six shared-memory workers took **7.10 seconds**, a 1.31× speedup over the same original result. Both modes reproduced the combined adjoint in unified.6 exactly.

## Complete fits in seconds

| Implementation | Six trials in order | Median | Speedup vs fresh unified.6 |
|---|---|---:|---:|
| Unified.6 adjoint, six processes | 9.14, 9.05, 9.04, 9.39, 9.32, 9.54 | **9.227** | 1.000× |
| Unified.7 Rust, six processes | 6.92, 6.82, 6.61, 7.24, 7.41, 6.78 | **6.873** | 1.343× |
| Unified.7 Rust, six shared-memory workers | 6.99, 6.91, 7.29, 7.09, 7.11, 7.38 | **7.103** | 1.299× |

Holding the six-process setup fixed, the Rust implementation saved 2.35 seconds (25.5%) compared with the fresh baseline. This includes changes in data reuse and how the market computations are organized. The two Rust medians differ by 0.23 seconds. Compare the ranges before choosing a worker model. The shared-memory version saved 2.12 seconds (23.0%) against the fresh baseline. These are ratios of medians. Wall time varies with system load.

[Individual timings and hashes](petrin-rust/timings.csv) cover 18 fresh interpreters. The [driver](petrin_rust.py) runs each permutation of the three methods once. Each method appears in each position twice. No benchmark or test jobs ran concurrently. The timer starts after data loading and model construction, before starting any workers. It includes worker startup and shutdown, initial weighting, both BFGS optimizations, share inversion, markup recovery, ten CEX ratios, finite-difference Hessians, clustered weighting updates and clustered inference. The one-time Rust build, parent imports and saving the results are outside the timer.

The benchmark used 2,407 product observations, 13 markets, 13,000 agent rows, 13 free nonlinear parameters and 38 total fitted coefficients. BFGS used `gtol=1e-4` and safe linear SQUAREM used `atol=1e-13`. The Mac ran macOS 27.0.1 arm64, Python 3.13.13, NumPy 2.5.1, SciPy 1.18.0, pandas 3.0.3 and LP64 OpenBLAS 0.3.33. Rust was compiled locally with rustc 1.100.1. BLAS and OpenMP thread limits were one per worker. The Rust option sets those limits for the whole fit, including initial weighting, and restores the calling thread’s settings at exit. A separate shared-memory trace under the Mac’s ordinary eight-thread configuration matched the single-threaded BLAS reference at all 139 calls.

A preliminary series before adding automatic thread management gave medians of 9.378 seconds (unified.6), 7.091 seconds (Rust processes) and 7.053 seconds (Rust shared memory). The table uses only the subsequent complete series on the final implementation.

## Numerical checks

All 18 fits converged with the exact same **56 output fields** by shape, dtype and bytes as the [saved adjoint fit](petrin-959/adjoint-1.npz) and the original 9.33-second file on the Mac. The maximum absolute difference across those outputs was zero. This includes both steps' coefficients, mean utilities, transformed costs, micro moments, residuals, gradients, Hessians, Jacobians, weighting matrices, covariance matrices, standard errors and solver status. Timing and implementation metadata are excluded.

| GMM step | Objective | BFGS iterations | Objective evaluations | Maximum absolute gradient |
|---|---:|---:|---:|---:|
| 1 | 129.7567708850339 | 48 | 55 | 4.49548518e-5 |
| 2 | 182.71952631310825 | 24 | 31 | 4.29089407e-5 |

Separate untimed runs recorded [six-process](petrin-rust/processes.csv) and [shared-memory](petrin-rust/threads.csv) traces. Both match the [unified.6 trace](petrin-parallel/parallel-adjoint.csv) at 139 of 139 calls, including the fixed-point iteration counts. The [trace driver](petrin_trace.py) requires all 13 markets to use native calculations for each of the 136 scalar calls, including the Hessian probes. The remaining three calls use the full forward Jacobians for weighting and inference.

This is exact equality on this Mac with the tested data, libraries and tolerances. The earlier [forward versus adjoint comparison](petrin-parallel.md) explains the small differences between those derivative methods. Other hardware, math libraries or specifications can change rounding.

## Implementation and scope

The [optional Rust kernels](../pyblp/petrin.rs) combine share inversion, safe choice probabilities and firm-level price Jacobians. The reverse pass combines the supply and survey directions in [Victor H. Aguiar’s combined adjoint](https://github.com/matheconlib/matheconlib/pull/959). The [Python binding](../pyblp/_petrin_rust.py) keeps fixed agent characteristics, survey weights and private work buffers per market. Each parameter vector gets new probabilities, costs and derivatives. It calls the same OpenBLAS implementation as NumPy, keeps the conditioned LAPACK inverse and SciPy linear solve and sums markets in the original order. Shared-memory workers call native code concurrently. Weighting and reporting remain in PyBLP.

Use this option for the validated static Petrin tutorial with standard ownership, `pseudo_inverses=True`, `pyblp.petrin.micro_moments` and safe linear SQUAREM with its default scheme and infinity norm. You can change `atol` and `max_evaluations`. Exceptional trials such as clipped shares replay through the regular solver. The usual PyBLP options remain available without Rust.

## Reproduction

The wheel contains the Rust source. On Apple Silicon macOS, use a single LP64 OpenBLAS installation with unprefixed CBLAS symbols. Put `rustc` on PATH for the first build. Use fresh output filenames.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -c 'import pyblp; print(pyblp.petrin.build_rust())'
.venv/bin/python benchmarks/petrin_fit.py threads.npz --rust --threads 6
.venv/bin/python benchmarks/petrin_fit.py processes.npz --rust --processes 6
.venv/bin/python benchmarks/petrin_trace.py check.csv --rust --threads 6 --compare benchmarks/petrin-parallel/parallel-adjoint.csv
.venv/bin/python benchmarks/verify_petrin_rust.py
```

To rerun the six permutations, supply a directory containing the previous release's `pyblp` package. The default `--current` is this source checkout. The command creates a new directory containing 18 NPZ files and a CSV. The verifier accepts `--raw` for the raw files corresponding to the published timing table and `--original` for the 9.33-second reference.

```sh
.venv/bin/python benchmarks/petrin_rust.py fresh-fits --previous /path/to/unified.6
```
