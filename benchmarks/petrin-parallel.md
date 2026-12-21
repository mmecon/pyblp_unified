# Six-worker Petrin estimation on an Apple M1 Pro

**The parallel combined adjoint completed the full two-step fit in a median of 9.33 seconds.** It matched the previously released serial adjoint byte for byte. To reproduce earlier forward estimates, use the parallel forward option. It took a median of 13.19 seconds and matched the previous six-worker forward solver byte for byte.

## Full fits

| Method | Workers | Trials, seconds | Median, seconds | Reference for exact comparison |
|---|---:|---|---:|---|
| Unified.5 forward | 6 | 17.71, 15.17, 15.21, 15.37, 16.68 | 15.37 | Forward |
| Unified.6 forward with persistent markets | 6 | 13.16, 13.68, 13.19, 13.13, 13.70 | 13.19 | Forward |
| Unified.5 combined adjoint | 1 | 27.48 | 27.48 | Adjoint |
| Unified.6 combined adjoint | 6 | 9.89, 9.59, 9.16, 9.24, 9.33 | **9.33** | Adjoint |

Compared with the previous six-worker solver, the parallel adjoint was **1.65× faster** and saved 6.04 seconds per fit (39.3%). Compared with the serial adjoint run it was 2.94× faster. Within unified.6, the combined adjoint was 1.41× faster than forward at the same worker count. All five parallel adjoint trials finished below 16 seconds. The slowest took 9.89 seconds. All five new forward trials also finished below 16 seconds.

The [individual trials](petrin-parallel/timings.csv) include a digest of every fitted output array. Each trial ran in a fresh interpreter. The three parallel methods ran five times each in rotating order, with no overlapping benchmark or test jobs. The serial baseline was remeasured once. The timer covered process creation and shutdown, initial weighting, both BFGS optimizations, share inversion, markup recovery, the ten CEX ratios, the default finite-difference Hessians, clustered weighting updates and clustered inference. Reading input files, constructing the problem, imports in the parent and saving results were outside the timer.

The benchmark used the PyBLP tutorial data and draws, with 2,407 product observations in 13 markets, 13,000 agent rows, 13 free nonlinear parameters and 38 total fitted coefficients. Both GMM steps used BFGS with `gtol=1e-4` and SQUAREM with `atol=1e-13`. The system was macOS 27.0.1 arm64, Python 3.13.13, NumPy 2.5.1, SciPy 1.18.0 and pandas 3.0.3. We set the BLAS and OpenMP thread limits to one before launching each process. Wall time varies with hardware and background load.

## What matched exactly

All runs converged, including the share inversions. Each took 48 and 24 BFGS iterations and reported 55 and 31 objective evaluations across the two steps. The test compared all **56 fields** from both steps by shape, dtype and bytes. These include the weighting matrices, parameters, costs, residuals, micro moments, Jacobians, objective, gradient, Hessian, covariance matrix, standard errors and solver status. Timing and implementation metadata are excluded.

The [adjoint reference](petrin-959/adjoint-1.npz) is the unified.5 serial fit. The [forward reference](petrin-959/unified-1.npz) is the unified.4 fit, which the fresh unified.5 six-worker runs reproduced exactly. The new parallel implementations also reproduced the corresponding intermediate calculations in separate untimed trace runs.

| Comparison | Matching calls | Direct adjoint calculations |
|---|---:|---:|
| [Serial adjoint](petrin-parallel/serial-adjoint.csv) vs [six-worker adjoint](petrin-parallel/parallel-adjoint.csv) | 139 of 139 | 136 of 136 scalar calls |
| [Previous forward](petrin-parallel/forward.csv) vs [persistent forward](petrin-parallel/parallel-forward.csv) | 139 of 139 | Forward derivatives throughout |

Each trace includes the 136 scalar calls for optimization and Hessian differences and the three full evaluations for weighting and reporting. The [trace driver](petrin_trace.py) hashes the parameters, weights, objective, derivatives, utilities, costs, moments, residuals, clipping flags and fixed-point iteration counts at each call. Every scalar adjoint call used the reverse derivative without fallback.

**The two derivative methods have different floating-point paths.** Step-two objectives were 182.71952631310825 with the adjoint and 182.71952631428772 with forward differentiation. The largest coefficient difference between the two methods was 6.39 × 10⁻⁶ and the largest standard-error difference was 1.03 × 10⁻⁶. These were already present in the [serial comparison](petrin-959.md). Parallelization added no difference within either method on this Mac. Other platforms and numerical libraries may produce different last digits.

## How it works

The [worker code](../pyblp/_petrin_parallel.py) uses the processes created by `pyblp.parallel`. Each process owns a fixed subset of markets for a GMM step. The assignment estimates the cost of the share and price Jacobians from the numbers of products and agents. Templates are reused within a step. Each new parameter vector triggers fresh inversions and costs. Probabilities, markup inverses and price terms stay with their market until the reverse pass.

The parent computes the full GMM moment weights and sends the demand, supply and survey contributions back to the same processes. They evaluate [Victor Aguiar’s combined adjoint](https://github.com/matheconlib/matheconlib/pull/959) with one utility solve per market for all ten survey moments. Conditioning masses and gradient vectors are summed in the original market order, independent of worker completion order. If a numerical failure invalidates the adjoint, the solver can retry with the full forward calculation. The GMM step results and inference always use full forward Jacobians.

The optimization applies to the validated static Petrin tutorial. Other models and the default solver retain their previous behavior. The pool is reserved for the duration of a Petrin optimization step. Nested market operations in custom callbacks execute serially while these workers are occupied. The earlier experimental threaded implementation is excluded.

## Run or verify

From the source directory, use a fresh filename for each output. The first command uses the combined adjoint. The second keeps the forward estimator and reuses market data across calls.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python benchmarks/petrin_fit.py adjoint-six.npz --processes 6 --adjoint
.venv/bin/python benchmarks/petrin_fit.py forward-six.npz --processes 6 --persistent
.venv/bin/python benchmarks/verify_petrin_parallel.py
```

For programmatic use, construct the ten tutorial ratios with `pyblp.petrin.micro_moments(targets)`. Use a main guard for multiprocessing. Given the existing problem and tutorial solve arguments, select one method per fit.

```python
if __name__ == "__main__":
    with pyblp.parallel(6):
        result = problem.solve(**tutorial_arguments, petrin_adjoint=True)
        forward = problem.solve(**tutorial_arguments, petrin_parallel=True)
```

To repeat the timed comparison, set `PREVIOUS` to a directory containing the unified.5 `pyblp` package. Supply an unused output directory. To compare traces, run the driver once per configuration with identical thread limits.

```sh
.venv/bin/python benchmarks/petrin_parallel.py fresh-trials --previous "$PREVIOUS" --workers 6 --runs 5
PYBLP_PATH="$PREVIOUS" .venv/bin/python benchmarks/petrin_trace.py serial.csv --adjoint
.venv/bin/python benchmarks/petrin_trace.py parallel.csv --adjoint --processes 6 --compare serial.csv
PYBLP_PATH="$PREVIOUS" .venv/bin/python benchmarks/petrin_trace.py old.csv --processes 6
.venv/bin/python benchmarks/petrin_trace.py forward.csv --persistent --processes 6 --compare old.csv
```

The timing driver enforces byte equality against the archived references, so an environment that changes the computed numbers will fail the strict check. The verification command checks stored digests and trace equality. Adding `--raw` followed by the original timing directory also rechecks each corresponding raw fit array.
