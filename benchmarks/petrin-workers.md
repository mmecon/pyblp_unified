# Petrin with seven persistent workers

[Victor H. Aguiar asked](https://github.com/matheconlib/matheconlib/pull/959#issuecomment-7929720625) whether every full fit could finish within three seconds in two seven-pair series. **All 28 timed fits finished in under 1.87 seconds** on this Apple M1 Pro. Both implementations met the target. An M1 Pro and an M1 have different hardware, so these results establish performance only on this machine.

| Seven workers | Series 1 median | Series 2 median | Overall median | Range | Under 3 s |
|---|---:|---:|---:|---:|---:|
| [MathEconLib persistent Rust](https://github.com/matheconlib/matheconlib/tree/f969e68699cc7499e46321b25820ace4f42d1e7c/docs/petrin) | 1.7284 s | 1.7539 s | 1.7409 s | 1.6884–1.8665 s | 14/14 |
| [Unified.8 persistent Rust](../pyblp/petrin_native/src) | 1.7128 s | 1.6825 s | 1.6951 s | 1.6492–1.7900 s | 14/14 |

Unified finished first in 9 of 14 pairs and its overall median was 2.6% lower. The ranges overlap. The [six-worker comparison](petrin-broyden.md) uses the earlier MathEconLib revision. This run uses the newer persistent implementation on both sides.

## Full fits

The [runner](petrin_workers.py) uses a fresh process for every fit, the same data and draws, the same tolerances, one Accelerate thread per worker and the same Rust build flags. Each series starts with an untimed serial MathEconLib reference. MathEconLib runs first on odd pairs and unified.8 runs first on even pairs. The [28 row log](petrin-workers/pairs.csv) includes every timed fit. The native clocks include worker startup and shutdown, pilot, both BFGS optimizations, both diagnostic Hessians, ten CEX ratios, full Jacobians and clustered inference. Data loading, design construction, post-fit price diagnostics and output files are outside both clocks.

Each fit passed five byte comparisons against its serial reference. The three stage files match after excluding only their elapsed-time fields. Counts are included. Product diagnostics and the complete within-market price Jacobians match with no exclusions. Both serial references also matched. This checks equivalence between the Rust Broyden implementations. See the [separate comparison with SQUAREM](petrin-broyden/versus-unified7.csv) for the numerical differences from unified.7.

## Where the time goes

The [profile](petrin-workers/profile.csv) uses separate instrumented builds at all seven archived points, starting each point from the same logit utilities. Seven alternating pairs give 49 measurements per component per engine. These figures are medians of the **sum of 13 market durations per point**. Concurrent work overlaps. The figures measure where workers spend time and cannot be added to recover wall time. Scheduling, timing hooks, cache state and the original source layout can affect the measurements.

| Component | MathEconLib | Unified.8 |
|---|---:|---:|
| Market setup and utility preparation | 10.89 ms | 12.02 ms |
| Broyden inversion | 51.04 ms | 48.64 ms |
| Final probability normalization | 1.10 ms | 1.38 ms |
| Pricing, markups and costs | 6.83 ms | 5.20 ms |
| Market reverse pass | 24.06 ms | 19.01 ms |

The largest reduction in measured work came from the reverse pass. The [four-draw calculation](../pyblp/petrin_native/src/adjoint.rs) shares probabilities across markup, survey and utility derivatives while preserving sum order. In [pricing](../pyblp/petrin_native/src/market.rs) the worker reuses the packing buffer and computes the slope weight once per draw. MathEconLib had the smaller median for setup and final normalization. These measurements compare two complete implementations, so the exact contribution of each individual change is uncertain.

Inversion still accounts for the most work. The original starting point required 1,066 share evaluations across the 13 markets, compared with 207 at the second point and 441–442 at the other five. Both implementations took the same number at every point. These fixed-point timings use a logit start to make the comparison reproducible. The full optimizer uses warm starts.

All 98 point records matched across both implementations after excluding time. The check covers the objective and gradient in both directions, inverted utilities, log costs, moments, the full nonlinear moment Jacobian and the fitted linear coefficients. The largest absolute forward versus adjoint gradient gap was 6.02e-10. The largest difference from the original PyBLP gradient archive was 3.73e-5.

## Reproduce

Use the [same environment and build procedure](petrin-broyden.md#use-and-reproduce) with rustc and Apple Accelerate. Set `SRC` to the absolute path of MathEconLib’s `docs/petrin/src` at commit `f969e68699cc7499e46321b25820ace4f42d1e7c`. From the project root, choose new output directories and run each command in order.

```sh
ROOT="$PWD"
(cd "$SRC" && shasum -a 256 -c "$ROOT/benchmarks/petrin-workers/upstream-sha256.txt")
rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C codegen-units=1 -D warnings "$SRC/main.rs" -o victor-workers
python -c 'import pyblp; pyblp.petrin.build_broyden()'
python benchmarks/petrin_workers.py pairs --victor ./victor-workers
python benchmarks/petrin_worker_profile.py points --original "$SRC"
python benchmarks/verify_petrin_workers.py --pairs pairs --points points
python benchmarks/verify_petrin_workers.py
```

The final command verifies the bundled summaries. The preceding command additionally recomputes hashes from the raw outputs and checks timings against the logs. Benchmark data and profile copies stay separate from the installed solver.
