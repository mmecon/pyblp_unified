# Dynamic Petrin with adaptive Gauss–Newton

This optional Apple Silicon benchmark extends the [paired estimator](../README.md).
The default estimator stays unchanged. All twelve experimental fits and the exact
control are in [timings.csv](timings.csv), including the high-load observations.
The full clock includes the dynamic pilot from the static SQUAREM start, both
clustered GMM stages, inference and final refinement. Imports, compilation, the
static input fit and post-fit auditing are outside the clock.

| Search | Seconds on M1 Pro | Median | Calls | Jacobians | Inversion passes |
|---|---|---:|---:|---:|---:|
| Exact control | 98.01 | 98.01 | 98 | 87 | 1,051 |
| Adaptive W2 only | 84.74 | 84.74 | 80 | 72 | 899 |
| Short pilot steps | 61.68, 57.47, 61.10 | 61.10 | 59 | 52 | 686 |
| Wider W1 steps | 75.63, 58.38, 56.57 | 58.38 | 57 | 51 | 602 |

The two three-run series each reproduced their own stored values and traces byte
for byte after excluding clocks. **No adaptive fit matched the original archive.**
The wider W1 variant changed final estimates by at most 0.00173 reference SE,
standard errors by at most 0.0631% and ten micro-moments by at most 0.00002384.
The short-step variant reduced the largest estimate gap to 0.000222 SE.
The former changed the W2 objective by 0.02302 at its own weights and by
0.00000548 after profiling at the original weights. Its maximum scaled gradient
was 0.000083 at its own weights and 0.01077 at the original weights. A small
objective gap does not establish convergence at another weighting matrix.

[Wider W1 estimates](balanced02_estimates.csv) · [Short steps](carry02_estimates.csv) ·
[W2 only](guard01_estimates.csv) · [Fixed-weight diagnostics](fixed_weights_all.json)

## Method

The [optimizer](optimizer.py) refreshes the scaled Gauss–Newton matrix at each
accepted point. Up to ten changes in the weighted Jacobian give directional
estimates of residual curvature. The solver combines damped secant updates with
this matrix and adjusts damping using actual and predicted objective decreases.
It leaves the common inside intercept undamped in W2. Damping changes only the
trial model. The acceptance criterion uses the original GMM objective.

At a stage transition the solver recomputes weights. When all checked economic
state arrays match, it can reuse the previous centered unweighted Jacobian in
place of a new forward difference calculation. These two approximations can
differ in floating point. The optional [handoff](handoff.py) initializes the
refinement inverse Hessian in whitened coordinates at the same W2 point.
The stopping tests, centered endpoint derivatives and clustered inference remain
in force. The tuning evidence concerns this one specification.

## Reproduction

Use the [parent environment and data](../README.md) on an Apple Silicon Mac.
From this directory, with PYTHON set to the interpreter in that environment,
run the following commands. Use fresh run names. Audit requires a locally
computed exact control matching the existing archive. The first audit argument
is that control. Each run starts in its own process without fitted dynamic inputs.

~~~sh
bash ../build.sh
bash build.sh
bash run.sh test
bash run.sh ref control
bash run.sh short1 short_warm_reuse
bash run.sh wide1 balanced_warm_reuse
bash run.sh last1 guarded_warm
bash run.sh audit ref short1 wide1 last1
~~~

Read the exact and under_60_and_exact fields in the generated audit files.
A completed optimization alone does not satisfy those checks. The code targets
the pinned parent engine. Changes in engine source or numerical libraries can
affect the optimizer path. The local test suite covers rejection, state changes,
curvature, damping and the final handoff.
