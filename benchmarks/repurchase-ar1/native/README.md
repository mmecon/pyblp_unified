# Twelve-period AR(1) repurchase solver on Apple Silicon

This example makes the numerical part of a larger durable goods exercise available on synthetic inputs. It uses the fitted transition and grid construction from PyBLP Unified, with an independent C++ household calculation and a Python joint solver. It is an opt-in example. The main package and its defaults are unchanged.

Run in this directory on macOS with Apple Silicon, the Apple command line tools, NumPy and this repository's PyBLP distribution installed. From a checkout, the following also works with a Python environment containing the package dependencies.

```sh
bash build.sh
PYTHONPATH=../../.. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -B check_native.py
```

The example has 12 periods, 224 simulated types and 48 product-periods. The synthetic inputs include a transformed purchase payment, product range, Sport, three draw-specific tastes, log incomes and type weights. The user supplies the price intercept, income slope, outside coefficient, exit rate, starting utilities and inclusive values. See [check_native.py](check_native.py) for the shapes and the fixed seed. The payment enters once. The durable's remaining flow depends on what the household acquired.

## Numerical choices

* The discount is 0.90. Refit the AR(1) at each joint iteration with slopes capped at ±0.95. Use 25 grid points, 15 normal quadrature nodes and cubic interpolation. The initial holdings use 18 preliminary periods. The acquisition distribution uses 520 bins and a separate pre-sample holding.
* Each dispatch task processes batches of 32 household types through their full histories. The coordinator sums batches in fixed index order. Within a type, retain conditional Bellman interpolation tables and track the occupied interval of the holdings distribution. A request outside a shortened table forces a full-table reconstruction. Linear asymptotes are used only at the original tail criterion.
* A diagonal share correction and a common shift per market precondition the simultaneous updates. The path correction uses conditional choice derivatives. Anderson mixing uses up to 12 past updates. The default stopping threshold is 1.5 × 10⁻¹⁰ on the maximum log share gap, proposed mean utility change and corrected path residual.
* The check also evaluates the raw path residual, probabilities, Bellman residuals and a perturbed starting point. On one Apple M1 Pro it took 21 iterations. The maximum stopping residual was 4.65 × 10⁻¹¹ or smaller. One and seven workers and full and shortened tables produced the same solution bits on this build. The perturbed start changed mean utilities by at most 1.51 × 10⁻¹¹.

The build uses Apple Accelerate, Dispatch and compiler contraction and reassociation for this dynamic kernel. Floating point results can vary across builds and CPUs. Check the residuals again if changing the numerical environment.

This is a specialized inner solver. It does not include proprietary market data, private survey inputs, a policy exercise or the application-specific GMM search. The [four-period example](../pilot/README.md) uses a different, smaller state space and provides the independent gradient comparison with MathEconLib. The conditional adjoint in that example is separate from this solver.

The native loop evaluates the Hermite polynomial and its derivative for four products at once. The last one to three products use the scalar path. The Python preconditioner can distribute the twelve matrix-vector products over at most five threads on large panels, then combine the results in year order. It uses serial products below one million type-product pairs. The application-specific supply code remains separate.

### Optional pricing step

With SciPy installed, run `python -B check_pricing.py` after building the library. [pricing.py](pricing.py) uses the fitted purchase probabilities and their second moments to solve the within-firm pricing equations. It holds beliefs, continuation utilities and incoming stocks fixed for a surprise price deviation. Supply the positive derivative of the transformed payment with respect to the firm's price and a partition of each period's products. Pass one worker for the serial calculation. The check compares a five-worker run with serial and with dense annual systems on the same small panel. The routine excludes application-specific taxes, compliance adjustments and estimation.

The iteration cap in this example is 500. A local stress test with 1,024 types, 83 products per period and a deliberately distant starting path needed 377 passes to reach the original 1.5 × 10⁻¹⁰ threshold. Raising the cap gives difficult starts more iterations. The solver raises an error on exhaustion. The separate German timing used its original 140-pass cap and never exhausted it. Convergence from arbitrary starting values is not guaranteed.
