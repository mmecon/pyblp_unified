# Reviewing the unified BLP examples

## A first MathEconLib contribution

[The Petrin example](docs/petrin-micro/README.md) is self-contained with NumPy and three public PyBLP sample files. It extends the adjoint idea in [Aguiar’s automobile example](https://github.com/matheconlib/matheconlib/pull/916) to ten conditional survey ratios. It has a forward implementation, an independent share inversion, an adjoint, a directional finite difference and a numerical reference. The reference uses the fitted nonlinear parameters from the two-step Petrin benchmark.

The example can be reviewed as a small addition under `docs/petrin-micro`. It changes no Lean declarations. The numerical results are empirical checks. A later mathematical contribution could formalize the conditional-ratio derivative and its composition with implicit share inversion.

## Dynamic and other examples

The [worked examples](../../examples/README.md) use the unified package. They include fitted AR(1) and Bayesian expectations, repurchase and one-time purchases, income sieves, both posterior targets, Box–Cox quantities, demand curvature and common pricing. The optional MPEC comparison requires CasADi.
