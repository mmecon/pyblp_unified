"""Petrin (2002) replication from pyBLP's micro moments tutorial, as in petrin_replication.ipynb, for timing.

Usage: python petrin.py eval|grad|estimate|profile [processes] [output.npz]

This local copy uses the unified package. Set PYBLP_PATH to select a comparison installation.
Micro moment callables are module-level classes rather than lambdas, so
that they can be pickled for pyblp.parallel.

- eval: the objective and its gradient at Petrin's published estimates (Optimization('return')), along with the
  finite-difference Hessian that pyBLP computes by default to check second-order conditions (26 more gradients).
- grad: the objective and its gradient only (check_optimality='gradient').
- estimate: the full two-step estimation of the notebook (BFGS with gtol=1e-4, SQUAREM with atol=1e-13, clustered W
  and standard errors).
- profile: eval under cProfile, serially.
"""

import cProfile
import os
import pathlib
import pstats
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get('PYBLP_PATH', str(pathlib.Path(__file__).resolve().parents[1])))
import pyblp  # noqa: E402
pyblp.options.digits = 3

D_INDEX = {'1': 0, 'age': 5, 'fs': 6, 'mid': 7, 'high': 8}
X2_INDEX = {'1': 0, 'mi': 7, 'sw': 8, 'su': 9, 'pv': 10}


class Weights:
    """Weights of one over all agents and choices, including the outside good."""

    def __call__(self, t, p, a):
        return np.ones((a.size, 1 + p.size))


class Values:
    """Values d_i * x_j of a micro part, where the outside good has x_0 = outside."""

    def __init__(self, demographic, characteristic, outside=0):
        self.demographic, self.characteristic, self.outside = demographic, characteristic, outside

    def __call__(self, t, p, a):
        return np.outer(
            a.demographics[:, D_INDEX[self.demographic]], np.r_[self.outside, p.X2[:, X2_INDEX[self.characteristic]]]
        )


class Ratio:
    """A ratio of two micro parts."""

    def __call__(self, v):
        return v[0] / v[1]


class RatioGradient:
    """The gradient of a ratio of two micro parts."""

    def __call__(self, v):
        return [1 / v[1], -v[0] / v[1] ** 2]


def build(problem_class=pyblp.Problem):
    """Build the problem, micro moments, and starting values of the notebook."""
    product_data = pd.read_csv(pyblp.data.PETRIN_PRODUCTS_LOCATION)
    agent_data = pd.read_csv(pyblp.data.PETRIN_AGENTS_LOCATION)
    product_formulations = (
        pyblp.Formulation('1 + hpwt + space + air + mpd + fwd + mi + sw + su + pv + pgnp + trend + trend2'),
        pyblp.Formulation('1 + I(-prices) + hpwt + space + air + mpd + fwd + mi + sw + su + pv'),
        pyblp.Formulation('1 + log(hpwt) + log(wt) + log(mpg) + air + fwd + trend * (jp + eu) + log(q)'),
    )
    agent_formulation = pyblp.Formulation(
        '1 + I(low / income) + I(mid / income) + I(high / income) + I(log(fs) * fv) + age + fs + mid + high'
    )
    problem = problem_class(product_formulations, product_data, agent_formulation, agent_data, costs_type='log')

    micro_values = pd.read_csv(pyblp.data.PETRIN_VALUES_LOCATION, index_col=0)['value']
    dataset = pyblp.MicroDataset(name='CEX', observations=29125, compute_weights=Weights())
    parts = {}

    def part(name, demographic, characteristic, outside=0):
        if name not in parts:
            parts[name] = pyblp.MicroPart(
                name=name, dataset=dataset, compute_values=Values(demographic, characteristic, outside)
            )
        return parts[name]

    def ratio_moment(name, numerator, denominator):
        return pyblp.MicroMoment(
            name=name, value=micro_values[name], parts=[numerator, denominator], compute_value=Ratio(),
            compute_gradient=RatioGradient(),
        )

    micro_moments = []
    for demographic in ['age', 'fs']:
        for vehicle in ['mi', 'sw', 'su', 'pv']:
            micro_moments.append(ratio_moment(
                f'E[{demographic} | {vehicle}]',
                part(f'E[{demographic}_i * {vehicle}_j]', demographic, vehicle),
                part(f'E[{vehicle}_j]', '1', vehicle),
            ))
    for income in ['mid', 'high']:
        micro_moments.append(ratio_moment(
            f'E[new | {income}]',
            part(f'E[1{{j > 0}} * {income}_i]', income, '1'),
            part(f'E[{income}_i]', income, '1', outside=1),
        ))

    sigma = np.diag([3.23, 0, 4.43, 0.46, 0.01, 2.58, 4.42, 0, 0, 0, 0])
    pi = np.zeros((11, 9))
    pi[1, 1:4] = [7.52, 31.13, 34.49]
    pi[7:11, 4] = [0.57, 0.28, 0.31, 0.42]
    if hasattr(pyblp, 'petrin'):
        micro_moments = pyblp.petrin.micro_moments(micro_values)
    return problem, micro_moments, sigma, pi


def solve(problem, micro_moments, sigma, pi, mode, *, adjoint=False, persistent=False, rust=False, threads=1):
    """Evaluate the objective at the starting values or estimate the model."""
    extra = {'petrin_adjoint': True} if adjoint else {}
    if rust:
        extra['petrin_rust'] = True
        extra['petrin_threads'] = threads
    if persistent:
        extra['petrin_parallel'] = True
    if mode == 'estimate':
        return problem.solve(
            sigma=sigma, pi=pi, optimization=pyblp.Optimization('bfgs', {'gtol': 1e-4}),
            iteration=pyblp.Iteration('squarem', {'atol': 1e-13}), se_type='clustered', W_type='clustered',
            micro_moments=micro_moments, **extra,
        )
    return problem.solve(
        sigma=sigma, pi=pi, optimization=pyblp.Optimization('return'),
        iteration=pyblp.Iteration('squarem', {'atol': 1e-13}), se_type='clustered', W_type='clustered',
        micro_moments=micro_moments, method='1s', check_optimality='gradient' if mode == 'grad' else 'both', **extra,
    )


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'eval'
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    output = sys.argv[3] if len(sys.argv) > 3 else None
    pyblp.options.verbose = mode == 'estimate'
    if os.environ.get('PSEUDO_INVERSES') == '0':
        pyblp.options.pseudo_inverses = False
    print(f'pyblp {pyblp.__version__} from {pyblp.__file__}, mode {mode}, processes {processes}', flush=True)
    problem, micro_moments, sigma, pi = build()
    start = time.time()
    if mode == 'profile':
        profiler = cProfile.Profile()
        profiler.enable()
        results = solve(problem, micro_moments, sigma, pi, 'eval')
        profiler.disable()
    else:
        with pyblp.parallel(processes) if processes > 1 else open(os.devnull):
            results = solve(problem, micro_moments, sigma, pi, mode)
    elapsed = time.time() - start
    print(f'{mode} in {elapsed:.1f}s: objective {results.objective.item():.12e}, max |gradient| '
          f'{np.abs(results.gradient).max():.6e}', flush=True)
    print('theta', np.array2string(results.theta.flatten(), precision=12, max_line_width=200), flush=True)
    if mode == 'estimate':
        print(f'converged {results.converged}, step 2 objective {results.objective.item():.10e}', flush=True)
    if output:
        np.savez(
            output, theta=results.theta, objective=results.objective, gradient=results.gradient, delta=results.delta,
            covariances=results.parameter_covariances, hessian=results.hessian, micro=results.micro,
            sigma=results.sigma, pi=results.pi, beta=results.beta, gamma=results.gamma, W=results.W,
            converged=results.converged, elapsed=elapsed,
        )
    if mode == 'profile':
        stats = pstats.Stats(profiler)
        stats.sort_stats('tottime').print_stats(25)
        stats.sort_stats('cumtime').print_stats(35)
