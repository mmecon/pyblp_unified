"""Petrin first-choice moments and the joint demand, supply and survey adjoint.

The fixed-denominator reduction follows Victor H. Aguiar, MathEconLib #959
(https://github.com/matheconlib/matheconlib/pull/959), extending #916 and #956.
This is an independent implementation for the PyBLP tutorial specification.
"""
from collections import defaultdict
from functools import partial
import warnings

import numpy as np
from scipy.linalg import LinAlgWarning, solve
from scipy.sparse import csr_matrix

from . import options
from .markets.market import _firm_pattern
from .parameters import NonlinearCoefficient
from .micro import MicroDataset, MicroMoment, MicroPart


D_INDEX = {'1': 0, 'age': 5, 'fs': 6, 'mid': 7, 'high': 8}
X2_INDEX = {'1': 0, 'mi': 7, 'sw': 8, 'su': 9, 'pv': 10}


def build_rust():
    """Build the optional Petrin Rust library for this Python environment and return its path."""
    from . import _petrin_rust
    return _petrin_rust.build()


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


def micro_moments(micro_values):
    """Build the ten Petrin ratios from targets indexed by the tutorial moment names."""
    dataset = MicroDataset(name='CEX', observations=29125, compute_weights=Weights())
    parts = {}

    def part(name, demographic, characteristic, outside=0):
        if name not in parts:
            parts[name] = MicroPart(
                name=name, dataset=dataset, compute_values=Values(demographic, characteristic, outside)
            )
        return parts[name]

    def ratio_moment(name, numerator, denominator):
        return MicroMoment(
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

    return micro_moments


def validate(problem, parameters, moments, demand, supply, finite_differences, resample):
    """Reject specifications outside the derivative contract before any optimization."""
    if (parameters.P == 0 or problem._dynamics is not None or not problem.K3 or problem.G or problem.H or problem.MC
            or problem.epsilon_scale != 1 or problem.costs_type != 'log' or problem.products.ownership.size
            or problem._absorb_demand_ids or problem._absorb_supply_ids or problem.agents.availability.size
            or problem.agents.demographics.ndim != 2 or problem.agents.weights.min() < 0
            or finite_differences or resample is not None or options.dtype != np.float64
            or any('prices' in x.names for x in problem._X1_formulations)
            or not parameters.eliminated_beta_index.all() or not parameters.eliminated_gamma_index.all()
            or any(t != 'linear' for t in parameters.rc_types)
            or not all(isinstance(p, NonlinearCoefficient) for p in parameters.unfixed)
            or [t for t, _ in demand] != ['levels'] or [t for t, _ in supply] != ['levels']
            or parameters.sigma_labels != ['1', '-prices', 'hpwt', 'space', 'air', 'mpd', 'fwd', 'mi', 'sw', 'su', 'pv']
            or parameters.pi_labels != ['1', 'low/income', 'mid/income', 'high/income', 'fv*log(fs)', 'age', 'fs', 'mid', 'high']):
        raise ValueError("Petrin acceleration requires the static Petrin tutorial specification.")
    expected = micro_moments(defaultdict(float))
    if moments.MM != 10 or moments.PM != 16:
        raise ValueError("The Petrin adjoint requires ten ratios with sixteen unique micro parts.")
    products = problem.products
    demographics = problem.agents.demographics
    if (not np.all(products.X2[:, 0] == 1) or not np.all(demographics[:, 0] == 1)
            or not np.isin(products.X2[:, 7:11], (0, 1)).all()
            or not np.isin(demographics[:, 7:9], (0, 1)).all()):
        raise ValueError("Expected fixed vehicle masks, income-group indicators and unit intercepts.")
    if (np.any(products.X2[:, 7:11].T @ products.shares <= 0)
            or np.any(demographics[:, 7:9].T @ problem.agents.weights <= 0)):
        raise ValueError("Each Petrin conditioning mass must be positive.")

    def check(callback, prototype):
        return (type(callback) is partial and not callback.args and not callback.keywords
                and type(callback.func) is type(prototype.func) and vars(callback.func) == vars(prototype.func))
    if (len({part.dataset for part in moments.micro_parts}) != 1 or
            any(m.name != ref.name or len(m.parts) != 2 or not check(m.compute_value, ref.compute_value)
                or not check(m.compute_gradient, ref.compute_gradient)
                or any(not check(p.compute_values, q.compute_values) or p.dataset.market_ids is not None
                       or not check(p.dataset.compute_weights, q.dataset.compute_weights)
                       for p, q in zip(m.parts, ref.parts)) for m, ref in zip(moments.micro_moments, expected))):
        raise ValueError("Use the ten ratios from pyblp.petrin.micro_moments for the Petrin adjoint.")


class Adjoint:
    """One evaluation. Save the probability and markup state until all moment weights are known."""

    def __init__(self, moments, workers=None, *, rust=False):
        self.rust = rust
        self.native_markets = 0
        self.workers = workers
        self.states = []
        self.matched = True
        self.indices = [(moments.micro_parts.index(m.parts[0]), moments.micro_parts.index(m.parts[1]))
                        for m in moments.micro_moments]
        self.denominators = np.zeros(10)

    def parts(self, market, probabilities, moments):
        # The common survey normalization cancels in every ratio. Match the four
        # vehicle masses to observed shares. Both income masks include nonbuyers.
        w = market.agent_weights.ravel()
        masks = market.products.X2[:, 7:11]
        demo = market.agents.demographics[:, 5:9]
        # Numerical share inversion must actually enforce the identity in #959.
        predicted = probabilities @ w
        if not np.allclose(predicted, market.products.shares.ravel(), rtol=1e-10, atol=1e-15):
            self.matched = False
        mass = masks.T @ market.products.shares.ravel()
        denominator = np.r_[mass, mass, w @ demo[:, 2:]]
        self.denominators += denominator
        conditional = (demo[:, :2].T * w) @ (probabilities.T @ masks)
        buyers = (w * probabilities.sum(axis=0)) @ demo[:, 2:]
        values = np.empty((moments.PM, 1))
        for (i, j), n, d in zip(self.indices, np.r_[conditional.ravel(), buyers], denominator):
            values[i], values[j] = n, d
        return values, np.full_like(values, w.sum())

    def save(self, market, prob, markup, inverse, costs, price_terms, clipped):
        self.states.append((market, prob, markup, inverse, costs, price_terms, clipped))

    def gradient(self, problem, W, mean_g):
        # Use the entire Wg vector, including any off-diagonal blocks. Micro
        # residuals are target minus prediction. Market moments are means over N.
        if not np.all(self.denominators > 0):
            raise ValueError("Each Petrin conditioning mass must be positive.")
        v = (W @ mean_g).ravel()
        gd = problem.products.ZD @ v[:problem.MD] / problem.N
        gc = problem.products.ZS @ v[problem.MD:-10] / problem.N
        u = -v[-10:] / self.denominators
        if self.workers is not None:
            return 2 * self.workers.reverse(gd, gc, u)[:, None]
        total = np.zeros(self.states[0][0].parameters.P)

        with warnings.catch_warnings():
            warnings.filterwarnings('error', category=LinAlgWarning)
            for state in self.states:
                ix = problem._product_market_indices[state[0].t]
                total += _reverse(*state, gd[ix], gc[ix], u)
        return 2 * total[:, None]


def _reverse(m, P, eta, inverse, log_costs, price_terms, clipped, gd, gc, u):
    """Contract the two implicit systems and direct price-slope changes in one market."""
    w = m.agent_weights.ravel()
    slopes, _, dx = price_terms
    eta = eta.ravel()
    # M eta = s with observed shares fixed. dc = inv(M) dM eta.
    lam = inverse.T @ np.where(clipped.ravel(), 0., gc / np.exp(log_costs.ravel()))
    rows, group, indices, indptr = _firm_pattern(tuple(m.products.firm_ids.ravel()))

    def by_firm(v):
        return csr_matrix((v[indices], indices, indptr), shape=(len(rows), m.J)) @ P

    # Q[j,i] is the markup-weighted sum for j's firm, less j's markup.
    # Price is a single linear random coefficient common to products.
    Q = by_firm(eta)[group] - eta[:, None]
    prob_score = (lam[:, None] * Q + eta[:, None] * by_firm(lam)[group]) * slopes[0]
    slope_score = (lam @ (Q * P)) * w
    # Add C' u to the utility RHS and retain u' a for the direct derivative.
    demographics = m.agents.demographics[:, 5:9]
    prob_score += (m.products.X2[:, 7:11] @ u[:8].reshape(2, 4).T) @ demographics[:, :2].T
    prob_score += demographics[:, 2:] @ u[8:]
    # Softmax transpose, including the zero score of the outside option.
    score = P * (prob_score - np.einsum('ji,ji->i', P, prob_score))
    A = m.compute_shares_by_xi_jacobian(P, None)
    rhs = gd + score @ w
    if not np.all(np.isfinite(rhs)) or not np.all(np.isfinite(A)):
        raise FloatingPointError("Nonfinite utility adjoint system.")
    z = solve(A.T, rhs, check_finite=False)
    score -= P * (z[:, None] - z @ P)
    # Each utility direction is x_jp v_ip. Price slope changes only through dx.
    cols = [p.location[0] for p in m.parameters.unfixed]
    V = np.hstack([p.get_agent_characteristic(m) for p in m.parameters.unfixed])
    weighted = w[:, None] * V
    direct = np.einsum('jp,jp->p', m.products.X2[:, cols], score @ weighted)
    return direct + dx[0, cols] * (slope_score @ V)


def build_broyden(directory=None):
    """Compile the optional Apple Silicon Petrin Broyden estimator. Return its executable path."""
    from . import petrin_native
    return petrin_native.build(directory)


def fit_broyden(workers=6, *, executable=None):
    """Fit the fixed Petrin tutorial with persistent Rust workers using MathEconLib #959.

    The return value has pilot, first and final stages. The solver uses inverse Broyden for
    share inversion. Use Problem.solve with petrin_rust=True to reproduce the SQUAREM results.
    """
    from . import petrin_native
    return petrin_native.fit(workers, executable=executable)
