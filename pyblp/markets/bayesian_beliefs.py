"""Bellman expectations on the joint grid of inclusive values and posterior probabilities."""
from collections import OrderedDict
from copy import copy
from functools import cached_property, lru_cache

import numpy as np
from scipy import sparse
from scipy.special import expit, logit
from scipy.sparse.linalg import splu

from .. import options
from ..configurations.beliefs import BayesianBeliefs


def accelerated():
    return options.unified_fast_paths and options.dynamic_solver_fast_paths


class BeliefGrid:
    """Positive quadrature and bilinear interpolation give a stochastic transition matrix."""

    def __init__(self, beliefs, value_points, grid_sds, quadrature_nodes):
        self.beliefs = beliefs
        laws = np.asarray(beliefs.regimes)
        if beliefs.value_bounds is None:
            centers = laws[:, 0] / (1 - laws[:, 1])
            radii = grid_sds * laws[:, 2] / np.sqrt(1 - laws[:, 1] ** 2)
            lower, upper = np.min(centers - radii), np.max(centers + radii)
        else:
            lower, upper = beliefs.value_bounds
        self.values = np.linspace(lower, upper, value_points)
        self.step = self.values[1] - self.values[0]
        self.nodes, weights = np.polynomial.hermite_e.hermegauss(quadrature_nodes)
        self.weights = weights / weights.sum()
        probs = np.linspace(0, 1, beliefs.belief_points)
        self.state = np.repeat(self.values, probs.size)
        self.transition = self.rows(self.state, np.tile(probs, value_points))
        self.identity = sparse.eye(self.state.size, format='csc')

    def rows(self, current, probability):
        """Expectation of next-period grid values at each supplied (state, posterior) pair."""
        current = np.asarray(current).reshape(-1, 1)
        probability = np.asarray(probability).reshape(-1, 1)
        direct = accelerated() and current.size * 8 * self.nodes.size <= np.iinfo(np.int32).max
        index_rows, index_cols, masses = [], [], []
        B = self.beliefs.belief_points
        for law, mass in zip(self.beliefs.regimes, (1 - probability, probability)):
            a, b, sd = law
            future = a + b * current + sd * self.nodes
            next_prob = expit(logit(probability) + self.beliefs._log_ratio(current, future))
            x = np.clip((future - self.values[0]) / self.step, 0, self.values.size - 1)
            q = next_prob * (B - 1)
            j = np.minimum(x.astype(int), self.values.size - 2)
            k = np.minimum(q.astype(int), B - 2)
            wx, wq = x - j, q - k
            for dj, px in ((0, 1 - wx), (1, wx)):
                for dk, pq in ((0, 1 - wq), (1, wq)):
                    if not direct:
                        index_rows.append(np.repeat(np.arange(current.size), self.nodes.size))
                    index_cols.append((j + dj) * B + k + dk)
                    masses.append(mass * self.weights * px * pq)
        shape = (current.size, self.state.size)
        if direct:
            # All rows have the same number of entries before coalescing. Keep the original
            # within-row order, including ties at grid boundaries, for identical summation.
            indptr = np.arange(current.size + 1, dtype=np.int32) * (8 * self.nodes.size)
            matrix = sparse.csr_matrix((np.concatenate(masses, axis=1).ravel(),
                                        np.concatenate(index_cols, axis=1).ravel(), indptr), shape=shape)
            matrix.sum_duplicates()
        else:
            matrix = sparse.csr_matrix((np.concatenate(masses).ravel(),
                                        (np.concatenate(index_rows), np.concatenate(index_cols).ravel())), shape=shape)
        matrix.eliminate_zeros()
        return matrix

    def observations(self, path, slopes, history=None):
        """Integrate at each observed state, optionally fixing the history entering each date."""
        previous = path if history is None else history
        preceding = self.beliefs._log_odds(previous)
        odds = preceding
        prior = self.beliefs.prior
        if history is not None and 0 < prior < 1:
            # Accumulate log likelihood ratios before adding the prior, in the same order as _log_odds.
            odds = preceding.copy()
            prefix = np.zeros_like(odds[:-1])
            prefix[1:] = np.cumsum(self.beliefs._log_ratio(previous[:-2], previous[1:-1]), axis=0)
            odds[1:] = logit(prior) + (prefix + self.beliefs._log_ratio(previous[:-1], path[1:]))
        posterior = expit(odds)
        rows = self.rows(path, posterior)
        derivative = None
        if slopes:
            h = np.cbrt(np.finfo(float).eps) * np.maximum(1, np.abs(path))
            shifted = []
            for sign in (-1, 1):
                observed = path + sign * h
                updated = odds.copy()
                if 0 < self.beliefs.prior < 1:
                    updated[1:] = preceding[:-1] + self.beliefs._log_ratio(previous[:-1], observed[1:])
                shifted.append(self.rows(observed, expit(updated)))
            derivative = sparse.diags(0.5 / h.ravel()) @ (shifted[1] - shifted[0])
        return posterior, rows, derivative

    @cached_property
    def _newton_template(self):
        """Cache the CSC structure of I - d diag(p) P, including missing diagonals of P."""
        template = self.transition.tocsc()
        template.setdiag(template.diagonal())
        template.sum_duplicates()
        # COLAMD and the subsequent elimination tree postorder depend only on this
        # sparsity pattern. Cache SuperLU's *final* column order, leaving row pivoting
        # and all numerical factorization work to SuperLU at every Newton step.
        probe = (self.identity - .5 * self.transition).tocsc()
        # A tiny transition can underflow even for the probe. Never reuse an
        # ordering inferred from a smaller nonzero pattern.
        if probe.nnz != template.nnz:
            columns = np.repeat(np.arange(self.state.size), np.diff(template.indptr))
            return template, template.indices.astype(np.intp), np.flatnonzero(columns == template.indices), None
        reference = splu(probe)
        order = reference.perm_c.copy()
        inverse = np.argsort(order)
        natural = splu(probe[:, inverse], permc_spec='NATURAL')
        # Check the backend's factor layout and arithmetic once per grid. A backend
        # with a different natural-order implementation can still reuse the pattern.
        if (reference.nnz == natural.nnz and np.array_equal(reference.perm_r, natural.perm_r)
                and np.array_equal(natural.perm_c, np.arange(order.size))
                and (reference.L != natural.L).nnz == 0 and (reference.U != natural.U).nnz == 0):
            template = template[:, inverse]
            template.sum_duplicates()
        else:
            order = None
            inverse = np.arange(self.state.size)
        columns = np.repeat(inverse, np.diff(template.indptr))
        diagonal = np.flatnonzero(columns == template.indices)
        return template, template.indices.astype(np.intp), diagonal, order

    @lru_cache(maxsize=256)
    def value(self, flow, beta, hazard, tol, limit):
        """Sparse Newton solve and the implicit derivative with respect to the held good's flow utility."""
        shift = flow
        outside_ok = True
        if hazard:
            nothing = self.value(0., beta, 0., tol, limit)
            outside_ok = nothing[3]
            shift = flow + beta * hazard * (self.transition @ nothing[0])
        disc = beta * (1 - hazard)
        value = np.logaddexp(self.state, flow / (1 - beta))
        fast = accelerated() and disc != 0 and value.dtype == np.float64
        if fast:
            template, indices, diagonal, order = self._newton_template
            # The grid is shared. Only immutable structure is shared by concurrent solves.
            matrix = copy(template)
            matrix.data = np.empty_like(template.data)
        for iteration in range(1, limit + 1):
            keep = shift + disc * (self.transition @ value)
            prob = expit(keep - self.state)
            if fast:
                # Match the sparse reference operation by operation, including the order of
                # multiplication. SuperLU's ordering also depends on structural zeros.
                np.multiply(template.data, prob[indices], out=matrix.data)
                matrix.data *= -disc
                matrix.data[diagonal] += 1.
            if fast and not (matrix.data == 0.).any():
                permutation = order
                factor = splu(matrix, permc_spec='NATURAL' if order is not None else None)
            else:
                # An underflowed probability can remove entries. Redo the ordering
                # on the exact reference matrix for this step.
                permutation = None
                factor = splu((self.identity - disc * self.transition.multiply(prob[:, None])).tocsc())
            residual = np.logaddexp(self.state, keep) - value
            change = factor.solve(residual)
            if permutation is not None:
                change = change[permutation]
            value = value + change
            if np.max(np.abs(change)) <= tol * max(1, np.max(np.abs(value))):
                break
        else:
            outside_ok = False
        slope = factor.solve(prob)
        if permutation is not None:
            slope = slope[permutation]
        return value, slope, iteration, outside_ok


@lru_cache(maxsize=8)
def _grid(beliefs: BayesianBeliefs, points: int, sds: float, nodes: int):
    return BeliefGrid(beliefs, points, sds, nodes)


def _operators(panel, path, slopes, history=None):
    s = panel.settings
    grid = _grid(s.beliefs, s.grid_points, s.grid_sds, s.quadrature_nodes)
    posterior, rows, derivative = grid.observations(path, slopes, history)
    details = {'belief_probabilities': posterior, 'grid_lower': grid.values[0], 'grid_upper': grid.values[-1]}
    panel.bellman_failed_types = np.zeros(path.shape[1], bool)
    return grid, rows, derivative, details


def _value(panel, grid, flow, hazard, agent):
    s = panel.settings
    args = (float(flow), s.discount_factor, hazard, s.bellman_tol, s.bellman_max_iterations)
    # The same flows recur throughout an inclusive-value solve, often in a cycle longer than
    # the small shared LRU. Keep a bounded, panel-local working set without quantizing keys.
    if s.model == 'repurchase' and options.unified_fast_paths and options.belief_cache_bytes > 0:
        cache = getattr(panel, '_belief_values', None)
        if cache is None:
            cache = panel._belief_values = OrderedDict()
        key = (grid, *args)
        if key in cache:
            result = cache[key]
            cache.move_to_end(key)
        else:
            result = grid.value(*args)
            # Charge for both solution vectors and the Python key, tuple and LRU metadata.
            capacity = options.belief_cache_bytes // (result[0].nbytes + result[1].nbytes + 768)
            if capacity:
                cache[key] = result
            while len(cache) > capacity:
                cache.popitem(last=False)
    else:
        result = grid.value(*args)
    value, slope, iterations, converged = result
    panel.bellman_iterations = max(panel.bellman_iterations, iterations)
    if not converged:
        panel.bellman_failures += 1
        panel.bellman_failed_types[agent] = True
    return value, slope


def one_time_values(panel, path, slopes, history=None):
    grid, rows, derivative, details = _operators(panel, path, slopes, history)
    value, _ = _value(panel, grid, 0., 0., slice(None))
    if slopes:
        details['belief_slopes'] = (derivative @ value).reshape(path.shape)
    return (rows @ value).reshape(path.shape), details


def _flow_nodes(panel, f):
    """Use exactly the same flow grid for projections and the final holdings calculation."""
    s = panel.settings
    if s.burn_in_periods:
        starts = panel.structure.starts
        f = np.r_[f, np.mean(f[:starts[1] if len(starts) > 1 else f.size])]
    if s.flow_grid_points is None:
        nodes, inverse = np.unique(f, return_inverse=True)
        return nodes, inverse, None
    low, high = min(0., f.min()), max(0., f.max())
    padding = 1e-6 * max(1., high - low)
    nodes = np.linspace(low - padding, high + padding, s.flow_grid_points)
    index = np.clip(np.searchsorted(nodes, f) - 1, 0, len(nodes) - 2)
    return nodes, index, (f - nodes[index]) / (nodes[index + 1] - nodes[index])


def prepare_inclusive(panel, delta):
    """Prepare a projection for one solve at fixed delta. No data survive a change in delta."""
    s = panel.settings
    if (not accelerated() or getattr(s, 'beliefs', None) is None or s.discount_factor == 0
            or options.belief_cache_bytes <= 0 or options.dtype != np.float64):
        return None
    grid = _grid(s.beliefs, s.grid_points, s.grid_sds, s.quadrature_nodes)
    N, I = panel.mu.shape
    T, S = panel.structure.T, grid.state.size
    width = s.flow_grid_points or N
    # Limit temporary storage independently of the persistent panel cache. Large
    # panels continue to project one type at a time with the same Newton solver.
    budget = min(16 * 1024**2, options.belief_cache_bytes)
    if 8 * I * (width * (S + T) + 4 * N) > budget or I * S > np.iinfo(np.int32).max:
        return None
    utilities = delta[:, None] + panel.mu
    flows = utilities - panel.purchase
    if not np.isfinite(flows).all():
        return None
    previous = panel.bellman_failures, panel.bellman_failed_types, panel.bellman_iterations
    panel.bellman_failed_types = np.zeros(I, bool)
    nothing, _ = _value(panel, grid, 0., 0., slice(None))
    vectors = np.empty((I * S, width))
    if s.flow_grid_points is not None:
        indices = np.empty((N, I), dtype=np.intp)
        weights = np.empty((N, I))
    for i in range(I):
        nodes, index, weight = _flow_nodes(panel, flows[:, i])
        values = np.asarray([_value(panel, grid, f, s.exit_hazard, i)[0] for f in nodes])
        if weight is None:
            vectors[i*S:(i+1)*S] = values[index[:N]].T
        else:
            vectors[i*S:(i+1)*S] = values.T
            indices[:, i], weights[:, i] = index[:N], weight[:N]
    if panel.bellman_failures > previous[0]:
        # Preserve per-type rejection and failure accounting in the reference path.
        panel.bellman_failures, panel.bellman_failed_types, panel.bellman_iterations = previous
        return None

    periods = panel.structure.period_index
    all_types = np.arange(I)
    products = np.arange(N)

    def project(x, types, step=None):
        """Project the current state or a batch of independent forward differences."""
        active = all_types if types is None else types
        count = len(active)
        copies = 1 if step is None else T
        if step is not None:
            # One block per perturbed date, retaining a separate history for each.
            if T * count * (T * (8 * grid.nodes.size * 48 + 8 * width) + 8 * N) > budget:
                return None
            x = np.tile(x, (1, T))
            x[np.repeat(np.arange(T), count), np.arange(T * count)] += step
        _, rows, _ = grid.observations(x, False)
        panel.bellman_failed_types = np.zeros(count, bool)
        # Each row reads only its type's value functions. Offsetting its grid
        # columns avoids slicing the sparse matrix and preserves row summation order.
        offsets = np.tile(active * S, T * copies)
        columns = rows.indices + np.repeat(offsets, np.diff(rows.indptr))
        block = sparse.csr_matrix((rows.data, columns, rows.indptr), shape=(rows.shape[0], I * S))
        projected = (block @ vectors).reshape(T, copies, count, width)
        agents = np.arange(count)
        if s.flow_grid_points is not None:
            index, weight = indices[:, active], weights[:, active]
        kap = s.exit_hazard
        if kap:
            ev0 = (rows @ nothing).reshape(T, copies, count)
        u = utilities if types is None else utilities[:, active]
        result = []
        for j in range(copies):
            expected = np.empty_like(u)
            if s.flow_grid_points is None:
                expected[:] = projected[periods[:, None], j, agents, products[:, None]]
            else:
                lo = projected[periods[:, None], j, agents, index]
                hi = projected[periods[:, None], j, agents, index + 1]
                expected[:] = lo * (1 - weight) + hi * weight
            if kap:
                expected = (1. - kap) * expected + kap * ev0[periods, j]
            result.append(u + s.discount_factor * expected)
        return result

    return project


def holding_values(panel, path, flows, own_only, slopes):
    """Expected values for buying, keeping, and holding the initial stock of used products."""
    s = panel.settings
    T, I = path.shape
    N = flows.shape[0]
    periods, starts = panel.structure.period_index, panel.structure.starts
    grid, rows, derivative, details = _operators(panel, path, slopes)
    nothing, _ = _value(panel, grid, 0., 0., slice(None))
    ev0 = (rows @ nothing).reshape(T, I)
    details['ev0_by_t'] = ev0
    own = np.empty_like(flows)
    own_flow = np.empty_like(flows) if not own_only else None
    held = [np.empty((I, 1 + j)) for j in starts] if not own_only else None
    if slopes:
        d0_all = (derivative @ nothing).reshape(T, I) if accelerated() else None
        details['own_belief_slopes'] = np.empty_like(flows)
        details['held_belief_slopes'] = [np.empty((I, 1 + j)) for j in starts]
    if s.burn_in_periods:
        details['pre_expected'] = np.empty_like(path)
        if slopes:
            details['pre_belief_slopes'] = np.empty_like(path)
    for i in range(I):
        nodes, index, weight = _flow_nodes(panel, flows[:, i])
        values, flow_slopes = zip(*[_value(panel, grid, node, s.exit_hazard, i) for node in nodes])
        own_rows = rows[i::I]

        def at_flows(operator, vectors):
            expected = operator @ np.asarray(vectors).T
            if s.flow_grid_points is None:
                return expected[:, index]
            return expected[:, index] * (1 - weight) + expected[:, index + 1] * weight
        expected = at_flows(own_rows, values)
        own[:, i] = expected[periods, np.arange(N)]
        if not own_only:
            own_flow[:, i] = at_flows(own_rows, flow_slopes)[periods, np.arange(N)]
            for t, j in enumerate(starts):
                held[t][i, 0] = ev0[t, i]
                held[t][i, 1:] = expected[t, :j]
        if s.burn_in_periods:
            details['pre_expected'][:, i] = expected[:, -1]
        if slopes:
            drows = derivative[i::I]
            dvalue = at_flows(drows, values)
            d0 = drows @ nothing if d0_all is None else d0_all[:, i]
            details['own_belief_slopes'][:, i] = dvalue[periods, np.arange(N)]
            for t, j in enumerate(starts):
                details['held_belief_slopes'][t][i, 0] = d0[t]
                details['held_belief_slopes'][t][i, 1:] = dvalue[t, :j]
            if s.burn_in_periods:
                details['pre_belief_slopes'][:, i] = dvalue[:, -1]
    return own, own_flow, held, details
