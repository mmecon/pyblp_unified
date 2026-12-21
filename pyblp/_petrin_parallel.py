"""Two-pass market calculations using the processes already started by pyblp.parallel."""
from contextlib import contextmanager
from multiprocessing import Pipe, TimeoutError as PoolTimeout
import warnings

import numpy as np
from scipy.linalg import LinAlgWarning

from .markets.problem_market import ProblemMarket
from .petrin import Adjoint, _reverse
from .utilities import basics


def _partition(problem, count):
    """Start with the largest markets. Break ties in the original market order."""
    # Share and price Jacobians multiply J x I by I x J in each market.
    sizes = {t: len(problem._product_market_indices[t])**2 * len(problem._agent_market_indices[t])
             for t in problem.unique_market_ids}
    groups = [[] for _ in range(min(count, len(sizes)))]
    loads = [0] * len(groups)
    for t in sorted(sizes, key=sizes.get, reverse=True):
        i = loads.index(min(loads))
        groups[i].append(t)
        loads[i] += sizes[t]
    # For modest market counts, try moving heavy work off the slowest process.
    if 1 < len(groups) < len(sizes) <= 128:
        for _ in range(len(groups)):
            i = loads.index(max(loads))
            cost, a, j, b = min(
                (max(loads[i] - sizes[t] + sizes[u], loads[j] + sizes[t] - sizes[u]), a, j, b)
                for a, t in enumerate(groups[i]) for j, group in enumerate(groups) if j != i
                for b, u in enumerate(group)
            )
            if cost >= loads[i]:
                break
            groups[i][a], groups[j][b] = groups[j][b], groups[i][a]
            loads = [sum(sizes[t] for t in group) for group in groups]
    return groups


def _serve(connection, templates, moments, iteration):
    """Own both passes of each market. The large probability and markup matrices stay here."""
    states = {}
    native = {}
    with connection:
        connection.send(None)
        while True:
            try:
                request = connection.recv()
            except EOFError:
                return
            if request is None:
                return
            op, data = request
            if op == 'solve':
                sigma, pi, rho, beta, inputs, settings, use_adjoint, rust = data
                states.clear()
                records = []
                for t, template in templates.items():
                    if rust:
                        if t not in native:
                            from ._petrin_rust import NativeMarket
                            native[t] = NativeMarket(template, moments, iteration)
                        result = native[t].forward(sigma, pi, inputs[t][0], *settings[1:3])
                        if result is not None:
                            states[t] = native[t]
                            records.append((t, (result, (True, native[t].denominator, True))))
                            continue
                    market = template.reparameterize(template.parameters, sigma, pi, rho, beta)
                    local = Adjoint(moments) if use_adjoint else None
                    result = market.solve(*inputs[t], moments, iteration, *settings, local)
                    detail = None
                    if local is not None:
                        states[t], = local.states
                        detail = (local.matched, local.denominators, False)
                        # Keep the scalar placeholder for xi. No need to ship the empty
                        # Jacobian and covariance arrays allocated by ProblemMarket.solve.
                        result = (result[0], np.nan, *result[2:4], None, None, None,
                                  *result[7:12], None, *result[13:])
                    records.append((t, (result, detail)))
                connection.send(records)
            elif op == 'reverse':
                directions, u = data
                with np.errstate(all='ignore'), warnings.catch_warnings():
                    warnings.filterwarnings('error', category=LinAlgWarning)
                    try:
                        scores = []
                        for t, state in states.items():
                            if state is native.get(t):
                                value = state.reverse(*directions[t], u)
                            else:
                                value = _reverse(*state, *directions[t], u)
                            scores.append((t, value))
                    except (np.linalg.LinAlgError, LinAlgWarning, FloatingPointError):
                        scores = None
                states.clear()
                connection.send(scores)
            else:
                raise RuntimeError(f"Unknown Petrin operation {op!r}.")


class Workers:
    """Assign markets once per GMM step and restore market order before summation."""

    def __init__(self, problem):
        self.problem = problem
        self.channels = []

    def start(self, pool, parameters, moments, iteration, theta):
        sigma, pi, rho, _, beta, _ = parameters.expand(theta)
        # Match the connection reducer of the pool that was selected by pyblp.parallel.
        pipe = Pipe
        if type(pool).__module__.startswith("multiprocess."):
            from multiprocess import Pipe as pipe
        processes = tuple(pool._pool)
        for group in _partition(self.problem, len(processes)):
            templates = {t: ProblemMarket(self.problem, t, parameters, sigma, pi, rho, beta) for t in group}
            parent, child = pipe()
            job = pool.apply_async(_serve, (child, templates, moments, iteration))
            self.channels.append((group, parent, child, job))
        for _, parent, child, job in self.channels:
            # Keep our copy of the send endpoint until the pool has serialized it.
            # Surface startup errors, including unpicklable inputs, instead of blocking in recv.
            while not parent.poll(0.1):
                if any(p.exitcode is not None for p in processes):
                    raise RuntimeError("A Petrin process exited during initialization.")
                if job.ready():
                    job.get()
                    raise RuntimeError("Petrin worker stopped during initialization.")
            parent.recv()
            child.close()

    def close(self, wait):
        # If a solve or a user callback raises, close every channel, including
        # those with unread results. No other work in this pool is terminated.
        for _, parent, child, job in self.channels:
            try:
                if child.closed and not job.ready():
                    parent.send(None)
            except OSError:
                pass
            finally:
                parent.close()
                child.close()
        if wait:
            for _, _, _, job in self.channels:
                job.get(timeout=10)

    def collect(self):
        records = {}
        for _, parent, _, job in self.channels:
            try:
                response = parent.recv()
            except (EOFError, OSError) as exc:
                # A Python worker exception is recorded by the pool. A worker
                # killed by the OS can leave its AsyncResult pending indefinitely.
                try:
                    job.get(timeout=5)
                except PoolTimeout:
                    raise RuntimeError("A Petrin worker exited without a result.") from exc
                raise RuntimeError("A Petrin worker closed its channel unexpectedly.") from exc
            if response is None:
                # Drain every worker before falling back to forward differentiation.
                records = None
            elif records is not None:
                records.update(response)
        return records

    def solve(self, sigma, pi, rho, beta, next_delta, progress, settings, adjoint):
        indices = self.problem._product_market_indices
        for group, parent, _, _ in self.channels:
            inputs = {t: (next_delta[indices[t]], progress.delta[indices[t]], progress.tilde_costs[indices[t]])
                      for t in group}
            rust = adjoint is not None and adjoint.rust
            parent.send(('solve', (sigma, pi, rho, beta, inputs, settings, adjoint is not None, rust)))
        records = self.collect()
        for t in self.problem.unique_market_ids:
            result, detail = records[t]
            if adjoint is not None:
                matched, denominator, used_native = detail
                adjoint.native_markets += used_native
                adjoint.matched &= matched
                adjoint.denominators += denominator
            yield t, result

    def reverse(self, gd, gc, u):
        indices = self.problem._product_market_indices
        for group, parent, _, _ in self.channels:
            parent.send(('reverse', ({t: (gd[indices[t]], gc[indices[t]]) for t in group}, u)))
        scores = self.collect()
        if scores is None:
            raise FloatingPointError("A local adjoint solve failed.")
        total = np.zeros_like(scores[self.problem.unique_market_ids[0]])
        for t in self.problem.unique_market_ids:
            total += scores[t]
        return total


@contextmanager
def worker_scope(problem, parameters, moments, iteration, theta):
    """Reserve this pool only for this step. Nested callbacks may still use ordinary serial market operations."""
    pool = basics.pool
    workers = Workers(problem)
    complete = False
    try:
        workers.start(pool, parameters, moments, iteration, theta)
        basics.pool = None
        yield workers
        complete = True
    finally:
        basics.pool = pool
        workers.close(complete)
