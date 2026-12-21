"""Checked binding to the optional Rust implementation of the Petrin market kernels."""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import warnings

import numpy as np
from scipy.linalg import LinAlgWarning, solve
from threadpoolctl import threadpool_info, ThreadpoolController

from . import options
from .markets.market import _firm_pattern
from .markets.problem_market import ProblemMarket
from .petrin import Adjoint
from .configurations.iteration import infinity_norm, squarem_iterator
from .utilities.algebra import pseudo_invert
from .utilities.basics import SolverStats
from .version import __version__


_SOURCE = Path(__file__).with_name('petrin.rs')


def library_path():
    """Never reuse a binary compiled from a different version of the kernels."""
    if os.environ.get('PYBLP_PETRIN_LIBRARY'):
        return Path(os.environ['PYBLP_PETRIN_LIBRARY']).expanduser().resolve()
    digest = sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    return Path(sys.prefix) / 'share' / 'pyblp' / f'petrin-{__version__}' / f'petrin-{digest}.dylib'


def build():
    """Compile the supplied Rust source locally, without Cargo or network access."""
    _check_system()
    target = library_path()
    if target.is_file():
        return target
    if not shutil.which('rustc'):
        raise RuntimeError('Install rustc or put it on PATH to build the optional Petrin library.')
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['rustc', '--edition=2021', '--crate-type=cdylib', '-C', 'opt-level=3',
                    '-C', 'target-cpu=native', '-C', 'panic=abort', '-D', 'warnings',
                    str(_SOURCE), '-o', str(target)], check=True)
    return target


def _check_system():
    if sys.platform != 'darwin' or platform.machine() != 'arm64':
        raise RuntimeError('The Petrin Rust backend is validated on Apple Silicon macOS. Use petrin_adjoint elsewhere.')


class _Blas(ct.Structure):
    _fields_ = [('gemv', ct.c_void_p), ('gemm', ct.c_void_p), ('dot', ct.c_void_p)]


@lru_cache(maxsize=1)
def backend():
    """Bind the existing NumPy OpenBLAS instance. Never guess its integer ABI."""
    _check_system()
    path = library_path()
    if not path.is_file():
        raise RuntimeError(f'Missing {path}. Run pyblp.petrin.build_rust() before estimation.')
    pools = [p for p in threadpool_info() if p['user_api'] == 'blas']
    if len(pools) != 1 or pools[0]['internal_api'] != 'openblas':
        raise RuntimeError('The Petrin Rust backend requires a single LP64 OpenBLAS installation.')
    blas = ct.CDLL(pools[0]['filepath'])
    try:
        blas.openblas_get_config.restype = ct.c_char_p
        if b'USE64BITINT' in blas.openblas_get_config():
            raise RuntimeError('The Petrin Rust backend requires LP64 OpenBLAS.')
        table = _Blas(*(ct.cast(getattr(blas, 'cblas_d' + name), ct.c_void_p) for name in ('gemv', 'gemm', 'dot')))
    except AttributeError as exc:
        raise RuntimeError('The Petrin Rust backend requires unprefixed LP64 OpenBLAS symbols.') from exc
    lib = ct.CDLL(str(path))
    if not hasattr(lib, 'petrin_abi') or lib.petrin_abi() != 1:
        raise RuntimeError('Incompatible Petrin library. Build the matching source in a fresh location.')
    ptr, size, real = ct.c_void_p, ct.c_size_t, ct.c_double
    common = [ct.POINTER(_Blas), size, size]
    lib.petrin_forward.argtypes = common + [size] + [ptr] * 9 + [real, size, real, real]
    lib.petrin_forward.restype = size
    lib.petrin_scores.argtypes = common + [size] + [ptr] * 10
    lib.petrin_scores.restype = None
    lib.petrin_correct.argtypes = common + [ptr] * 3
    lib.petrin_correct.restype = None
    return lib, table, blas


def _ptr(a, shape, dtype=np.float64):
    if (a.shape != shape or a.dtype != dtype or not a.flags.c_contiguous or not a.flags.aligned
            or not a.size or max(shape) >= 2**31):
        raise ValueError(f'Invalid Petrin kernel array, expected contiguous {dtype} {shape}.')
    return a.ctypes.data


def validate(problem, iteration, fp_type):
    """Check all additional assumptions before launching a native optimization."""
    opt = iteration._method_options
    if (fp_type != 'safe_linear' or iteration._iterator.func is not squarem_iterator
            or iteration._universal_display or iteration._compute_jacobian or opt.get('norm') is not infinity_norm
            or opt['rtol'] != 0 or opt['scheme'] != 3 or opt['step_min'] != 1 or opt['step_max'] != 1
            or opt['step_factor'] != 4 or not isinstance(opt['max_evaluations'], int)):
        raise ValueError('Petrin Rust requires safe_linear and default SQUAREM settings apart from atol and max_evaluations.')
    if not options.pseudo_inverses or not problem.products.firm_ids.size or getattr(problem, '_income_sieve', None):
        raise ValueError('Petrin Rust requires ordinary firm ownership, linear income terms and pseudo_inverses=True.')
    backend()


class NativeMarket:
    """Cache only fixed features, BLAS addresses and scratch buffers across parameter vectors."""

    def __init__(self, m, moments, iteration):
        self.lib, self.table, _ = backend()
        self.j, self.n = j, n = m.J, m.I
        self.atol = iteration._method_options['atol']
        self.limit = iteration._method_options['max_evaluations']
        self.pattern = _firm_pattern(tuple(m.products.firm_ids.ravel()))
        rows, group, indices, offsets = self.pattern
        self.firms = f = len(rows)
        self.w = m.agent_weights.ravel()
        self.s = m.products.shares
        self.log_s = np.log(self.s.ravel())
        self.prices = m.products.prices
        self.nodes = m.agents.nodes
        self.demographics = m.agents.demographics
        self.x2 = m.products.X2
        dx = m.compute_X2_derivatives('prices')
        if not (np.all(dx[:, 1] == -1) and np.count_nonzero(dx) == j):
            raise ValueError('Petrin Rust requires a common linear coefficient on negative price.')
        self.p = np.zeros((j, n))
        self.matrix = np.full((j, j), -0., order='F')
        self.cross = np.zeros((j, j))
        self.slope_score = np.zeros(n)
        self.clip = np.zeros((j, 1), bool)
        self.diagonal = np.diagflat(self.s)
        self.w_ptr = _ptr(self.w, (n,))
        self.p_ptr = _ptr(self.p, (j, n))
        self.group_ptr = _ptr(group, (j,), np.intp)
        self.fixed = (self.w_ptr, _ptr(indices, (j,), np.int32), _ptr(offsets, (f + 1,), np.int32),
                      _ptr(self.log_s, (j,)))
        self.matrix_ptr = _ptr(self.matrix.T, (j, j))
        self.cross_ptr = _ptr(self.cross, (j, j))
        self.slope_ptr = _ptr(self.slope_score, (n,))

        cols = [p.location[0] for p in m.parameters.unfixed]
        self.V = np.hstack([p.get_agent_characteristic(m) for p in m.parameters.unfixed])
        self.weighted = self.w[:, None] * self.V
        self.X = self.x2[:, cols]
        self.own = dx[0, cols]
        self.masks = self.x2[:, 7:11]
        self.demo = self.demographics[:, 5:9]
        self.survey_weights = self.demo[:, :2].T * self.w
        mass = self.masks.T @ self.s.ravel()
        self.denominator = np.r_[mass, mass, self.w @ self.demo[:, 2:]]
        self.indices = Adjoint(moments).indices
        self.normalization = np.full((moments.PM, 1), self.w.sum())
        self.state = None

    def forward(self, sigma, pi, initial, share_bounds, cost_bounds):
        """Return None on exceptional trials so the original solver can replay the market."""
        self.state = None
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
                return self._forward(sigma, pi, initial, share_bounds, cost_bounds)
        except (FloatingPointError, np.linalg.LinAlgError):
            return None

    def _forward(self, sigma, pi, initial, share_bounds, cost_bounds):
        j, n = self.j, self.n
        coeff = sigma @ self.nodes.T + pi @ self.demographics.T
        mu = np.ascontiguousarray(self.x2 @ coeff)
        slope = -coeff[1]
        delta = initial.copy(order='C')
        count = self.lib.petrin_forward(
            self.table, j, n, self.firms, _ptr(mu, (j, n)), _ptr(slope, (n,)), *self.fixed,
            _ptr(delta, (j, 1)), self.p_ptr, self.matrix_ptr, self.atol, self.limit, *share_bounds,
        )
        if not count or not np.allclose(self.p @ self.w, self.s.ravel(), rtol=1e-10, atol=1e-15):
            return None
        if not np.isfinite(self.matrix).all():
            return None
        # Use the same conditioned LAPACK inverse as the reference implementation.
        inverse = pseudo_invert(self.matrix)
        eta = inverse @ self.s
        costs = self.prices - eta
        clipped = (costs < cost_bounds[0]) | (costs > cost_bounds[1])
        if clipped.any():
            costs = np.clip(costs, *cost_bounds)
        if not np.all(costs > 0) or not np.isfinite(costs).all():
            return None
        log_costs = np.log(costs)
        self.state = eta.ravel(), inverse, log_costs, clipped, slope
        conditional = self.survey_weights @ (self.p.T @ self.masks)
        buyers = (self.w * self.p.sum(axis=0)) @ self.demo[:, 2:]
        values = np.empty_like(self.normalization)
        for (i, k), v, d in zip(self.indices, np.r_[conditional.ravel(), buyers], self.denominator):
            values[i], values[k] = v, d
        stats = SolverStats(True, count // 3, count)
        # Scalar-only ProblemMarket.solve record. The three reporting passes use
        # the ordinary forward Jacobians, including every individual micro part.
        return (delta, np.nan, values, self.normalization, None, None, None, {}, {}, self.clip, stats,
                log_costs, None, clipped, None, [])

    def reverse(self, gd, gc, u):
        """Apply the combined adjoint to the just-completed trial."""
        eta, inverse, costs, clipped, slopes = self.state
        self.state = None
        j, n = self.j, self.n
        lam = inverse.T @ np.where(clipped.ravel(), 0., gc / np.exp(costs.ravel()))
        score = (self.masks @ u[:8].reshape(2, 4).T) @ self.demo[:, :2].T
        income = self.demo[:, 2:] @ u[8:]
        self.lib.petrin_scores(
            self.table, j, n, self.firms, self.p_ptr, _ptr(slopes, (n,)), self.w_ptr, self.group_ptr,
            _ptr(eta, (j,)), _ptr(lam, (j,)), _ptr(income, (n,)), _ptr(score, (j, n)), self.slope_ptr, self.cross_ptr,
        )
        A = self.diagonal - self.cross
        rhs = gd + score @ self.w
        if not np.all(np.isfinite(rhs)) or not np.all(np.isfinite(A)):
            raise FloatingPointError('Nonfinite utility adjoint system.')
        z = solve(A.T, rhs, check_finite=False)
        self.lib.petrin_correct(self.table, j, n, self.p_ptr, _ptr(z, (j,)), _ptr(score, (j, n)))
        direct = np.einsum('jp,jp->p', self.X, score @ self.weighted)
        return direct + self.own * (self.slope_score @ self.V)


class SharedWorkers:
    """Use one private workspace per market. Each ctypes kernel releases the GIL."""

    def __init__(self, problem, parameters, moments, iteration, theta, count, executor):
        from ._petrin_parallel import _partition
        self.problem, self.moments, self.iteration = problem, moments, iteration
        self.executor = executor
        self.groups = _partition(problem, count)
        sigma, pi, rho, _, beta, _ = parameters.expand(theta)
        self.templates = {t: ProblemMarket(problem, t, parameters, sigma, pi, rho, beta)
                          for t in problem.unique_market_ids}
        self.markets = {t: NativeMarket(m, moments, iteration) for t, m in self.templates.items()}

    def _map(self, function):
        def run(group):
            with np.errstate(all='ignore'):
                return [(t, function(t)) for t in group]
        if self.executor is None:
            return dict(run(self.groups[0]))
        # Finish even failed batches before the same buffer can be used again.
        jobs = [self.executor.submit(run, group) for group in self.groups]
        wait(jobs)
        return dict(pair for job in jobs for pair in job.result())

    def solve(self, sigma, pi, rho, beta, next_delta, progress, settings, adjoint):
        ix = self.problem._product_market_indices
        if adjoint is not None:
            records = self._map(lambda t: self.markets[t].forward(sigma, pi, next_delta[ix[t]], *settings[1:3]))
            if all(result is not None for result in records.values()):
                for t in self.problem.unique_market_ids:
                    adjoint.denominators += self.markets[t].denominator
                    adjoint.native_markets += 1
                    yield t, records[t]
                return
            # Reproduce all clipping, diagnostics and error policies on the main thread.
            adjoint.workers = None
        for t, template in self.templates.items():
            market = template.reparameterize(template.parameters, sigma, pi, rho, beta)
            yield t, market.solve(next_delta[ix[t]], progress.delta[ix[t]], progress.tilde_costs[ix[t]],
                                  self.moments, self.iteration, *settings, adjoint)

    def reverse(self, gd, gc, u):
        ix = self.problem._product_market_indices
        with warnings.catch_warnings():
            warnings.filterwarnings('error', category=LinAlgWarning)
            scores = self._map(lambda t: self.markets[t].reverse(gd[ix[t]], gc[ix[t]], u))
        total = np.zeros_like(next(iter(scores.values())))
        for t in self.problem.unique_market_ids:
            total += scores[t]
        return total


@contextmanager
def worker_scope(problem, parameters, moments, iteration, theta, count):
    """Avoid process startup and keep full-precision market reductions in the original order."""
    count = min(count, problem.T)
    scope = nullcontext()
    if count > 1:
        # OpenMP's thread setting is local to the calling thread. New Python
        # threads can otherwise inherit the system default, even with BLAS
        # limited on the parent. These threads end with this GMM step.
        omp = ThreadpoolController().select(user_api='openmp')
        scope = ThreadPoolExecutor(count, initializer=lambda: omp.limit(limits=1))
    with scope as executor:
        yield SharedWorkers(problem, parameters, moments, iteration, theta, count, executor)
