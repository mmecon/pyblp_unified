r"""Quasi-Bayesian (Laplace-type) estimation of BLP models (Chernozhukov and Hong, 2003).

The quasi-posterior of the parameters :math:`\theta` that pyBLP optimizes over (``sigma``, ``pi``, ``rho``, and any
``beta`` or ``gamma`` that are not concentrated out, such as the price coefficient with a supply side) is

.. math:: p(\theta \mid \text{data}) \propto \pi(\theta) \exp\{-q(\theta) / 2\}, \qquad
          q(\theta) = N \bar{g}(\theta)' W \bar{g}(\theta),

where :math:`q` is pyBLP's GMM objective (``scale_objective=True``), with the concentrated-out linear parameters
replaced by their IV estimates :math:`\hat{\beta}(\theta)`. With an efficient weighting matrix
:math:`W = \hat{S}^{-1}` (e.g., the weighting matrix of a two-step GMM estimate), the quasi-posterior is centred at
the GMM estimate and its spread matches the GMM standard errors when the model is well identified.

Concentrating out the linear parameters is exact for a flat prior on them. The objective is quadratic in
:math:`\beta`, with Hessian :math:`2 N G'WG` that does not depend on :math:`\theta`, so integrating :math:`\beta` out
of :math:`\exp\{-q(\theta, \beta)/2\}` leaves :math:`\exp\{-q(\theta)/2\}` up to a constant, and
:math:`\beta \mid \theta \sim N(\hat{\beta}(\theta), (N G'WG)^{-1})`. Joint draws of the linear parameters use this
conditional distribution.

Sampling is adaptive random-walk Metropolis (Haario et al., 2001; Andrieu and Thoms, 2008), adapted only during warmup
so that the kept draws come from a fixed Metropolis kernel. Proposals outside parameter bounds or prior supports are
rejected without evaluating the objective. Evaluations at which pyBLP reports a numerical error (e.g., a contraction
that does not converge) are treated as having zero quasi-posterior density. Each contraction starts from the delta of the
chain's current state.
"""

import contextlib
import multiprocessing
import os
import pickle
import time
import types
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.linalg
import scipy.stats

from . import options
from .bayes_batched import build_templates, make_batched
from .configurations.optimization import Optimization
from .markets import problem_market
from .economies.income_sieve import IncomeSieveProblem
from .economies.problem import Problem
from .parameters import (
    BetaParameter, GammaParameter, Parameters, PhiParameter, PiParameter, RhoParameter, SigmaParameter
)
from .results.problem_results import ProblemResults
from .utilities.basics import Array, StringRepresentation


__all__ = [
    'QuasiBayes', 'QuasiBayesResults', 'Prior', 'Flat', 'Uniform', 'Normal', 'HalfNormal', 'LogNormal', 'Custom',
    'rhat', 'ess_bulk', 'ess_tail', 'summarize_draws',
]


# ----------------------------------------------------------------------------------------------------------------------
# priors
# ----------------------------------------------------------------------------------------------------------------------

class Prior(StringRepresentation):
    """Univariate prior on one element of theta. Subclasses define ``logpdf`` and the support ``(lower, upper)``."""

    lower = -np.inf
    upper = np.inf

    def logpdf(self, x: float) -> float:
        """Log density up to a constant (``-inf`` outside the support)."""
        raise NotImplementedError

    def __call__(self, x: float) -> float:
        if not self.lower <= x <= self.upper:
            return -np.inf
        return float(self.logpdf(x))


class Flat(Prior):
    """Flat prior on the parameter's bounds (the default)."""

    def logpdf(self, x: float) -> float:
        return 0.0

    def __str__(self) -> str:
        return "Flat()"


class Uniform(Prior):
    """Uniform prior on ``[low, high]``."""

    def __init__(self, low: float, high: float) -> None:
        if not low < high:
            raise ValueError("Uniform requires low < high.")
        self.lower, self.upper = float(low), float(high)

    def logpdf(self, x: float) -> float:
        return -np.log(self.upper - self.lower)

    def __str__(self) -> str:
        return f"Uniform({self.lower:g}, {self.upper:g})"


class Normal(Prior):
    """Normal prior with mean ``mean`` and standard deviation ``sd``."""

    def __init__(self, mean: float, sd: float) -> None:
        if not sd > 0:
            raise ValueError("Normal requires sd > 0.")
        self.mean, self.sd = float(mean), float(sd)

    def logpdf(self, x: float) -> float:
        return -0.5 * ((x - self.mean) / self.sd) ** 2 - np.log(self.sd)

    def __str__(self) -> str:
        return f"Normal({self.mean:g}, {self.sd:g})"


class HalfNormal(Prior):
    """Half-normal prior on ``[0, inf)`` with scale ``sd``, e.g., for a random coefficient standard deviation."""

    lower = 0.0

    def __init__(self, sd: float) -> None:
        if not sd > 0:
            raise ValueError("HalfNormal requires sd > 0.")
        self.sd = float(sd)

    def logpdf(self, x: float) -> float:
        return -0.5 * (x / self.sd) ** 2 - np.log(self.sd)

    def __str__(self) -> str:
        return f"HalfNormal({self.sd:g})"


class LogNormal(Prior):
    """Log-normal prior on ``(0, inf)``: ``log(x) ~ N(mu, s^2)``."""

    lower = 0.0

    def __init__(self, mu: float, s: float) -> None:
        if not s > 0:
            raise ValueError("LogNormal requires s > 0.")
        self.mu, self.s = float(mu), float(s)

    def logpdf(self, x: float) -> float:
        if x <= 0:
            return -np.inf
        return -0.5 * ((np.log(x) - self.mu) / self.s) ** 2 - np.log(x * self.s)

    def __str__(self) -> str:
        return f"LogNormal({self.mu:g}, {self.s:g})"


class Custom(Prior):
    """Prior given by a callable log density ``logpdf(x) -> float`` on ``[lower, upper]``. With ``processes > 1``, the
    callable must be picklable (a module-level function, not a lambda)."""

    def __init__(self, logpdf: Callable[[float], float], lower: float = -np.inf, upper: float = np.inf) -> None:
        if not callable(logpdf):
            raise TypeError("logpdf must be callable.")
        self._logpdf = logpdf
        self.lower, self.upper = float(lower), float(upper)

    def logpdf(self, x: float) -> float:
        return self._logpdf(x)

    def __str__(self) -> str:
        return f"Custom({getattr(self._logpdf, '__name__', 'logpdf')})"


# ----------------------------------------------------------------------------------------------------------------------
# convergence diagnostics (rank-normalized split R-hat and ESS of Vehtari, Gelman, Simpson, Carpenter, and Buerkner, 2021)
# ----------------------------------------------------------------------------------------------------------------------

def _split_chains(x: Array) -> Array:
    """Split each chain (row) in half, dropping the middle draw if the length is odd."""
    x = np.atleast_2d(np.asarray(x, np.float64))
    half = x.shape[1] // 2
    return np.r_[x[:, :half], x[:, -half:]]


def _rank_normalize(x: Array) -> Array:
    """Replace draws by normal scores of their pooled ranks."""
    ranks = scipy.stats.rankdata(x, method='average').reshape(x.shape)
    return scipy.stats.norm.ppf((ranks - 0.375) / (x.size + 0.25))


def _basic_rhat(x: Array) -> float:
    """Potential scale reduction factor for chains in the rows of x."""
    n = x.shape[1]
    within = x.var(axis=1, ddof=1).mean()
    between = n * x.mean(axis=1).var(ddof=1)
    if not within > 0:
        return np.nan
    return float(np.sqrt(((n - 1) / n * within + between / n) / within))


def _autocovariances(x: Array) -> Array:
    """Biased autocovariances of each chain (row) at all lags, computed with the FFT."""
    n = x.shape[1]
    centered = x - x.mean(axis=1, keepdims=True)
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    transformed = np.fft.rfft(centered, n=size, axis=1)
    return np.fft.irfft(transformed * np.conj(transformed), n=size, axis=1)[:, :n] / n


def _basic_ess(x: Array) -> float:
    """Effective sample size of chains in the rows of x with Geyer's initial monotone sequence estimator."""
    m, n = x.shape
    if n < 4:
        return np.nan
    acov = _autocovariances(x)
    mean_var = acov[:, 0].mean() * n / (n - 1)
    var_plus = mean_var * (n - 1) / n
    if m > 1:
        var_plus += x.mean(axis=1).var(ddof=1)
    if not var_plus > 0:
        return np.nan
    rho = np.zeros(n)
    rho_even, rho_odd = 1.0, 1 - (mean_var - acov[:, 1].mean()) / var_plus
    rho[0], rho[1] = rho_even, rho_odd
    t = 1
    while t < n - 3 and rho_even + rho_odd > 0:
        rho_even = 1 - (mean_var - acov[:, t + 1].mean()) / var_plus
        rho_odd = 1 - (mean_var - acov[:, t + 2].mean()) / var_plus
        if rho_even + rho_odd >= 0:
            rho[t + 1], rho[t + 2] = rho_even, rho_odd
        t += 2
    max_t = t - 2
    if rho_even > 0:
        rho[max_t + 1] = rho_even
    t = 1
    while t <= max_t - 2:
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = rho[t + 2] = (rho[t - 1] + rho[t]) / 2
        t += 2
    tau = -1 + 2 * rho[:max_t + 1].sum() + rho[max_t + 1:max_t + 2].sum()
    tau = max(tau, 1 / np.log10(m * n))
    return float(m * n / tau)


def rhat(x: Any) -> float:
    """Rank-normalized split R-hat (max of the bulk and folded versions) for draws of shape (chains, draws)."""
    split = _split_chains(x)
    if split.shape[1] < 2 or np.ptp(split) == 0:
        return np.nan
    bulk = _basic_rhat(_rank_normalize(split))
    tail = _basic_rhat(_rank_normalize(np.abs(split - np.median(split))))
    return float(np.nanmax([bulk, tail]))


def ess_bulk(x: Any) -> float:
    """Bulk effective sample size (rank-normalized split chains) for draws of shape (chains, draws)."""
    split = _split_chains(x)
    if np.ptp(split) == 0:
        return np.nan
    return _basic_ess(_rank_normalize(split))


def ess_tail(x: Any) -> float:
    """Tail effective sample size: the smaller ESS of the indicators for the 5% and 95% quantiles."""
    x = np.atleast_2d(np.asarray(x, np.float64))
    if np.ptp(x) == 0:
        return np.nan
    values = []
    for q in np.quantile(x, [0.05, 0.95]):
        indicator = _split_chains((x <= q).astype(np.float64))
        values.append(_basic_ess(indicator) if np.ptp(indicator) > 0 else np.nan)
    return float(np.nanmin(values)) if np.isfinite(values).any() else np.nan


# ----------------------------------------------------------------------------------------------------------------------
# adaptive random-walk Metropolis
# ----------------------------------------------------------------------------------------------------------------------

class _RunningCovariance(object):
    """Welford accumulator for the mean and covariance of a stream of vectors."""

    def __init__(self, dimension: int) -> None:
        self.n = 0
        self.mean = np.zeros(dimension)
        self.m2 = np.zeros((dimension, dimension))

    def add(self, x: Array) -> None:
        self.n += 1
        difference = x - self.mean
        self.mean += difference / self.n
        self.m2 += np.outer(difference, x - self.mean)

    def covariance(self) -> Array:
        return self.m2 / max(self.n - 1, 1)


def _regularize(covariance: Array, n: int, fallback: Array) -> Array:
    """Shrink an estimated covariance toward its diagonal (Stan-style), with fallback variances for stuck elements."""
    variances = np.diag(covariance).copy()
    bad = ~(variances > 0) | ~np.isfinite(variances)
    variances[bad] = np.diag(fallback)[bad]
    covariance = covariance.copy()
    covariance[bad, :] = covariance[:, bad] = 0
    covariance[bad, bad] = variances[bad]
    weight = n / (n + 5.0)
    return weight * covariance + (1 - weight) * 1e-3 * np.diag(variances) + 1e-12 * np.diag(variances)


def _cholesky(covariance: Array) -> Optional[Array]:
    """Lower Cholesky factor or None if the matrix is not positive definite."""
    try:
        factor = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        return None
    return factor if np.isfinite(factor).all() else None


def _gaussian_surrogate(accumulator: _RunningCovariance, covariance: Array, fallback_mean: Array) -> Optional[
        Callable[[Array], float]]:
    """Unnormalized Gaussian log density with the accumulator's mean (or the fallback) and the given covariance."""
    mean = accumulator.mean.copy() if accumulator.n >= 2 else np.array(fallback_mean, np.float64, copy=True)
    factor = _cholesky(covariance)
    if factor is None:
        return None

    def log_density(x: Array) -> float:
        z = scipy.linalg.solve_triangular(factor, x - mean, lower=True)
        return -0.5 * float(z @ z)

    return log_density


def _default_target_acceptance(dimension: int) -> float:
    """Interpolate between the optimal random-walk acceptance rates for one (0.44) and many (0.234) dimensions."""
    return 0.234 + (0.44 - 0.234) / dimension


def _adaptive_metropolis(
        log_target: Callable[[Array], Tuple[float, Any]], start: Array, lower: Array, upper: Array,
        covariance: Array, rng: np.random.Generator, warmup: int, draws: int, thin: int = 1,
        target_acceptance: Optional[float] = None, adapt_covariance: bool = True,
        report: Optional[Callable[[int, int, float], None]] = None,
        on_accept: Optional[Callable[[], None]] = None,
        gibbs: Optional[Callable[[Array, Any], Tuple[float, Any]]] = None, delayed_acceptance: bool = False) -> Dict:
    """Run one adaptive random-walk Metropolis chain.

    ``log_target(theta) -> (log density, extra)`` returns the unnormalized log density and any extra output to keep with
    each draw. With ``gibbs(theta, extra) -> (log density, extra)``, each iteration ends with this update of other
    blocks (Metropolis-within-Gibbs): it draws them given theta, changes what ``log_target`` conditions on, and returns
    the current state's log density under the new conditioning together with the extra output to keep.
    Warmup adapts a global proposal scale (Robbins-Monro, toward ``target_acceptance``) throughout, and the
    proposal covariance from the chain's own draws in two windows (15-45% and 45-90% of warmup; the second window starts
    afresh so that the transient from the starting value is discarded). Variances come from the chain, but the learned
    correlations are shrunk toward those of the initial covariance with weight n / (n + 5 dim^2): estimating a dim x dim
    correlation matrix from short, autocorrelated warmup windows is unreliable in higher dimensions. After warmup the
    kernel is fixed.

    With ``delayed_acceptance``, each proposal after warmup is first screened with a Gaussian surrogate q of the target
    (the mean of the last adaptation window and the learned covariance): it passes with probability min(1, q(y) /
    q(x)), and only then is ``log_target`` evaluated, and the proposal accepted with probability min(1, pi(y) q(x) /
    (pi(x) q(y))). This two-stage kernel (Christen and Fox, 2005) leaves the target exactly invariant for any
    surrogate, and saves the evaluations of proposals rejected at the first stage.
    """
    dimension = start.size
    target = _default_target_acceptance(dimension) if target_acceptance is None else float(target_acceptance)
    window1, window2, window3 = int(0.15 * warmup), int(0.45 * warmup), int(0.9 * warmup)
    update_every = max(25, 2 * dimension)
    minimum_window = max(20, 2 * dimension + 1)
    prior_draws = 5 * dimension ** 2
    initial_scales = np.sqrt(np.diag(covariance))
    initial_correlation = covariance / np.outer(initial_scales, initial_scales)

    theta = np.asarray(start, np.float64).copy()
    log_density, extra = log_target(theta)
    if not np.isfinite(log_density):
        raise ValueError("The posterior density is zero at the starting value of the chain.")
    if on_accept is not None:
        on_accept()
    if gibbs is not None:
        log_density, extra = gibbs(theta, extra)
    base = covariance.copy()
    factor = _cholesky(base)
    if factor is None:
        raise ValueError("The initial proposal covariance is not positive definite.")
    log_scale = 0.0
    constant = 2.38 / np.sqrt(dimension)
    gain_counter = 0
    accumulator = _RunningCovariance(dimension)

    kept_theta = np.empty((draws, dimension))
    kept_log_density = np.empty(draws)
    kept_extra: List[Any] = [None] * draws
    accepted_warmup = accepted_sampling = outside = screened = 0
    surrogate: Optional[Callable[[Array], float]] = None
    total = warmup + draws * thin
    start_time = time.time()
    for iteration in range(total):
        if delayed_acceptance and iteration == warmup:
            surrogate = _gaussian_surrogate(accumulator, base, theta)
        proposal = theta + np.exp(log_scale) * constant * (factor @ rng.standard_normal(dimension))
        if np.any(proposal < lower) or np.any(proposal > upper):
            outside += 1
            log_ratio = -np.inf
            proposal_density, proposal_extra = -np.inf, None
        else:
            screen_ratio = 0.0
            passed = True
            if surrogate is not None:
                screen_ratio = surrogate(proposal) - surrogate(theta)
                passed = bool(np.log(rng.uniform()) < screen_ratio)
            if passed:
                proposal_density, proposal_extra = log_target(proposal)
                log_ratio = (
                    proposal_density - log_density - screen_ratio if np.isfinite(proposal_density) else -np.inf
                )
            else:
                screened += 1
                log_ratio = -np.inf
                proposal_density, proposal_extra = -np.inf, None
        accept = np.log(rng.uniform()) < log_ratio
        if accept:
            theta, log_density, extra = proposal, proposal_density, proposal_extra
            if on_accept is not None:
                on_accept()
        if gibbs is not None:
            log_density, extra = gibbs(theta, extra)

        if iteration < warmup:
            accepted_warmup += accept
            if iteration in (window1, window2, window3):
                gain_counter = 0
            gain_counter += 1
            probability = np.exp(min(0.0, log_ratio))
            log_scale = float(np.clip(log_scale + (probability - target) / gain_counter ** 0.6, -12, 6))
            if adapt_covariance and window1 <= iteration < window3:
                if iteration == window2:
                    accumulator = _RunningCovariance(dimension)
                accumulator.add(theta)
                end_of_window = iteration in (window2 - 1, window3 - 1)
                if accumulator.n >= minimum_window and (end_of_window or accumulator.n % update_every == 0):
                    candidate = _regularize(accumulator.covariance(), accumulator.n, covariance)
                    weight = accumulator.n / (accumulator.n + prior_draws)
                    scales = np.sqrt(np.diag(candidate))
                    correlation = weight * candidate / np.outer(scales, scales) + (1 - weight) * initial_correlation
                    candidate = correlation * np.outer(scales, scales)
                    candidate_factor = _cholesky(candidate)
                    if candidate_factor is not None:
                        base, factor = candidate, candidate_factor
        else:
            accepted_sampling += accept
            index, remainder = divmod(iteration - warmup + 1, thin)
            if remainder == 0:
                kept_theta[index - 1] = theta
                kept_log_density[index - 1] = log_density
                kept_extra[index - 1] = extra
        if report is not None:
            report(iteration + 1, total, time.time() - start_time)

    return {
        'theta': kept_theta,
        'log_density': kept_log_density,
        'extra': kept_extra,
        'acceptance': accepted_sampling / max(draws * thin, 1),
        'warmup_acceptance': accepted_warmup / max(warmup, 1),
        'outside': outside,
        'screened': screened,
        'scale': float(np.exp(log_scale) * constant),
        'proposal_covariance': np.exp(2 * log_scale) * constant ** 2 * base,
        'time': time.time() - start_time,
    }


# ----------------------------------------------------------------------------------------------------------------------
# helpers for pyBLP
# ----------------------------------------------------------------------------------------------------------------------

class _SamplingDone(Exception):
    """Raised from inside the custom optimization routine to leave Problem.solve once sampling is done."""


class _WarmStart(object):
    """Control where pyBLP starts the next contraction.

    With ``delta_behavior='last'``, pyBLP 1.3 starts each contraction at the delta of the previous evaluation, and the
    ``delta`` of the returned :class:`OptimizationProgress` is that very array. Writing the delta of the chain's current
    state into it before each evaluation makes every contraction start from the current state. Without this, a single
    bad evaluation (e.g., a diverging contraction at a wild proposal) can leave a corrupt starting delta that every
    later evaluation inherits, which freezes the chain.
    """

    def __init__(self, delta: Optional[Array]) -> None:
        self.current = None if delta is None else np.array(delta, np.float64, copy=True)
        self.candidate: Optional[Array] = None
        self.last_progress: Any = None

    def before(self) -> None:
        """Reset the starting delta of the next evaluation to the current state's delta."""
        if self.last_progress is not None and self.current is not None:
            self.last_progress.delta[...] = self.current

    def after(self, progress: Any, valid: bool) -> None:
        """Remember the evaluation's delta in case its point is accepted."""
        self.last_progress = progress
        self.candidate = progress.delta.copy() if valid else None

    def accept(self) -> None:
        """The last evaluated point became the current state."""
        if self.candidate is not None:
            self.current = self.candidate


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """Temporarily turn off pyBLP's verbose output."""
    verbose = options.verbose
    options.verbose = False
    try:
        yield
    finally:
        options.verbose = verbose


@contextlib.contextmanager
def _single_threaded_children(threads: int = 1) -> Iterator[None]:
    """Limit BLAS threads in spawned worker processes (they inherit the environment) to avoid oversubscription."""
    names = ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'NUMEXPR_NUM_THREADS']
    saved = {k: os.environ.get(k) for k in names}
    for name in names:
        os.environ[name] = str(int(threads))
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _options_snapshot() -> Dict[str, Any]:
    """Copy pyBLP's global options so that worker processes use the same ones."""
    snapshot = {}
    for name in dir(options):
        if not name.startswith('_'):
            value = getattr(options, name)
            if isinstance(value, (bool, int, float, str, type, np.dtype)):
                snapshot[name] = value
    return snapshot


def _nonzero_inside(lower: float, upper: float) -> float:
    """A nonzero placeholder value inside bounds, so that pyBLP does not treat the parameter as fixed at zero."""
    for candidate in [0.1, -0.1, (lower + upper) / 2, lower + 1, upper - 1, lower + 1e-6, upper - 1e-6]:
        if np.isfinite(candidate) and candidate != 0 and lower <= candidate <= upper:
            return float(candidate)
    raise ValueError(f"Cannot find a nonzero value inside the bounds ({lower}, {upper}).")


def _parameter_names(parameters: Parameters) -> List[str]:
    """Readable names for the elements of theta, e.g., 'sigma[prices, prices]' or 'pi[prices, income]'."""
    names = []
    for parameter in parameters.unfixed:
        row, column = parameter.location
        if isinstance(parameter, SigmaParameter):
            names.append(f"sigma[{parameters.sigma_labels[row]}, {parameters.sigma_labels[column]}]")
        elif isinstance(parameter, PiParameter):
            names.append(f"pi[{parameters.sigma_labels[row]}, {parameters.pi_labels[column]}]")
        elif isinstance(parameter, RhoParameter):
            names.append(f"rho[{parameters.rho_labels[row]}]" if parameters.rho.size > 1 else "rho")
        elif isinstance(parameter, PhiParameter):
            names.append(f"phi[{parameters.phi_labels[row]}, {parameters.phi_labels[column]}]")
        elif isinstance(parameter, BetaParameter):
            names.append(f"beta[{parameters.beta_labels[row]}]")
        else:
            assert isinstance(parameter, GammaParameter)
            names.append(f"gamma[{parameters.gamma_labels[row]}]")
    return names


def _format_value(value: float) -> str:
    """Compact number formatting for summary tables."""
    if value is None or np.isnan(value):
        return ""
    if np.isinf(value):
        return "inf" if value > 0 else "-inf"
    if value != 0 and (abs(value) >= 1e5 or abs(value) < 1e-3):
        return f"{value:.3e}"
    return f"{value:.4g}"


def _format_table(header: Sequence[str], rows: Sequence[Sequence[str]], title: str) -> str:
    """Fixed-width table with the first column left-aligned."""
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    lines = [title]
    for row in [header, *rows]:
        cells = [f"{row[0]:<{widths[0]}}"] + [f"{c:>{w}}" for c, w in zip(row[1:], widths[1:])]
        lines.append("  ".join(cells))
        if row is header:
            lines.append("-" * len(lines[-1]))
    return "\n".join(lines)


# state of a worker process, set once per worker by _initialize_worker (so that the sampler or the posterior, with the
#   problem, is sent to each worker once instead of with every task)
_worker: Dict[str, Any] = {}


def _initialize_worker(option_values: Dict[str, Any], state: Dict[str, Any]) -> None:
    """Set pyBLP's options and keep the objects that this worker's tasks use."""
    for name, value in option_values.items():
        setattr(options, name, value)
    _worker.clear()
    _worker.update(state)


def _chain_worker(arguments: Tuple) -> Dict:
    """Run one chain in a worker process."""
    with _quiet():
        return _worker['sampler']._run_chain(*arguments, report=None)


def _compute_worker(index: Tuple[int, int]) -> Array:
    """Evaluate a post-estimation function at one draw in a worker process."""
    posterior, function, linear, solve_options = (
        _worker['posterior'], _worker['function'], _worker['linear'], _worker['solve_options']
    )
    return np.asarray(function(posterior.results_at(*index, linear, **solve_options)))


def _worker_pool(processes: int, state: Dict[str, Any]) -> Any:
    """A pool of spawned worker processes that each receive ``state`` once."""
    return ProcessPoolExecutor(
        max_workers=processes, mp_context=multiprocessing.get_context('spawn'), initializer=_initialize_worker,
        initargs=(_options_snapshot(), state)
    )


# ----------------------------------------------------------------------------------------------------------------------
# quasi-Bayes estimator
# ----------------------------------------------------------------------------------------------------------------------

class _Sampler(StringRepresentation):
    """Configuration, priors, starting values, and the chain driver shared by :class:`QuasiBayes` and
    :class:`BayesianBLP`."""

    names: List[str]
    linear_names: List[str]
    theta_labels: List[str]
    start: Array
    covariance: Array
    gmm_theta: Optional[Array]
    gmm_se: Optional[Array]
    notes: List[str]

    @staticmethod
    def _coerce(problem: Any, results: Optional[ProblemResults]) -> Tuple[Problem, Optional[ProblemResults]]:
        """Accept a Problem (with optional results) or ProblemResults as the first argument."""
        if isinstance(problem, ProblemResults):
            if results is not None:
                raise ValueError("Pass results either as the first argument or as results, not both.")
            results, problem = problem, problem.problem
        if not isinstance(problem, Problem):
            raise TypeError("problem must be a Problem or ProblemResults.")
        if results is not None and not isinstance(results, ProblemResults):
            raise TypeError("results must be a ProblemResults.")
        if problem._lags is not None or problem.MC > 0:
            raise NotImplementedError("Lagged (differenced) moments and covariance moments are not supported.")
        if results is not None and results.problem is not problem:
            raise ValueError("The supplied results must belong to this problem.")
        return problem, results

    def _configure(
            self, problem: Problem, results: Optional[ProblemResults], priors: Optional[Mapping],
            log_prior: Optional[Callable[[Any], float]], values: Dict[str, Any], bounds_overrides: Dict[str, Any],
            restrict_sigma_signs: bool, covariance: Optional[Any], allow_linear_priors: bool = False,
            increments: Optional[Any] = None, coefficients: Optional[Any] = None) -> Dict:
        """Parameter configuration, names, starting values, priors, supports, and the initial proposal covariance.
        With results, the configuration is taken from the results. Returns priors keyed by the names of linear
        parameters that are not in theta (only allowed with ``allow_linear_priors``)."""
        self.problem = problem
        self.notes = []
        self.gmm_theta = self.gmm_se = None
        self._gmm_covariance: Optional[Array] = None
        self._gmm_linear: Optional[Tuple[Array, Array]] = None

        # build the parameter configuration
        if results is not None:
            if any(v is not None for v in values.values()):
                raise ValueError("With results, the parameter configuration is taken from the results.")
            values, bounds = self._configuration_from_results(results, bounds_overrides)
        else:
            bounds = bounds_overrides

        if isinstance(problem, IncomeSieveProblem) and results is None:
            if values['pi'] is not None or bounds['pi'] is not None:
                raise TypeError("Initialize the sieve with increments or coefficients. Set priors to restrict support.")
            values['pi'], bounds['pi'] = problem._sieve_parameters(increments, coefficients)
            if values['sigma'] is None:
                values['sigma'] = np.zeros((problem.K2, problem.K2), options.dtype)
        elif increments is not None or coefficients is not None:
            raise TypeError("Sieve starts require an IncomeSieveProblem supplied without fitted results.")

        # validate parameters (bounded=True gives pyBLP's default bounds, e.g., rho in [0, 0.99])
        parameters = Parameters(
            problem, values['sigma'], values['pi'], values['rho'], None, values['beta'], values['gamma'],
            bounds['sigma'], bounds['pi'], bounds['rho'], None, bounds['beta'], bounds['gamma'], bounded=True,
            allow_linear_nans=True
        )
        if parameters.P == 0:
            raise ValueError("There are no unfixed nonlinear parameters to sample.")
        if results is not None:
            self.start = self._theta_from_results(results, parameters)
        else:
            self.start = parameters.compress().astype(np.float64).ravel()
        if restrict_sigma_signs:
            parameters, bounds = self._restrict_sigma_signs(problem, parameters, values, bounds)
        self._values = values
        self._bounds = bounds
        self._parameters = parameters
        self.names = _parameter_names(parameters)
        self.theta_labels = [str(label) for label in parameters.theta_labels]
        self.linear_names = (
            [f"beta[{l}]" for l, e in zip(parameters.beta_labels, parameters.eliminated_beta_index.flat) if e] +
            [f"gamma[{l}]" for l, e in zip(parameters.gamma_labels, parameters.eliminated_gamma_index.flat) if e]
        )

        # bounds of theta intersected with the supports of the priors
        priors = dict(priors or {})
        linear_priors = {}
        if allow_linear_priors:
            linear_priors = {k: priors.pop(k) for k in list(priors) if k in self.linear_names and k not in self.names}
        theta_bounds = np.array(parameters.compress_bounds(), np.float64).reshape(-1, 2)
        self.priors = self._match_priors(priors)
        self.lower = np.maximum(theta_bounds[:, 0], [p.lower for p in self.priors])
        self.upper = np.minimum(theta_bounds[:, 1], [p.upper for p in self.priors])
        if np.any(self.lower > self.upper):
            raise ValueError("Some parameter bounds and prior supports do not overlap.")
        if log_prior is not None and not callable(log_prior):
            raise TypeError("log_prior must be callable.")
        self.log_prior = log_prior
        outside = (self.start < self.lower) | (self.start > self.upper)
        if outside.any():
            self.notes.append(f"Starting values moved inside the support for {np.array(self.names)[outside].tolist()}.")
            self.start = np.clip(self.start, self.lower, self.upper)

        if not self._in_support(self.start):
            raise ValueError("The initial parameters must satisfy the model restrictions and prior bounds.")

        # initial proposal covariance
        if covariance is not None:
            self.covariance = np.asarray(covariance, np.float64).reshape(parameters.P, parameters.P)
        elif self._gmm_covariance is not None and _cholesky(self._gmm_covariance) is not None:
            self.covariance = self._gmm_covariance
        else:
            self.covariance = np.diag(np.maximum(0.1 * np.abs(self.start), 0.01) ** 2)
            if results is not None:
                self.notes.append("The GMM covariance of theta is not positive definite; using a diagonal proposal.")
        return linear_priors

    # --- configuration ------------------------------------------------------------------------------------------------

    def _configuration_from_results(
            self, results: ProblemResults, bounds_overrides: Dict[str, Any]) -> Tuple[Dict, Dict]:
        """Rebuild solve arguments that reproduce the configuration of the results."""
        old = results._parameters
        values: Dict[str, Optional[Array]] = {}
        bounds: Dict[str, Optional[Tuple[Array, Array]]] = {}
        for name, parameter_type in [('sigma', SigmaParameter), ('pi', PiParameter), ('rho', RhoParameter),
                                     ('beta', BetaParameter), ('gamma', GammaParameter)]:
            matrix = getattr(old, name)
            if matrix.size == 0:
                values[name] = None
                bounds[name] = None
                continue
            value = np.array(getattr(results, name), np.float64, copy=True)
            lower, upper = [np.array(b, np.float64, copy=True) for b in getattr(results, f'{name}_bounds')]
            if bounds_overrides[name] is not None:
                lower = np.c_[np.asarray(bounds_overrides[name][0], np.float64)]
                upper = np.c_[np.asarray(bounds_overrides[name][1], np.float64)]
                lower[np.isnan(lower)] = -np.inf
                upper[np.isnan(upper)] = +np.inf
            for parameter in old.fixed:
                if isinstance(parameter, parameter_type):
                    lower[parameter.location] = upper[parameter.location] = value[parameter.location]
            for parameter in old.unfixed:
                if isinstance(parameter, parameter_type):
                    location = parameter.location
                    if not lower[location] < upper[location]:
                        raise ValueError(f"The bounds of unfixed {name} element {location} must satisfy lb < ub.")
                    value[location] = np.clip(value[location], lower[location], upper[location])
                    if value[location] == 0:
                        value[location] = _nonzero_inside(lower[location], upper[location])
            if name == 'beta':
                value[old.eliminated_beta_index] = np.nan
            if name == 'gamma':
                value[old.eliminated_gamma_index] = np.nan
            values[name] = value
            bounds[name] = (lower, upper)

        # GMM estimates and standard errors of theta and the concentrated-out linear parameters for comparison
        P = old.P
        covariances = np.asarray(results.parameter_covariances, np.float64) / results.problem.N
        theta = np.asarray(results.theta, np.float64).ravel()
        if covariances.shape[0] >= P and np.isfinite(covariances[:P, :P]).all():
            self._gmm_covariance = covariances[:P, :P]
            self.gmm_theta = theta.copy()
            self.gmm_se = np.sqrt(np.clip(np.diag(self._gmm_covariance), 0, None))
        eliminated_beta = old.eliminated_beta_index.ravel()
        eliminated_gamma = old.eliminated_gamma_index.ravel()
        self._gmm_linear = (
            np.r_[np.asarray(results.beta).ravel()[eliminated_beta], np.asarray(results.gamma).ravel()[eliminated_gamma]],
            np.r_[np.asarray(results.beta_se).ravel()[eliminated_beta],
                  np.asarray(results.gamma_se).ravel()[eliminated_gamma]],
        )
        return values, bounds

    @staticmethod
    def _theta_from_results(results: ProblemResults, parameters: Parameters) -> Array:
        """Map results.theta onto the new configuration (the order of unfixed parameters is the same)."""
        old = results._parameters
        old_index = {(type(p).__name__, p.location): i for i, p in enumerate(old.unfixed)}
        theta = np.asarray(results.theta, np.float64).ravel()
        values = []
        for parameter in parameters.unfixed:
            key = (type(parameter).__name__, parameter.location)
            if key not in old_index:
                raise ValueError(f"Parameter {key} is not unfixed in the results.")
            values.append(theta[old_index[key]])
        return np.array(values)

    def _restrict_sigma_signs(
            self, problem: Problem, parameters: Parameters, values: Dict, bounds: Dict) -> Tuple[Parameters, Dict]:
        """Restrict each unfixed diagonal element of sigma to the half-line through zero that contains its starting
        value. Nothing is flipped: with pseudo-random integration nodes, sigma and -sigma give different objectives."""
        if parameters.sigma.size == 0:
            return parameters, bounds
        lower, upper = [np.array(b, np.float64, copy=True) for b in parameters.sigma_bounds]
        restricted = []
        for p, (parameter, name) in enumerate(zip(parameters.unfixed, _parameter_names(parameters))):
            if isinstance(parameter, SigmaParameter) and parameter.location[0] == parameter.location[1]:
                k = parameter.location
                if self.start[p] >= 0 and lower[k] < 0:
                    lower[k] = 0.0
                    restricted.append(f"{name} >= 0")
                elif self.start[p] < 0 and upper[k] > 0:
                    upper[k] = 0.0
                    restricted.append(f"{name} <= 0")
        if not restricted:
            return parameters, bounds
        self.notes.append(f"Sign restrictions (sign of the start): {', '.join(restricted)}.")
        bounds = dict(bounds, sigma=(lower, upper))
        parameters = Parameters(
            problem, values['sigma'], values['pi'], values['rho'], None, values['beta'], values['gamma'],
            bounds['sigma'], bounds['pi'], bounds['rho'], None, bounds['beta'], bounds['gamma'], bounded=True,
            allow_linear_nans=True
        )
        return parameters, bounds

    def _match_priors(self, priors: Mapping[Union[str, int], Prior]) -> List[Prior]:
        """Order priors by theta element."""
        matched: List[Prior] = [Flat() for _ in self.names]
        for key, prior in priors.items():
            if callable(prior) and not isinstance(prior, Prior):
                prior = Custom(prior)
            if not isinstance(prior, Prior):
                raise TypeError(f"The prior for {key!r} is not a Prior.")
            if isinstance(key, (int, np.integer)):
                index = int(key)
            elif key in self.names:
                index = self.names.index(key)
            elif key in self.theta_labels and self.theta_labels.count(key) == 1:
                index = self.theta_labels.index(key)
            else:
                raise KeyError(f"Unknown or ambiguous parameter {key!r}. Use one of {self.names}.")
            if not 0 <= index < len(self.names):
                raise IndexError(f"Prior index {index} is out of range.")
            matched[index] = prior
        return matched

    # --- priors and starting values ------------------------------------------------------------------------------------

    def _expand(self, theta: Array) -> types.SimpleNamespace:
        """Parameter matrices at theta."""
        sigma, pi, rho, _, beta, gamma = self._parameters.expand(theta)
        return types.SimpleNamespace(theta=np.asarray(theta), sigma=sigma, pi=pi, rho=rho, beta=beta, gamma=gamma)

    def _in_support(self, theta: Array) -> bool:
        if not (np.all(np.isfinite(theta)) and np.all(theta >= self.lower) and np.all(theta <= self.upper)):
            return False
        return not isinstance(self.problem, IncomeSieveProblem) or self.problem._sieve_in_support(self._expand(theta).pi)

    def _solve_at_parameters(self, **kwargs: Any) -> ProblemResults:
        # The sampler has already constructed the sieve matrices and enforces the joint shape support.
        if isinstance(self.problem, IncomeSieveProblem):
            return Problem.solve(self.problem, **kwargs)
        return self.problem.solve(**kwargs)

    def log_prior_density(self, theta: Any) -> float:
        """Log prior density at theta (up to a constant), ``-inf`` outside bounds or prior supports."""
        theta = np.asarray(theta, np.float64).ravel()
        if not self._in_support(theta):
            return -np.inf
        value = float(sum(prior(x) for prior, x in zip(self.priors, theta)))
        if np.isfinite(value) and self.log_prior is not None:
            value += float(self.log_prior(self._expand(theta)))
        return value if not np.isnan(value) else -np.inf

    def _dispersed_starts(self, chains: int, overdispersion: float, rng: np.random.Generator) -> Array:
        """Starting values drawn around the centre from N(start, overdispersion^2 * covariance) within the support."""
        factor = _cholesky(self.covariance)
        starts = np.tile(self.start, (chains, 1))
        if overdispersion <= 0 or factor is None:
            return starts
        for c in range(chains):
            for _ in range(100):
                candidate = self.start + overdispersion * factor @ rng.standard_normal(self.start.size)
                if np.isfinite(self.log_prior_density(candidate)):
                    starts[c] = candidate
                    break
        return starts

    # --- sampling -----------------------------------------------------------------------------------------------------

    def _run_chain(self, *arguments: Any, report: Optional[Callable] = None) -> Dict:
        """Run one chain (implemented by subclasses)."""
        raise NotImplementedError

    def _make_results(self, *arguments: Any) -> Any:
        """Structure the chains' output (implemented by subclasses)."""
        raise NotImplementedError

    def sample(
            self, draws: int = 1000, warmup: int = 1000, chains: int = 4, thin: int = 1, seed: Optional[int] = None,
            initial: Optional[Any] = None, overdispersion: float = 1.0, processes: int = 1,
            target_acceptance: Optional[float] = None, adapt_covariance: bool = True,
            progress: bool = True, delayed_acceptance: bool = False,
            threads_per_chain: int = 1) -> 'QuasiBayesResults':
        """Sample from the (quasi-)posterior with adaptive random-walk Metropolis for theta.

        Parameters
        ----------
        draws : `int, optional`
            Kept draws per chain (after thinning).
        warmup : `int, optional`
            Warmup (adaptation) iterations per chain, which are discarded.
        chains : `int, optional`
            Number of chains. R-hat needs at least two.
        thin : `int, optional`
            Keep every ``thin``-th draw after warmup.
        seed : `int, optional`
            Seed for reproducibility.
        initial : `array-like, optional`
            Starting values, one row per chain. By default, draws from N(start, overdispersion^2 * covariance) within
            the support (the centre if the density is zero there).
        overdispersion : `float, optional`
            Scale of the dispersion of default starting values in units of the initial proposal covariance.
        processes : `int, optional`
            Run chains in this many spawned processes. Priors, ``log_prior``, and solve options must then be picklable,
            and scripts need an ``if __name__ == '__main__':`` guard. By default, chains run one after another.
        target_acceptance : `float, optional`
            Target acceptance rate of the adaptation. By default, ``0.234 + 0.206 / dim``.
        adapt_covariance : `bool, optional`
            Learn the proposal covariance from the chain during warmup. If ``False``, only the global scale of the
            initial covariance (by default the GMM covariance) is adapted.
        progress : `bool, optional`
            Print one line per chain (and progress at each quarter when running in this process).
        delayed_acceptance : `bool, optional`
            After warmup, screen proposals with a Gaussian approximation to the posterior (fitted to the chain's
            warmup draws) before evaluating the model, with a second-stage correction so that the chain still targets
            the exact posterior (delayed-acceptance Metropolis, Christen and Fox, 2005). It saves the evaluations of
            proposals that the approximation rejects; it pays off when the posterior is close to Gaussian. By
            default, ``False``.
        threads_per_chain : `int, optional`
            BLAS threads in each worker process (with ``processes > 1``). By default, one, which avoids
            oversubscription when chains run side by side.
        """
        if draws < 1 or warmup < 0 or chains < 1 or thin < 1 or processes < 1:
            raise ValueError("draws, chains, thin, and processes must be positive and warmup nonnegative.")
        seed_sequence = np.random.SeedSequence(seed)
        start_seed, linear_seed, *chain_seeds = seed_sequence.spawn(chains + 2)
        if initial is None:
            starts = self._dispersed_starts(chains, overdispersion, np.random.default_rng(start_seed))
        else:
            starts = np.atleast_2d(np.asarray(initial, np.float64))
            if starts.shape != (chains, self.start.size):
                raise ValueError(f"initial must be {chains} by {self.start.size}.")
        arguments = [
            (starts[c], chain_seeds[c], warmup, draws, thin, target_acceptance, adapt_covariance, delayed_acceptance)
            for c in range(chains)
        ]

        start_time = time.time()
        outputs: List[Dict] = []
        if processes == 1:
            for c in range(chains):
                report = self._reporter(c, chains) if progress else None
                with _quiet():
                    outputs.append(self._run_chain(*arguments[c], report=report))
                if progress:
                    self._print_chain(c, chains, outputs[-1])
        else:
            try:
                pickle.dumps(self)
            except Exception as exception:
                raise ValueError(
                    f"processes > 1 requires picklable priors, log_prior, and solve options (e.g., module-level "
                    f"functions instead of lambdas): {exception}"
                ) from exception
            with _single_threaded_children(threads_per_chain), \
                    _worker_pool(min(processes, chains), {'sampler': self}) as executor:
                futures = [executor.submit(_chain_worker, a) for a in arguments]
                for c, future in enumerate(futures):
                    outputs.append(future.result())
                    if progress:
                        self._print_chain(c, chains, outputs[-1])
        return self._make_results(outputs, warmup, thin, time.time() - start_time, linear_seed)

    @staticmethod
    def _reporter(chain: int, chains: int) -> Callable[[int, int, float], None]:
        """Print progress at each quarter of a chain."""
        def report(iteration: int, total: int, elapsed: float) -> None:
            if iteration in {total // 4, total // 2, 3 * total // 4} and iteration < total:
                remaining = elapsed / iteration * (total - iteration)
                print(f"  chain {chain + 1}/{chains}: {100 * iteration // total}% ({elapsed:.0f} s, "
                      f"~{remaining:.0f} s left)", flush=True)
        return report

    @staticmethod
    def _print_chain(chain: int, chains: int, output: Dict) -> None:
        """Print one line about a finished chain."""
        note = f"; {output['note']}" if 'note' in output else ""
        if output.get('screened'):
            note += f"; {output['screened']} proposals screened out without evaluation"
        print(f"chain {chain + 1}/{chains}: {output['time']:.0f} s, acceptance {output['acceptance']:.2f} "
              f"(warmup {output['warmup_acceptance']:.2f}), {output['evaluations']} evaluations, "
              f"{output['failed']} failed{note}", flush=True)

class QuasiBayes(_Sampler):
    r"""Quasi-Bayesian (Laplace-type) estimator of Chernozhukov and Hong (2003) on pyBLP's GMM objective.

    Parameters
    ----------
    problem : `Problem or ProblemResults`
        The :class:`Problem`, or :class:`ProblemResults` from (typically two-step) GMM estimation of it. With results,
        the parameter configuration (which elements are fixed, unfixed, or concentrated out), the bounds, the weighting
        matrix, the starting delta, ``shares_bounds``, ``costs_bounds``, the chains' starting values, and the initial
        proposal covariance all default to the ones in the results.
    results : `ProblemResults, optional`
        Results to take the defaults from (if ``problem`` is a :class:`Problem`).
    W : `array-like, optional`
        Weighting matrix. For a calibrated quasi-posterior it should be efficient (the inverse of the moment
        covariances). By default, ``results.W`` for two-step results (so that the quasi-posterior mode with flat priors
        is the GMM estimate) and ``results.updated_W`` otherwise. Required without results.
    priors : `dict, optional`
        Univariate priors (:class:`Normal`, :class:`HalfNormal`, :class:`LogNormal`, :class:`Uniform`, :class:`Flat`,
        :class:`Custom`) keyed by parameter name (see :attr:`names`, e.g., ``'sigma[prices, prices]'``), pyBLP theta
        label (e.g., ``'prices x prices'``), or index into theta. Parameters without a prior get :class:`Flat` on their
        bounds. Priors restrict the support (e.g., :class:`HalfNormal` to nonnegative values).
    log_prior : `callable, optional`
        Additional joint log prior ``log_prior(values) -> float``, where ``values`` has attributes ``theta`` (vector)
        and ``sigma``, ``pi``, ``rho``, ``beta``, ``gamma`` (matrices with fixed values filled in and concentrated-out
        elements as NaN). Use it for priors on functions of several parameters, such as the mean of a lognormal price
        coefficient, ``exp(pi + sigma ** 2 / 2)``.
    sigma, pi, rho, beta, gamma : `array-like, optional`
        Parameter configuration and starting values as in :meth:`Problem.solve` (only without results).
    sigma_bounds, pi_bounds, rho_bounds, beta_bounds, gamma_bounds : `tuple, optional`
        Bounds as in :meth:`Problem.solve`. With results, these override the bounds in the results. Bounds define the
        support of flat priors.
    delta : `array-like, optional`
        Starting mean utilities. By default, ``results.delta`` or the logit delta. Afterwards, each contraction starts
        from the delta of the chain's current state.
    restrict_sigma_signs : `bool, optional`
        Restrict each unfixed diagonal element of sigma to the half-line through zero that contains its starting value
        (e.g., ``sigma >= 0`` for a positive GMM estimate). With symmetric integration nodes, sigma and -sigma give the
        same objective, so without this the quasi-posterior has a mirror-image mode. Nothing is flipped, since with
        pseudo-random nodes the two signs give (slightly) different objectives. By default, ``True``.
    covariance : `array-like, optional`
        Initial proposal covariance of theta. By default, the GMM covariance of theta in the results (``SE ** 2``),
        else a diagonal matrix with standard deviations of 10% of the absolute starting values (at least 0.01).
    batched : `bool, optional`
        Solve the share contractions of all markets at once (:mod:`pyblp.bayes_batched`) before each evaluation of
        pyBLP's objective, which then uses these solutions instead of solving each market again. The solutions equal
        pyBLP's market-by-market ones up to rounding. ``None`` (default) batches when it is supported and markets are
        small (median of products x agents at most 50,000). ``True`` requests batching whenever supported.
        ``False`` disables batching. Income sieves also check the size of the padded basis arrays.
    solve_options
        Other arguments to :meth:`Problem.solve`, such as ``iteration``, ``fp_type``, ``shares_bounds``,
        ``costs_bounds``, or ``micro_moments`` (which must be passed again if the results used micro moments).

    """

    _controlled = {
        'optimization', 'method', 'W', 'delta', 'delta_behavior', 'error_behavior', 'error_punishment',
        'scale_objective', 'initial_update', 'check_optimality', 'finite_differences', 'phi', 'phi_bounds',
        'resample_agent_data',
    }

    def __init__(
            self, problem: Union[Problem, ProblemResults], results: Optional[ProblemResults] = None,
            W: Optional[Any] = None, priors: Optional[Mapping[Union[str, int], Prior]] = None,
            log_prior: Optional[Callable[[Any], float]] = None, sigma: Optional[Any] = None,
            pi: Optional[Any] = None, rho: Optional[Any] = None, beta: Optional[Any] = None,
            gamma: Optional[Any] = None, sigma_bounds: Optional[Tuple[Any, Any]] = None,
            pi_bounds: Optional[Tuple[Any, Any]] = None, rho_bounds: Optional[Tuple[Any, Any]] = None,
            beta_bounds: Optional[Tuple[Any, Any]] = None, gamma_bounds: Optional[Tuple[Any, Any]] = None,
            delta: Optional[Any] = None, restrict_sigma_signs: bool = True, covariance: Optional[Any] = None,
            batched: Optional[bool] = None, increments: Optional[Any] = None, coefficients: Optional[Any] = None,
            **solve_options: Any) -> None:
        problem, results = self._coerce(problem, results)
        controlled = self._controlled & set(solve_options)
        if controlled:
            raise ValueError(f"These solve options are set by QuasiBayes and cannot be passed: {sorted(controlled)}.")
        for name in ['demand_moment_types', 'supply_moment_types']:
            if solve_options.get(name, 'levels') != 'levels':
                raise NotImplementedError("Only 'levels' moments are supported.")

        # parameter configuration, priors, starting values, and the initial proposal covariance
        self._configure(
            problem, results, priors, log_prior, {'sigma': sigma, 'pi': pi, 'rho': rho, 'beta': beta, 'gamma': gamma},
            {'sigma': sigma_bounds, 'pi': pi_bounds, 'rho': rho_bounds, 'beta': beta_bounds, 'gamma': gamma_bounds},
            restrict_sigma_signs, covariance, increments=increments, coefficients=coefficients
        )

        # weighting matrix, starting delta, and solve options
        if results is not None:
            if W is None:
                W = results.W if results.step >= 2 else results.updated_W
                if results.step < 2:
                    self.notes.insert(0,
                        "W is results.updated_W (the results are from one-step GMM), so the quasi-posterior mode "
                        "with flat priors is not exactly the GMM estimate."
                    )
            if delta is None:
                delta = results.delta
            solve_options.setdefault('costs_bounds', results._costs_bounds)
            solve_options.setdefault('shares_bounds', results._shares_bounds)
        elif W is None:
            raise ValueError("W is required without results. Use an efficient weighting matrix.")
        M = problem.MD + problem.MS + problem.MC + len(solve_options.get('micro_moments', ()))
        self.W = np.asarray(W, np.float64)
        if self.W.shape != (M, M):
            raise ValueError(
                f"W is {self.W.shape[0]} by {self.W.shape[1]} but there are {M} moments. If the results used micro "
                f"moments, pass the same micro_moments again."
            )
        self.delta = None if delta is None else np.c_[np.asarray(delta, np.float64)]
        self.solve_options = dict(solve_options)

        # all markets' contractions at once, when supported (and by default when markets are small)
        sigma, pi, rho, *_ = self._parameters.expand(self.start)
        shares_bounds = problem._coerce_optional_bounds(
            self.solve_options.get('shares_bounds', (1e-300, None)), 'shares_bounds'
        )
        self._templates: Optional[Dict] = None
        self._batched, self.contraction = make_batched(
            problem, self._parameters, self.solve_options.get('iteration'),
            self.solve_options.get('fp_type', 'safe_linear'), shares_bounds, sigma, pi, rho, batched
        )

        # conditional covariance of concentrated-out linear parameters (the IV part of the objective is exact)
        self.linear_covariance = self._compute_linear_covariance()

        # fast direct GMM objective for demand-only batched problems (bypasses Problem.solve's per-market loop)
        self._fast_demand = self._build_fast_demand()

    def _build_fast_demand(self) -> Optional[Dict[str, Any]]:
        """Precompute the linear IV projection for demand-only batched problems, verified against Problem.solve."""
        problem, parameters, batched = self.problem, self._parameters, self._batched
        if batched is None or problem.K3 > 0 or problem.H > 0 or self.solve_options.get('micro_moments'):
            return None
        elim = parameters.eliminated_beta_index.ravel()
        theta_beta_idx = ~elim
        X1_theta = problem._compute_true_X1(index=theta_beta_idx) if theta_beta_idx.any() else None
        X1_elim = np.asarray(problem.products.X1[:, elim], np.float64)
        ZD = np.asarray(problem.products.ZD, np.float64)
        ZX = ZD.T @ X1_elim
        if ZX.shape[1] > 0:
            A = ZX.T @ self.W @ ZX
            B = ZX.T @ self.W
            try:
                proj = scipy.linalg.solve(A, B, assume_a='pos')
            except np.linalg.LinAlgError:
                proj = scipy.linalg.pinvh(A) @ B
        else:
            proj = None
        fast = {
            'elim': elim, 'theta_beta_idx': theta_beta_idx, 'X1_theta': X1_theta,
            'ZD': ZD, 'ZX': ZX, 'proj': proj, 'absorb': problem._absorb_demand_ids,
        }
        # verify exact match against pyBLP's objective at self.start
        ref_out: List[Any] = []

        def check_routine(initial: Array, _: Any, objective_function: Callable, *__: Any, **___: Any) -> None:
            ref_out.append(self._objective(objective_function, self.start, self.delta))
            raise _SamplingDone

        try:
            with _quiet():
                self._solve_with(check_routine)
        except Exception:
            return None
        ref_obj, _, ref_progress = ref_out[0]
        if not (np.isfinite(ref_obj) and bool(np.all(ref_progress.fp_converged))):
            return None
        self._fast_demand = fast
        fast_obj, _, fast_beta = self._eval_fast_demand(self.start, self.delta)
        self._fast_demand = None
        ok = (
            np.isfinite(fast_obj)
            and np.isclose(fast_obj, float(ref_obj), rtol=1e-9, atol=1e-9)
            and np.allclose(fast_beta, ref_progress.beta.ravel(), rtol=1e-9, atol=1e-9)
        )
        return fast if ok else None

    def _eval_fast_demand(self, theta: Array, start_delta: Optional[Array]) -> Tuple[float, Optional[Array], Optional[Array]]:
        """Direct exact GMM objective for demand-only batched problems (no Problem.solve per-market overhead)."""
        fast = self._fast_demand
        batched = self._batched
        assert fast is not None and batched is not None
        sigma, pi, rho, _, beta, _ = self._parameters.expand(theta)
        start = start_delta if start_delta is not None else self.problem._compute_logit_delta(rho)
        with np.errstate(all='ignore'):
            prepared = batched.prepare(batched.compute_mu(sigma, pi))
            solution = batched.solve(batched.stack(start), prepared, (sigma, pi, rho))
        if not (solution['handled'].all() and solution['converged'].all()):
            return np.inf, None, None
        delta = batched.unstack(solution['delta'])
        if not np.isfinite(delta).all():
            return np.inf, None, None
        y = delta
        if fast['X1_theta'] is not None:
            y = y - fast['X1_theta'] @ np.c_[beta[fast['theta_beta_idx'].reshape(beta.shape)]]
        if fast['absorb'] is not None:
            y, errors = fast['absorb'](y)
            if errors:
                return np.inf, None, None
        Zy = (fast['ZD'].T @ y).ravel()
        beta_full = beta.ravel().copy()
        if fast['proj'] is not None:
            b_hat = fast['proj'] @ Zy
            beta_full[fast['elim']] = b_hat
            g = (Zy - fast['ZX'] @ b_hat) / self.problem.N
        else:
            g = Zy / self.problem.N
        objective = float(self.problem.N * (g @ self.W @ g))
        if not np.isfinite(objective):
            return np.inf, None, None
        return objective, delta, beta_full

    def _compute_linear_covariance(self) -> Array:
        """Covariance (N G'WG)^-1 of the concentrated-out linear parameters given theta."""
        problem, parameters = self.problem, self._parameters
        N = problem.N
        X1 = problem.products.X1[:, parameters.eliminated_beta_index.ravel()]
        X_list, Z_list = [X1], [problem.products.ZD]
        if problem.K3 > 0:
            X3 = problem.products.X3[:, parameters.eliminated_gamma_index.ravel()]
            X_list = [np.c_[X1, np.zeros((N, X3.shape[1]))], np.c_[np.zeros((N, X1.shape[1])), X3]]
            Z_list.append(problem.products.ZS)
        K = X_list[0].shape[1]
        if K == 0:
            return np.zeros((0, 0))
        G = np.vstack([Z.T @ X for Z, X in zip(Z_list, X_list)]) / N
        W = self.W[:G.shape[0], :G.shape[0]]
        precision = N * G.T @ W @ G
        covariance = scipy.linalg.pinvh(precision)
        return (covariance + covariance.T) / 2

    # --- evaluation ---------------------------------------------------------------------------------------------------

    def _solve_with(self, routine: Callable, delta: Optional[Array] = None) -> None:
        """Call Problem.solve with a custom optimization routine that does the work and then raises _SamplingDone."""
        values, bounds = self._values, self._bounds
        try:
            self._solve_at_parameters(
                sigma=values['sigma'], pi=values['pi'], rho=values['rho'], beta=values['beta'], gamma=values['gamma'],
                sigma_bounds=bounds['sigma'], pi_bounds=bounds['pi'], rho_bounds=bounds['rho'],
                beta_bounds=bounds['beta'], gamma_bounds=bounds['gamma'],
                delta=self.delta if delta is None else delta, method='1s', W=self.W,
                optimization=Optimization(routine, compute_gradient=False), check_optimality='gradient',
                delta_behavior='last', error_behavior='punish', error_punishment=np.inf, **self.solve_options
            )
        except _SamplingDone:
            return
        raise RuntimeError("The sampling routine did not finish.")

    def _objective(self, objective_function: Callable, theta: Array, current_delta: Optional[Array]) -> Tuple:
        """pyBLP's objective at theta. Markets are re-parameterized copies of markets built once (instead of being
        built from the problem's data at every evaluation). If batched, all markets' contractions are first solved at
        once from the current delta, and pyBLP's market-by-market code uses these solutions."""
        batched = self._batched
        if self.problem._dynamics is not None:
            return objective_function(theta)
        if self._templates is None:
            self._templates = batched.markets if batched is not None else build_templates(
                self.problem, self._parameters, self.start
            )
        problem_market.market_templates = self._templates
        try:
            if batched is not None:
                sigma, pi, rho, *_ = self._parameters.expand(theta)
                start = current_delta if current_delta is not None else self.problem._compute_logit_delta(rho)
                with np.errstate(all='ignore'):
                    prepared = batched.prepare(batched.compute_mu(sigma, pi))
                    solution = batched.solve(batched.stack(start), prepared, (sigma, pi, rho))
                problem_market.precomputed_deltas = batched.precomputed(solution)
            return objective_function(theta)
        finally:
            problem_market.precomputed_deltas = None
            problem_market.market_templates = None

    def evaluate(self, thetas: Any) -> Dict[str, Array]:
        """Evaluate the objective and the log quasi-posterior at each row of ``thetas`` (e.g., a grid over a ridge).

        Each evaluation starts from the delta of the last valid row. Returns a dict with ``objective`` (``inf`` where pyBLP
        reported an error), ``log_posterior`` (up to a constant), ``beta`` and ``gamma`` (concentrated values).
        """
        thetas = np.atleast_2d(np.asarray(thetas, np.float64))
        if thetas.shape[1] != self.start.size:
            raise ValueError(f"thetas must have {self.start.size} columns: {self.names}.")
        output: Dict[str, List] = {'objective': [], 'log_posterior': [], 'beta': [], 'gamma': []}

        if self._fast_demand is not None:
            current_delta = None if self.delta is None else self.delta.copy()
            for theta in thetas:
                inside = self._in_support(theta)
                objective, beta_hat = np.inf, None
                if inside:
                    objective, new_delta, beta_hat = self._eval_fast_demand(theta, current_delta)
                    if new_delta is not None:
                        current_delta = new_delta
                prior = self.log_prior_density(theta)
                output['objective'].append(objective)
                output['log_posterior'].append(prior - 0.5 * objective if np.isfinite(objective) else -np.inf)
                output['beta'].append(np.full(self.problem.K1, np.nan) if beta_hat is None else beta_hat)
                output['gamma'].append(np.full(self.problem.K3, np.nan))
            return {k: np.array(v) for k, v in output.items()}

        warm_start = _WarmStart(self.delta)

        def routine(initial: Array, _: Any, objective_function: Callable, *__: Any, **___: Any) -> None:
            for theta in thetas:
                inside = self._in_support(theta)
                objective, progress = np.inf, None
                if inside:
                    warm_start.before()
                    objective, _, progress = self._objective(objective_function, theta, warm_start.current)
                    warm_start.after(progress, np.isfinite(objective) and bool(np.all(progress.fp_converged)))
                    warm_start.accept()
                prior = self.log_prior_density(theta)
                output['objective'].append(objective)
                output['log_posterior'].append(prior - 0.5 * objective if np.isfinite(objective) else -np.inf)
                output['beta'].append(np.full(self.problem.K1, np.nan) if progress is None else progress.beta.ravel())
                output['gamma'].append(np.full(self.problem.K3, np.nan) if progress is None else progress.gamma.ravel())
            raise _SamplingDone

        with _quiet():
            self._solve_with(routine)
        return {k: np.array(v) for k, v in output.items()}

    def _run_chain(
            self, start: Array, seed: np.random.SeedSequence, warmup: int, draws: int, thin: int,
            target_acceptance: Optional[float], adapt_covariance: bool, delayed_acceptance: bool = False,
            report: Optional[Callable] = None) -> Dict:
        """Run one chain inside Problem.solve."""
        rng = np.random.default_rng(seed)
        counts = {'evaluations': 0, 'failed': 0, 'prior_zero': 0}
        output: Dict[str, Any] = {}
        if self._fast_demand is not None:
            warm = types.SimpleNamespace(
                current=None if self.delta is None else self.delta.copy(), candidate=None
            )

            def fast_log_target(theta: Array) -> Tuple[float, Any]:
                prior = self.log_prior_density(theta)
                if not np.isfinite(prior):
                    counts['prior_zero'] += 1
                    return -np.inf, None
                counts['evaluations'] += 1
                objective, new_delta, beta_hat = self._eval_fast_demand(theta, warm.current)
                if not np.isfinite(objective) or new_delta is None:
                    counts['failed'] += 1
                    warm.candidate = None
                    return -np.inf, None
                warm.candidate = new_delta
                return prior - 0.5 * objective, (float(objective), beta_hat, np.zeros(0))

            def on_accept() -> None:
                if warm.candidate is not None:
                    warm.current = warm.candidate

            chain_start = np.asarray(start, np.float64)
            if not np.isfinite(fast_log_target(chain_start)[0]):
                output['note'] = "density zero at the dispersed start; started at the centre instead"
                chain_start = self.start.copy()
            output['start'] = chain_start
            output.update(_adaptive_metropolis(
                fast_log_target, chain_start, self.lower, self.upper, self.covariance, rng, warmup, draws, thin,
                target_acceptance, adapt_covariance, report, on_accept, delayed_acceptance=delayed_acceptance
            ))
        else:
            warm_start = _WarmStart(self.delta)

            def routine(initial: Array, _: Any, objective_function: Callable, *__: Any, **___: Any) -> None:
                def log_target(theta: Array) -> Tuple[float, Any]:
                    prior = self.log_prior_density(theta)
                    if not np.isfinite(prior):
                        counts['prior_zero'] += 1
                        return -np.inf, None
                    counts['evaluations'] += 1
                    warm_start.before()
                    objective, _, progress = self._objective(objective_function, theta, warm_start.current)
                    valid = np.isfinite(objective) and bool(np.all(progress.fp_converged))
                    warm_start.after(progress, valid)
                    if not valid:
                        counts['failed'] += 1
                        return -np.inf, None
                    extra = (float(objective), progress.beta.ravel().copy(), progress.gamma.ravel().copy())
                    return prior - 0.5 * objective, extra

                chain_start = np.asarray(start, np.float64)
                if not np.isfinite(log_target(chain_start)[0]):
                    output['note'] = "density zero at the dispersed start; started at the centre instead"
                    chain_start = self.start.copy()
                output['start'] = chain_start
                output.update(_adaptive_metropolis(
                    log_target, chain_start, self.lower, self.upper, self.covariance, rng, warmup, draws, thin,
                    target_acceptance, adapt_covariance, report, warm_start.accept,
                    delayed_acceptance=delayed_acceptance
                ))
                raise _SamplingDone

            self._solve_with(routine)
        extra = output.pop('extra')
        output['objective'] = np.array([e[0] for e in extra])
        output['beta_hat'] = np.array([e[1] for e in extra]).reshape(draws, self.problem.K1)
        output['gamma_hat'] = np.array([e[2] for e in extra]).reshape(draws, self.problem.K3)
        output.update(counts)
        return output

    def _make_results(
            self, outputs: List[Dict], warmup: int, thin: int, total_time: float,
            linear_seed: np.random.SeedSequence) -> 'QuasiBayesResults':
        """Structure the chains' output."""
        return QuasiBayesResults(self, outputs, warmup, thin, total_time, linear_seed)

    def __str__(self) -> str:
        rows = []
        for i, name in enumerate(self.names):
            gmm = _format_value(self.gmm_theta[i]) if self.gmm_theta is not None else ""
            se = _format_value(self.gmm_se[i]) if self.gmm_se is not None else ""
            rows.append([name, str(self.priors[i]), _format_value(self.lower[i]), _format_value(self.upper[i]),
                         _format_value(self.start[i]), gmm, se])
        table = _format_table(["parameter", "prior", "lower", "upper", "start", "GMM", "SE"], rows, "Quasi-Bayes setup")
        extra = [
            f"N = {self.problem.N}, moments = {self.W.shape[0]}, concentrated out: {self.linear_names or 'none'}",
            f"contractions: {self.contraction}"
            + ("; objective: direct demand GMM" if self._fast_demand is not None else ""),
        ]
        if self.log_prior is not None:
            extra.append(f"joint log prior: {getattr(self.log_prior, '__name__', 'callable')}")
        return "\n".join([table, *extra, *self.notes])


# ----------------------------------------------------------------------------------------------------------------------
# results
# ----------------------------------------------------------------------------------------------------------------------

class QuasiBayesResults(StringRepresentation):
    """Draws from the quasi-posterior with summaries and diagnostics.

    Attributes
    ----------
    names : `list`
        Names of the sampled parameters (theta).
    linear_names : `list`
        Names of the concentrated-out linear parameters.
    theta : `ndarray`
        Draws of theta, (chains, draws, P).
    linear : `ndarray`
        Joint draws of the concentrated-out linear parameters, (chains, draws, K), from their exact conditional
        distribution given theta.
    linear_hat : `ndarray`
        Concentrated (IV) values of the same parameters at each draw of theta.
    beta, gamma : `ndarray`
        Full beta and gamma vectors at each draw (joint draws for concentrated-out elements), (chains, draws, K1/K3).
    log_posterior, objective : `ndarray`
        Log quasi-posterior (up to a constant) and GMM objective at each draw, (chains, draws).
    samples : `dict`
        Draws of each named parameter (theta and linear), (chains, draws).
    acceptance, warmup_acceptance : `ndarray`
        Acceptance rates per chain after and during warmup.
    evaluations, failed : `ndarray`
        Objective evaluations per chain and how many of them pyBLP reported errors for (treated as zero density).
    chain_times : `ndarray`
        Seconds per chain.
    total_time : `float`
        Seconds for all chains.
    map_theta : `ndarray`
        Draw with the largest quasi-posterior density.
    """

    def __init__(
            self, sampler: QuasiBayes, outputs: List[Dict], warmup: int, thin: int, total_time: float,
            linear_seed: np.random.SeedSequence) -> None:
        self.sampler = sampler
        self.names = list(sampler.names)
        self.linear_names = list(sampler.linear_names)
        self.warmup = warmup
        self.thin = thin
        self.total_time = total_time
        self.theta = np.stack([o['theta'] for o in outputs])
        self.log_posterior = np.stack([o['log_density'] for o in outputs])
        self.objective = np.stack([o['objective'] for o in outputs])
        beta_hat = np.stack([o['beta_hat'] for o in outputs])
        gamma_hat = np.stack([o['gamma_hat'] for o in outputs])
        self.acceptance = np.array([o['acceptance'] for o in outputs])
        self.warmup_acceptance = np.array([o['warmup_acceptance'] for o in outputs])
        self.evaluations = np.array([o['evaluations'] for o in outputs])
        self.failed = np.array([o['failed'] for o in outputs])
        self.outside = np.array([o['outside'] + o['prior_zero'] for o in outputs])
        self.screened = np.array([o.get('screened', 0) for o in outputs])
        self.chain_times = np.array([o['time'] for o in outputs])
        self.starts = np.stack([o['start'] for o in outputs])
        self.proposal_covariances = np.stack([o['proposal_covariance'] for o in outputs])
        self.chain_notes = [o.get('note') for o in outputs]
        self.chains, self.draws = self.theta.shape[:2]

        # joint draws of the concentrated-out linear parameters
        parameters = sampler._parameters
        eliminated_beta = parameters.eliminated_beta_index.ravel()
        eliminated_gamma = parameters.eliminated_gamma_index.ravel()
        self.linear_hat = np.concatenate([beta_hat[..., eliminated_beta], gamma_hat[..., eliminated_gamma]], axis=-1)
        K = self.linear_hat.shape[-1]
        noise = np.zeros_like(self.linear_hat)
        if K > 0:
            factor = _cholesky(sampler.linear_covariance + 1e-14 * np.eye(K) * np.abs(np.diag(sampler.linear_covariance)).max())
            if factor is None:
                eigenvalues, eigenvectors = np.linalg.eigh(sampler.linear_covariance)
                factor = eigenvectors * np.sqrt(np.clip(eigenvalues, 0, None))
            noise = np.random.default_rng(linear_seed).standard_normal(self.linear_hat.shape) @ factor.T
        self.linear = self.linear_hat + noise
        self.beta, self.gamma = beta_hat.copy(), gamma_hat.copy()
        self.beta[..., eliminated_beta] = self.linear[..., :eliminated_beta.sum()]
        self.gamma[..., eliminated_gamma] = self.linear[..., eliminated_beta.sum():]

        self.samples = {n: self.theta[..., i] for i, n in enumerate(self.names)}
        self.samples.update({n: self.linear[..., i] for i, n in enumerate(self.linear_names)})
        chain, draw = np.unravel_index(np.argmax(self.log_posterior), self.log_posterior.shape)
        self.map_theta = self.theta[chain, draw].copy()
        self.map_index = (int(chain), int(draw))
        self._summary_cache: Dict[float, Dict[str, Array]] = {}

    _title = "Quasi-Bayes posterior"

    def _blocks(self) -> Tuple[List[str], Array, Array, Array]:
        """Names, stacked draws (chains, draws, K), and GMM estimates and SEs of the summarized parameters."""
        names = self.names + self.linear_names
        stacked = np.concatenate([self.theta, self.linear], axis=-1)
        sampler = self.sampler
        gmm = np.full(len(names), np.nan)
        se = np.full(len(names), np.nan)
        if sampler.gmm_theta is not None:
            gmm[:len(self.names)], se[:len(self.names)] = sampler.gmm_theta, sampler.gmm_se
        if sampler._gmm_linear is not None:
            gmm[len(self.names):], se[len(self.names):] = sampler._gmm_linear
        return names, stacked, gmm, se

    def _footer(self, summary: Dict[str, Array]) -> str:
        """Diagnostics below the summary table."""
        footer = (
            f"acceptance {self.acceptance.min():.2f}-{self.acceptance.max():.2f}, failed evaluations "
            f"{self.failed.sum()} of {self.evaluations.sum()}, max R-hat {np.nanmax(summary['rhat']):.3f}, "
            f"min ESS {np.nanmin(summary['ess_bulk']):.0f}"
        )
        if self.linear_names:
            footer += "\nlinear parameters: joint draws from N(beta_hat(theta), (N G'WG)^-1)"
        return footer

    def summary(self, level: float = 0.95) -> Dict[str, Array]:
        """Posterior summaries of theta and the linear parameters: mean, median, sd, credible interval bounds (equal
        tails at ``level``), R-hat, bulk and tail ESS, and the GMM estimates and SEs if available."""
        if level in self._summary_cache:
            return self._summary_cache[level]
        names, stacked, gmm, se = self._blocks()
        flat = stacked.reshape(-1, stacked.shape[-1])
        tails = [(1 - level) / 2, (1 + level) / 2]
        quantiles = np.quantile(flat, tails, axis=0)
        summary = {
            'names': np.array(names),
            'mean': flat.mean(axis=0),
            'median': np.median(flat, axis=0),
            'sd': flat.std(axis=0, ddof=1) if flat.shape[0] > 1 else np.full(len(names), np.nan),
            'lower': quantiles[0],
            'upper': quantiles[1],
            'rhat': np.array([rhat(stacked[..., k]) for k in range(len(names))]),
            'ess_bulk': np.array([ess_bulk(stacked[..., k]) for k in range(len(names))]),
            'ess_tail': np.array([ess_tail(stacked[..., k]) for k in range(len(names))]),
            'gmm': gmm,
            'gmm_se': se,
        }
        self._summary_cache[level] = summary
        return summary

    def format_summary(self, level: float = 0.95) -> str:
        """Compact table of the summary."""
        s = self.summary(level)
        low, high = f"{100 * (1 - level) / 2:g}%", f"{100 * (1 + level) / 2:g}%"
        has_gmm = np.isfinite(s['gmm']).any()
        header = ["parameter"] + (["GMM", "SE"] if has_gmm else []) + ["mean", "median", "sd", low, high, "R-hat",
                                                                      "ESS"]
        rows = []
        for k, name in enumerate(s['names']):
            row = [name]
            if has_gmm:
                row += [_format_value(s['gmm'][k]), _format_value(s['gmm_se'][k])]
            row += [_format_value(s[c][k]) for c in ['mean', 'median', 'sd', 'lower', 'upper']]
            row += [f"{s['rhat'][k]:.3f}" if np.isfinite(s['rhat'][k]) else "",
                    f"{s['ess_bulk'][k]:.0f}" if np.isfinite(s['ess_bulk'][k]) else ""]
            rows.append(row)
        title = (
            f"{self._title}: {self.chains} chains x {self.draws} draws (warmup {self.warmup}"
            f"{f', thin {self.thin}' if self.thin > 1 else ''}), {self.total_time:.0f} s"
        )
        table = _format_table(header, rows, title)
        return f"{table}\n{self._footer(s)}"

    def __str__(self) -> str:
        return self.format_summary()

    def to_dataframe(self, level: float = 0.95) -> Any:
        """Summary as a pandas DataFrame (requires pandas)."""
        import pandas as pd
        s = dict(self.summary(level))
        return pd.DataFrame({k: v for k, v in s.items() if k != 'names'}, index=s['names'])

    def flat(self, name: Optional[str] = None) -> Array:
        """Draws pooled across chains: all summarized parameters (columns in the order of ``summary()['names']``), or
        one parameter by name."""
        if name is not None:
            return self.samples[name].ravel()
        stacked = self._blocks()[1]
        return stacked.reshape(-1, stacked.shape[-1])

    def expand(self, chain: int, draw: int) -> types.SimpleNamespace:
        """Parameter matrices at a draw (sigma, pi, rho, beta, gamma), with joint draws of linear parameters."""
        values = self.sampler._expand(self.theta[chain, draw])
        values.beta = np.c_[self.beta[chain, draw]]
        values.gamma = np.c_[self.gamma[chain, draw]]
        return values

    def results_at(self, chain: int, draw: int, linear: str = 'joint', **solve_options: Any) -> ProblemResults:
        """:class:`ProblemResults` at a draw with all parameters fixed, for post-estimation (elasticities, markups,
        costs, counterfactuals). With ``linear='joint'``, concentrated-out parameters are set to their joint draws;
        with ``linear='concentrated'``, to their IV values given theta."""
        if linear not in {'joint', 'concentrated'}:
            raise ValueError("linear must be 'joint' or 'concentrated'.")
        sampler = self.sampler
        values = sampler._expand(self.theta[chain, draw])
        parameters = sampler._parameters
        beta = np.c_[self.beta[chain, draw]].copy()
        gamma = np.c_[self.gamma[chain, draw]].copy()
        if linear == 'concentrated':
            K1 = int(parameters.eliminated_beta_index.sum())
            beta[parameters.eliminated_beta_index] = self.linear_hat[chain, draw, :K1]
            gamma[parameters.eliminated_gamma_index] = self.linear_hat[chain, draw, K1:]
        fixed = {}
        for name, matrix in [('sigma', values.sigma), ('pi', values.pi), ('rho', values.rho), ('beta', beta),
                             ('gamma', gamma)]:
            if matrix.size > 0:
                fixed[name] = matrix
                fixed[f'{name}_bounds'] = (matrix, matrix)
        options_ = dict(sampler.solve_options)
        options_.update(solve_options)
        with _quiet():
            return sampler._solve_at_parameters(
                **fixed, delta=sampler.delta, method='1s', W=sampler.W, optimization=Optimization('return'),
                check_optimality='gradient', **options_
            )

    def thinned_indices(self, draws: int = 100) -> List[Tuple[int, int]]:
        """Evenly spaced (chain, draw) pairs from the pooled draws."""
        total = self.chains * self.draws
        flat_indices = np.unique(np.linspace(0, total - 1, min(draws, total)).round().astype(int))
        return [tuple(int(i) for i in np.unravel_index(f, (self.chains, self.draws))) for f in flat_indices]

    def compute(
            self, function: Callable[[ProblemResults], Any], draws: int = 100, linear: str = 'joint',
            progress: bool = False, processes: int = 1, **solve_options: Any) -> Array:
        """Evaluate ``function(results)`` at an evenly thinned subset of draws, e.g., mean own elasticities::

            values = posterior.compute(lambda r: r.extract_diagonal_means(r.compute_elasticities()), draws=200)

        Returns an array of shape (draws, ...). Summarize it with :func:`summarize_draws`. With ``processes > 1``, draws
        are split across spawned worker processes (each receives the posterior once); ``function`` must then be
        picklable (a module-level function or class instance, not a lambda), and scripts need an
        ``if __name__ == '__main__':`` guard.
        """
        values = []
        indices = self.thinned_indices(draws)
        start = time.time()
        if processes > 1:
            try:
                pickle.dumps(function)
            except Exception as exception:
                raise ValueError(
                    f"processes > 1 requires a picklable function (e.g., module-level, not a lambda): {exception}"
                ) from exception
            state = {'posterior': self, 'function': function, 'linear': linear, 'solve_options': solve_options}
            with _single_threaded_children(), _worker_pool(min(processes, len(indices)), state) as executor:
                chunksize = max(1, len(indices) // (4 * processes))
                return np.stack(list(executor.map(_compute_worker, indices, chunksize=chunksize)))
        for k, (chain, draw) in enumerate(indices):
            values.append(np.asarray(function(self.results_at(chain, draw, linear, **solve_options))))
            if progress and (k + 1) % max(1, len(indices) // 4) == 0:
                print(f"  {k + 1}/{len(indices)} draws ({time.time() - start:.0f} s)", flush=True)
        return np.stack(values)


def summarize_draws(values: Any, level: float = 0.95, axis: int = 0) -> Dict[str, Array]:
    """Mean, median, sd, and equal-tailed credible interval of draws along ``axis``."""
    values = np.asarray(values, np.float64)
    tails = [(1 - level) / 2, (1 + level) / 2]
    quantiles = np.quantile(values, tails, axis=axis)
    return {
        'mean': values.mean(axis=axis), 'median': np.median(values, axis=axis), 'sd': values.std(axis=axis, ddof=1),
        'lower': quantiles[0], 'upper': quantiles[1],
    }
