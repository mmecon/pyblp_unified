"""Bayesian learning about the transition law of an inclusive value."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit


@dataclass(frozen=True)
class BayesianBeliefs:
    """A prior over two persistent Gaussian AR(1) laws for a consumer's inclusive value.

    Each row of `regimes` gives (intercept, slope, innovation SD). The unknown regime stays fixed
    within a panel. `prior` is the probability of the second regime conditional on the initial
    inclusive value. Each subsequent transition is one observation. The Bellman state includes
    both the current inclusive value and the posterior probability. `belief_points` sets the number
    of posterior grid points. Optional `value_bounds` set the inclusive-value grid in utility units.
    """

    regimes: tuple
    prior: float = 0.5
    belief_points: int = 11
    value_bounds: tuple | None = None

    def __post_init__(self):
        laws = np.asarray(self.regimes, dtype=float)
        if laws.shape != (2, 3) or not np.isfinite(laws).all():
            raise ValueError("regimes must specify two finite (intercept, slope, innovation SD) triples.")
        if np.any(np.abs(laws[:, 1]) >= 1) or np.any(laws[:, 2] <= 0):
            raise ValueError("Each regime requires a stationary slope and positive innovation SD.")
        prior = np.asarray(self.prior)
        if prior.ndim != 0 or prior.dtype.kind not in 'buif' or not 0 <= float(prior) <= 1:
            raise ValueError("prior must be a finite scalar probability.")
        if not isinstance(self.belief_points, (int, np.integer)) or self.belief_points < 2:
            raise ValueError("belief_points must be an integer of at least two.")
        object.__setattr__(self, 'prior', float(prior))
        object.__setattr__(self, 'belief_points', int(self.belief_points))
        object.__setattr__(self, 'regimes', tuple(tuple(row) for row in laws))
        if self.value_bounds is not None:
            bounds = np.asarray(self.value_bounds, dtype=float)
            if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
                raise ValueError("value_bounds must contain two increasing finite grid endpoints.")
            object.__setattr__(self, 'value_bounds', tuple(bounds))

    def _log_ratio(self, previous, current):
        """Conditional Gaussian log likelihood ratio of the second law to the first."""
        (a0, b0, s0), (a1, b1, s1) = self.regimes
        e0 = (current - a0 - b0 * previous) / s0
        e1 = (current - a1 - b1 * previous) / s1
        return np.log(s0 / s1) + 0.5 * (e0 - e1) * (e0 + e1)

    def _log_odds(self, path):
        odds = np.full(path.shape, logit(self.prior))
        if 0 < self.prior < 1:
            odds[1:] += np.cumsum(self._log_ratio(path[:-1], path[1:]), axis=0)
        return odds

    def filter(self, inclusive_values):
        """Posterior probability of regime two after each observation along the first (time) axis."""
        path = np.asarray(inclusive_values, dtype=float)
        if path.ndim not in (1, 2) or not len(path) or not np.isfinite(path).all():
            raise ValueError("inclusive_values must be a finite nonempty time series or time-by-type matrix.")
        return expit(self._log_odds(path))
