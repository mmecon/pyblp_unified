r"""Full-likelihood Bayesian BLP (Jiang, Manchanda and Rossi, 2009), with a Bertrand-Nash supply side when the problem
has one (in the spirit of Yang, Chen and Allenby, 2003).

Model
-----
Demand is pyBLP's: mean utilities :math:`\delta_t(s_t, p_t; \theta_2)` invert observed shares, and

.. math:: \delta_{jt} = x_{1jt}'\beta + \alpha_d + \xi_{jt}.

With a supply side (the problem has ``X3``), marginal costs are recovered from the Bertrand-Nash first-order conditions,
:math:`c_t = p_t - \eta_t(p_t, s_t; \theta)`, and

.. math:: f(c_{jt}) = x_{3jt}'\gamma + \alpha^s_d + \omega_{jt},

with :math:`f` the identity or the log (``costs_type``). Without a supply side, prices follow the reduced-form price
equation of Jiang et al., :math:`g(p_{jt}) = z_{jt}'\pi_p + \alpha^p_d + \nu_{jt}`, with :math:`z = ZD` (the
exogenous characteristics and excluded demand instruments) and :math:`g` the log (default) or the identity. The two
errors are jointly normal, :math:`(\xi_{jt}, e_{jt}) \sim N(0, \Sigma)` i.i.d. across products, where :math:`e` is
:math:`\omega` or :math:`\nu`.

Likelihood
----------
The density of the observed shares and prices follows from the change of variables :math:`(s_t, p_t) \to (\xi_t,
e_t)` market by market:

.. math:: \log L = \sum_{jt} \log \phi_\Sigma(\xi_{jt}, e_{jt}) + \sum_t \log |\det J_t|.

The Jacobian is block triangular in the demand-only case: :math:`|\det J_t| = |\det \partial s_t / \partial
\delta_t|^{-1} \prod_j g'(p_{jt})`. With a supply side,

.. math:: |\det J_t| = |\det \partial s_t / \partial \delta_t|^{-1} \,
                       |\det (I - \partial \eta_t / \partial p_t |_{\xi})| \, \prod_j f'(c_{jt}),

where the second factor is the Schur complement :math:`\partial \omega_t / \partial p_t` holding :math:`\xi_t` fixed
(the inverse of the passthrough matrix). It is computed in :math:`O(I J^2)` per market from the agent-level choice
probabilities (pyBLP's share Hessian, which is :math:`O(I J^3)`, is only used with nesting). Draws at which implied
costs fall outside ``costs_bounds`` (or are nonpositive with log costs) have zero density.

Fixed effects
-------------
Absorbed fixed effects get flat priors and are integrated out analytically. With the same fixed effects in both
equations (required), this is the same as working with FE-demeaned data in both equations and using
:math:`n = N - \text{rank}(D)` observations for :math:`\Sigma`: the marginal likelihood has
:math:`|\Sigma|^{-(N - r)/2}`.

Sampler
-------
Metropolis-within-Gibbs. Each iteration has three steps:

1. :math:`\theta \mid \Sigma`: adaptive random-walk Metropolis, with the conjugate linear parameters :math:`b = (\beta,
   \gamma)` or :math:`(\beta, \pi_p)` integrated out analytically (a GLS marginal). :math:`\theta` is everything pyBLP
   optimizes over: ``sigma``, ``pi``, ``rho``, and the ``beta``/``gamma`` given starting values (with a supply side,
   pyBLP requires that for coefficients on prices).
2. :math:`b \mid \theta, \Sigma`: normal.
3. :math:`\Sigma \mid \theta, b`: inverse Wishart.

By default (``rescale_covariance=True``) step 1 holds fixed :math:`\Psi = L(\theta)^{-1} \Sigma L(\theta)^{-\prime}`
instead of :math:`\Sigma`, where :math:`L(\theta)` is the Cholesky factor of the equation-by-equation OLS residual
covariance at :math:`\theta`. The Jacobian :math:`|\det L(\theta)|^{3}` of this change of variables is part of the
target. Moving :math:`\theta` then rescales the error covariance with it, which removes most of the dependence between
:math:`\theta` and :math:`\Sigma` that otherwise slows a Gibbs sampler down. Each contraction starts from the delta of
the chain's current state.
"""

import time
import types
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import scipy.linalg
import scipy.stats

from . import exceptions, options
from .bayes import Flat, Normal, Prior, QuasiBayesResults, _Sampler, _adaptive_metropolis, _format_table, _format_value
from .bayes_batched import BatchedSupply, build_templates, make_batched
from .configurations.iteration import Iteration
from .economies.problem import Problem
from .markets.problem_market import ProblemMarket
from .markets.dynamic_likelihood import invert_panels
from .results.problem_results import ProblemResults
from .utilities.basics import Array


__all__ = ['BayesianBLP', 'BayesianBLPResults']


# ----------------------------------------------------------------------------------------------------------------------
# market-level pieces of the likelihood
# ----------------------------------------------------------------------------------------------------------------------

def _markups_and_log_jacobian(market: ProblemMarket, probabilities: Array, conditionals: Optional[Array]) -> Tuple[
        Array, float]:
    r"""Bertrand-Nash markups :math:`\eta = \Delta^{-1} s` and :math:`\log |\det(I - \partial \eta / \partial p)|` at
    fixed :math:`\xi`.

    With :math:`\Delta_{kl} = -O_{kl} \partial s_l / \partial p_k`, :math:`I - \partial \eta / \partial p = I +
    \Delta^{-1}(M - \partial s / \partial p)`, where column :math:`j` of :math:`M` is :math:`(\partial \Delta / \partial
    p_j) \eta`. Without nesting, :math:`M` has a closed form in the agent-level probabilities :math:`s_{ij}`, utility
    derivatives :math:`a_{ij} = \partial u_{ij} / \partial p_j` and :math:`b_{ij} = \partial^2 u_{ij} / \partial
    p_j^2`, and :math:`A_{ik} = \sum_l O_{kl} \eta_l s_{il}`:

    .. math:: M_{kj} = \sum_i w_i a_{ik} s_{ik} a_{ij} s_{ij} (O_{kj} \eta_j + O_{kk} \eta_k - 2 A_{ik})
              - 1\{k = j\} \sum_i w_i s_{ik} (O_{kk} \eta_k - A_{ik}) (a_{ik}^2 + b_{ik}).
    """
    ownership = market.get_ownership_matrix()
    a = market.compute_utility_derivatives('prices')
    b = market.compute_utility_derivatives('prices', order=2)
    jacobian = market.compute_shares_by_variable_jacobian(a, probabilities, conditionals)  # [j, k] = ds_j / dp_k
    capital_delta = -ownership * jacobian.T
    eta = np.linalg.solve(capital_delta, market.products.shares)
    if market.H == 0:
        weights = market.agent_weights.ravel()
        u = a * probabilities
        weighted_u = u * weights
        own_eta = np.diag(ownership)[:, None] * eta
        A = (ownership * eta.T) @ probabilities
        M = (u @ weighted_u.T) * ownership * eta.T
        M += (u * (own_eta - 2 * A)) @ weighted_u.T
        M[np.diag_indices(market.J)] -= (probabilities * (own_eta - A) * (a ** 2 + b)) @ weights
    else:
        hessian = market.compute_shares_by_variable_hessian(a, b, probabilities, conditionals)
        derivatives = -ownership[..., None] * hessian.swapaxes(0, 1)
        M = np.einsum('klj,l->kj', derivatives, eta.ravel())
    sign1, logdet1 = np.linalg.slogdet(capital_delta + M - jacobian)
    sign2, logdet2 = np.linalg.slogdet(capital_delta)
    if sign1 == 0 or sign2 == 0:
        return eta, -np.inf
    return eta, float(logdet1 - logdet2)


def _log_det_shares_by_delta(market: ProblemMarket, probabilities: Array, conditionals: Optional[Array]) -> Tuple[
        float, float]:
    r"""Sign and log determinant of :math:`\partial s / \partial \delta = \text{diag}(s) - P W P'`. Without nesting
    and with fewer agents than products (and nonnegative weights), Sylvester's determinant identity gives it from an
    :math:`I \times I` matrix, :math:`\sum_j \log s_j + \log\det(I - W^{1/2} P' \text{diag}(s)^{-1} P W^{1/2})`,
    which costs :math:`O(J I^2 + I^3)` instead of :math:`O(J^3)`."""
    weights = market.agent_weights
    if market.H == 0 and market.epsilon_scale == 1 and market.I < market.J and (weights >= 0).all():
        shares = market.products.shares
        scaled = probabilities * np.sqrt(weights).T
        sign, logdet = np.linalg.slogdet(np.eye(market.I) - scaled.T @ (scaled / shares))
        return float(sign), float(logdet + np.log(shares).sum())
    sign, logdet = np.linalg.slogdet(market.compute_shares_by_xi_jacobian(probabilities, conditionals))
    return float(sign), float(logdet)


def _same_partitions(a: Array, b: Array) -> bool:
    """Whether two sets of ID columns define the same fixed effects (the same partitions, up to labels and order)."""
    if a.shape != b.shape:
        return False

    def codes(column: Array) -> Array:
        return np.unique(column.astype(str), return_inverse=True)[1].ravel()

    def same(x: Array, y: Array) -> bool:
        return np.unique(np.c_[x, y], axis=0).shape[0] == x.max() + 1 == y.max() + 1

    left = [codes(a[:, k]) for k in range(a.shape[1])]
    right = [codes(b[:, k]) for k in range(b.shape[1])]
    return all(any(same(x, y) for y in right) for x in left)


def _two_way_reference_levels(first: Array, second: Array) -> Array:
    """Drop one level of the second effect per connected component of the dummy design."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    levels = int(first.max()) + 1
    total = levels + int(second.max()) + 1
    graph = coo_matrix((np.ones(first.size, bool), (first, levels + second)), shape=(total, total))
    _, component = connected_components(graph, directed=False)
    return np.unique(component[levels:], return_index=True)[1]


def _fixed_effect_rank(ids: Array) -> int:
    """Rank of the full fixed-effect design, including levels represented by singleton observations."""
    if ids.shape[1] == 1:
        return np.unique(ids[:, 0]).size
    if ids.shape[1] == 2:
        first, second = [np.unique(column, return_inverse=True)[1].ravel() for column in ids.T]
        return int(first.max() + second.max() + 2 - _two_way_reference_levels(first, second).size)
    import pyhdfe
    design = pyhdfe.create(ids, drop_singletons=False, compute_degrees=True)
    return int(design.degrees + design.singletons)


def _inverse_2x2(matrix: Array) -> Tuple[Array, float]:
    """Inverse and log determinant of a symmetric 2 x 2 matrix."""
    determinant = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] ** 2
    if not determinant > 0:
        return np.full((2, 2), np.nan), -np.inf
    inverse = np.array([[matrix[1, 1], -matrix[0, 1]], [-matrix[0, 1], matrix[0, 0]]]) / determinant
    return inverse, float(np.log(determinant))


def _cholesky_2x2(matrix: Array) -> Optional[Array]:
    """Lower Cholesky factor of a 2 x 2 symmetric positive-definite matrix."""
    a00 = matrix[0, 0]
    if not a00 > 0:
        return None
    l00 = np.sqrt(a00)
    l10 = matrix[1, 0] / l00
    d11 = matrix[1, 1] - l10 * l10
    if not d11 > 0:
        return None
    return np.array([[l00, 0.0], [l10, np.sqrt(d11)]])


def _invwishart_2x2(df: float, scale: Array, rng: np.random.Generator) -> Array:
    """Exact draw from inverse-Wishart(df, scale) for a 2 x 2 SPD scale matrix via Bartlett decomposition."""
    s00, s01, s11 = float(scale[0, 0]), float(scale[0, 1]), float(scale[1, 1])
    det = s00 * s11 - s01 * s01
    l00 = np.sqrt(s11 / det)
    l10 = (-s01 / det) / l00
    l11 = np.sqrt(s00 / det - l10 * l10)
    a00 = np.sqrt(rng.chisquare(df))
    a11 = np.sqrt(rng.chisquare(df - 1.0))
    a10 = rng.standard_normal()
    b00 = l00 * a00
    b10 = l10 * a00 + l11 * a10
    b11 = l11 * a11
    i00 = 1.0 / b00
    i10 = -b10 / (b00 * b11)
    i11 = 1.0 / b11
    return np.array([[i00 * i00 + i10 * i10, i10 * i11], [i10 * i11, i11 * i11]])


def _covariance_summary(matrix: Array) -> Array:
    """(sd 1, sd 2, correlation) of a 2 x 2 covariance matrix."""
    sd = np.sqrt(np.diag(matrix))
    return np.array([sd[0], sd[1], matrix[0, 1] / (sd[0] * sd[1])])


# ----------------------------------------------------------------------------------------------------------------------
# estimator
# ----------------------------------------------------------------------------------------------------------------------

class BayesianBLP(_Sampler):
    r"""Full-likelihood Bayesian BLP estimator (Jiang, Manchanda and Rossi, 2009), with a Bertrand-Nash supply side if
    the problem has one.

    See the module docstring for the model, the likelihood, and the sampler.

    Parameters
    ----------
    problem : `Problem or ProblemResults`
        The :class:`Problem`, or :class:`ProblemResults` from GMM estimation of it. With results, the parameter
        configuration (fixed, unfixed, and concentrated-out elements), bounds, starting values, starting delta,
        ``shares_bounds``, and the initial proposal covariance (the GMM covariance of theta) default to the ones in the
        results. If the problem has a supply side (``X3``), it is the structural cost equation. Otherwise, the
        reduced-form price equation ``price_equation(prices) = ZD pi_p + nu`` is used.
    results : `ProblemResults, optional`
        Results to take the defaults from (if ``problem`` is a :class:`Problem`).
    priors : `dict, optional`
        Univariate priors keyed by parameter name, as in :class:`QuasiBayes`. Keys may also name conjugate linear
        parameters (``linear_names``, e.g., ``'beta[x]'``), which take :class:`Normal` or :class:`Flat` priors (the
        default).
    log_prior : `callable, optional`
        Additional joint log prior on theta, as in :class:`QuasiBayes`.
    sigma, pi, rho, beta, gamma, sigma_bounds, pi_bounds, rho_bounds, beta_bounds, gamma_bounds
        Parameter configuration and bounds, as in :class:`QuasiBayes`.
    covariance_prior : `tuple, optional`
        Inverse-Wishart prior ``(df, scale)`` on the 2 x 2 error covariance. By default, ``df = 4`` and ``scale`` is the
        diagonal of the OLS residual covariance at the starting values, so that the prior mean is that diagonal (zero
        correlation) and the prior weighs as much as four observations.
    price_equation : `str, optional`
        Without a supply side, the transformation of prices in the price equation: ``'log'`` (default) or
        ``'linear'``.
    rescale_covariance : `bool, optional`
        Move the error covariance with theta in the Metropolis step (see the module docstring). By default, ``True``.
    delta : `array-like, optional`
        Starting mean utilities. By default, ``results.delta`` or the logit delta.
    restrict_sigma_signs : `bool, optional`
        As in :class:`QuasiBayes`. By default, ``True``.
    covariance : `array-like, optional`
        Initial proposal covariance of theta. By default, the GMM covariance of theta.
    iteration : `Iteration, optional`
        Contraction configuration. By default, ``Iteration('squarem', {'atol': 1e-14})``, as in :meth:`Problem.solve`.
    fp_type : `str, optional`
        Fixed point type, as in :meth:`Problem.solve`.
    shares_bounds : `tuple, optional`
        Bounds on simulated shares in the contraction, as in :meth:`Problem.solve`. By default, those of the results,
        else ``(1e-300, None)``.
    costs_bounds : `tuple, optional`
        Support of marginal costs: draws that imply costs outside these bounds have zero density (they are not
        clipped, since the likelihood is only defined for the costs the model implies). By default, no bounds (with
        log costs, costs must be positive).
    batched : `bool, optional`
        Solve the share contractions of all markets at once (:mod:`pyblp.bayes_batched`; equal to the market-by-market
        solutions up to rounding), and compute the demand-side log Jacobians for all markets together. ``None``
        (default) batches when it is supported and markets are not large, ``True`` whenever it is supported, ``False``
        never. See :class:`QuasiBayes`.

    """

    def __init__(
            self, problem: Union[Problem, ProblemResults], results: Optional[ProblemResults] = None,
            priors: Optional[Mapping[Union[str, int], Prior]] = None,
            log_prior: Optional[Callable[[Any], float]] = None, sigma: Optional[Any] = None,
            pi: Optional[Any] = None, rho: Optional[Any] = None, beta: Optional[Any] = None,
            gamma: Optional[Any] = None, sigma_bounds: Optional[Tuple[Any, Any]] = None,
            pi_bounds: Optional[Tuple[Any, Any]] = None, rho_bounds: Optional[Tuple[Any, Any]] = None,
            beta_bounds: Optional[Tuple[Any, Any]] = None, gamma_bounds: Optional[Tuple[Any, Any]] = None,
            covariance_prior: Optional[Tuple[float, Any]] = None, price_equation: str = 'log',
            rescale_covariance: bool = True, delta: Optional[Any] = None, restrict_sigma_signs: bool = True,
            covariance: Optional[Any] = None, iteration: Optional[Iteration] = None, fp_type: str = 'safe_linear',
            shares_bounds: Optional[Tuple[Any, Any]] = None, costs_bounds: Optional[Tuple[Any, Any]] = None,
            batched: Optional[bool] = None, increments: Optional[Any] = None,
            coefficients: Optional[Any] = None) -> None:
        problem, results = self._coerce(problem, results)
        self.supply = problem.K3 > 0
        self._validate_problem(problem)
        if price_equation not in {'log', 'linear'}:
            raise ValueError("price_equation must be 'log' or 'linear'.")
        self.price_equation = None if self.supply else price_equation
        self.rescale_covariance = bool(rescale_covariance)

        # parameter configuration, theta priors, starting values, and the initial proposal covariance
        linear_priors = self._configure(
            problem, results, priors, log_prior, {'sigma': sigma, 'pi': pi, 'rho': rho, 'beta': beta, 'gamma': gamma},
            {'sigma': sigma_bounds, 'pi': pi_bounds, 'rho': rho_bounds, 'beta': beta_bounds, 'gamma': gamma_bounds},
            restrict_sigma_signs, covariance, allow_linear_priors=True, increments=increments, coefficients=coefficients
        )
        parameters = self._parameters

        # contraction settings
        self._iteration = problem._coerce_optional_delta_iteration(iteration)
        problem._validate_fp_type(fp_type)
        self._fp_type = fp_type
        if shares_bounds is None:
            shares_bounds = results._shares_bounds if results is not None else (1e-300, None)
        self._shares_bounds = problem._coerce_optional_bounds(shares_bounds, 'shares_bounds')
        self._costs_bounds = problem._coerce_optional_bounds(costs_bounds, 'costs_bounds')
        self.solve_options = {
            'iteration': self._iteration, 'fp_type': fp_type, 'shares_bounds': shares_bounds,
            'costs_bounds': costs_bounds,
        }
        self.W = np.eye(problem.MD + problem.MS)  # only used to build ProblemResults at draws (results_at)

        # all markets' contractions at once (when supported and markets are not large), and markets built once
        sigma0, pi0, rho0, *_ = parameters.expand(self.start)
        self._batched, self.contraction = make_batched(
            problem, parameters, self._iteration, fp_type, self._shares_bounds, sigma0, pi0, rho0, batched
        )
        self._templates = {}
        if problem._dynamics is None:
            self._templates = self._batched.markets if self._batched is not None else build_templates(
                problem, parameters, self.start
            )
        elif problem._dynamics.model == 'repurchase' and not np.isfinite(
            self._parameters.beta[problem._purchase_X1_index]
        ).all():
            raise ValueError("Specify beta for purchase-only X1 terms of a repurchase problem.")
        if delta is None:
            delta = results.delta if results is not None else problem._compute_logit_delta(
                parameters.expand(self.start)[2]
            )
        self.delta = np.c_[np.asarray(delta, np.float64)]

        # data: absorbed regressors of the conjugate linear parameters and of the theta-linear parameters
        N = problem.N
        self._absorb = problem._absorb_demand_ids
        self.fixed_effects_rank = _fixed_effect_rank(problem.products.demand_ids) if problem.ED > 0 else 0
        self.n_effective = N - self.fixed_effects_rank
        eliminated_beta = parameters.eliminated_beta_index.ravel()
        self._X_demand = np.asarray(problem.products.X1[:, eliminated_beta], np.float64)
        self._theta_beta_index = ~eliminated_beta
        self._X1_theta = (
            problem._compute_true_X1(index=self._theta_beta_index) if self._theta_beta_index.any() else None
        )
        self._X3_theta = None
        self._constant_log_jacobian = 0.0
        if self.supply:
            eliminated_gamma = parameters.eliminated_gamma_index.ravel()
            self._theta_gamma_index = ~eliminated_gamma
            self._X_second = np.asarray(problem.products.X3[:, eliminated_gamma], np.float64)
            if self._theta_gamma_index.any():
                self._X3_theta = problem._compute_true_X3(index=self._theta_gamma_index)
            self._y_second = None
            second_names = list(self.linear_names[int(eliminated_beta.sum()):])
            self.covariance_names = ['sd(xi)', 'sd(omega)', 'corr(xi, omega)']
        else:
            prices = problem.products.prices.astype(np.float64)
            if price_equation == 'log':
                if np.any(prices <= 0):
                    raise ValueError("price_equation='log' requires positive prices.")
                y_second = np.log(prices)
                self._constant_log_jacobian = -float(np.log(prices).sum())
            else:
                y_second = prices.copy()
            self._y_second = self._absorb_matrix(y_second).ravel()
            self._X_second = np.asarray(problem.products.ZD, np.float64)
            second_names = [f"price_eq[ZD{k}]" for k in range(self._X_second.shape[1])]
            self.covariance_names = ['sd(xi)', 'sd(price_eq)', 'corr(xi, price_eq)']
        self.second_names = second_names
        self.demand_linear_names = list(self.linear_names[:int(eliminated_beta.sum())])
        self.linear_names = self.demand_linear_names + (second_names if self.supply else [])
        self.all_linear_names = self.demand_linear_names + second_names
        for name, X in [('demand', self._X_demand), ('second-equation', self._X_second)]:
            if X.shape[1] > 0 and np.linalg.matrix_rank(X) < X.shape[1]:
                raise ValueError(f"The {name} regressors of the conjugate linear parameters are collinear.")
        Xd, Xs = self._X_demand, self._X_second
        self._K = (Xd.shape[1], Xs.shape[1])
        self._XdXd, self._XdXs, self._XsXs = Xd.T @ Xd, Xd.T @ Xs, Xs.T @ Xs
        self._XdXd_inv = np.linalg.inv(self._XdXd) if self._K[0] and np.linalg.cond(self._XdXd) < 1e8 else None
        self._XsXs_inv = np.linalg.inv(self._XsXs) if self._K[1] and np.linalg.cond(self._XsXs) < 1e8 else None
        self._XdXd_chol = scipy.linalg.cho_factor(self._XdXd, lower=True) if self._K[0] and self._XdXd_inv is None else None
        self._XsXs_chol = scipy.linalg.cho_factor(self._XsXs, lower=True) if self._K[1] and self._XsXs_inv is None else None
        self._batched_supply: Optional[BatchedSupply] = None

        # priors on the conjugate linear parameters
        K = sum(self._K)
        self.linear_priors: List[Prior] = [Flat() for _ in range(K)]
        for key, prior in linear_priors.items():
            if not isinstance(prior, (Flat, Normal)):
                raise TypeError(f"The prior for the conjugate linear parameter {key!r} must be Normal or Flat.")
            self.linear_priors[self.all_linear_names.index(key)] = prior
        precision = np.array([0.0 if isinstance(p, Flat) else 1 / p.sd ** 2 for p in self.linear_priors])
        means = np.array([0.0 if isinstance(p, Flat) else p.mean for p in self.linear_priors])
        self._prior_precision = np.diag(precision)
        self._prior_precision_mean = precision * means
        self._prior_quadratic = float(precision @ means ** 2)

        # evaluate at the start: checks the setup and gives the default covariance prior
        evaluation = self._evaluate_theta(self.start, self.delta)
        if evaluation is None:
            raise ValueError(
                "The likelihood cannot be evaluated at the starting values (the contraction failed, or implied costs "
                "are outside costs_bounds or nonpositive with log costs). Pass other starting values."
            )
        self.delta = evaluation['delta']
        if self.supply and self._batched is not None:
            self._batched_supply = BatchedSupply.create(
                self._batched, problem, parameters, self.start, self.delta, _markups_and_log_jacobian
            )
        start_covariance = self._ols_covariance(evaluation['stats'])
        if covariance_prior is None:
            covariance_prior = (4.0, np.diag(np.diag(start_covariance)))
            self._default_covariance_prior = True
        else:
            self._default_covariance_prior = False
        df, scale = covariance_prior
        self.covariance_prior = (float(df), np.asarray(scale, np.float64).reshape(2, 2))
        if self.covariance_prior[0] <= 1:
            raise ValueError("The inverse-Wishart degrees of freedom must exceed 1 (the dimension minus one).")
        self._start_covariance = start_covariance

        # GMM counterparts of the error covariance (from the results' structural errors)
        self._gmm_covariance_summary = None
        if results is not None:
            if self.supply:
                errors = np.c_[np.asarray(results.xi, np.float64), np.asarray(results.omega, np.float64)]
            else:
                second = self._y_second - self._X_second @ np.linalg.lstsq(self._X_second, self._y_second, rcond=None)[0]
                errors = np.c_[np.asarray(results.xi, np.float64).ravel(), second]
            self._gmm_covariance_summary = _covariance_summary(errors.T @ errors / self.n_effective)

    @classmethod
    def _validate_problem(cls, problem: Problem) -> None:
        """Raise for features the likelihood does not support."""
        if problem.G > 0 and any(len(problem._pricing_market_ids[g]) != 1 for g in problem.unique_pricing_ids):
            raise NotImplementedError(
                "Pricing groups that contain several markets need a variance-components model for xi (xi_jt = "
                "xi_jg + e_jt, with (xi_jg, omega_jg) jointly normal), which is not implemented. One market per "
                "pricing group (e.g., national markets) is supported."
            )
        if problem.K3 > 0:
            if problem.ED > 0 or problem.ES > 0:
                if not _same_partitions(problem.products.demand_ids, problem.products.supply_ids):
                    raise ValueError(
                        "With a supply side, demand and supply must absorb the same fixed effects: integrating them out "
                        "is exact only then, since xi and omega are correlated. Absorb the demand-side fixed effects "
                        "in the cost equation too (and vice versa)."
                    )
            if any(name in f.names for f in problem._X3_formulations for name in ['shares', 'prices']):
                raise NotImplementedError("X3 cannot contain shares or prices.")

    # --- likelihood pieces --------------------------------------------------------------------------------------------

    def _absorb_matrix(self, matrix: Array) -> Array:
        """Absorb the (common) fixed effects."""
        matrix = np.c_[np.asarray(matrix, np.float64)]
        if self._absorb is None:
            return matrix
        absorbed, errors = self._absorb(matrix)
        if errors:
            raise RuntimeError(f"Fixed effect absorption failed: {errors}.")
        return absorbed

    def _evaluate_theta(self, theta: Array, start_delta: Array) -> Optional[Dict[str, Any]]:
        """Solve the contractions (all markets at once if batched, else market by market), then compute the log
        Jacobian, implied costs, and the sufficient statistics of the two linear equations. Returns None if the density
        is zero (failed contraction, singular Jacobian, or costs outside their support)."""
        problem, parameters = self.problem, self._parameters
        sigma, pi, rho, _, beta, gamma = parameters.expand(theta)
        delta = np.empty((problem.N, 1), np.float64)
        tilde_costs = np.empty((problem.N, 1), np.float64) if self.supply else None
        log_jacobian = self._constant_log_jacobian
        lower, upper = self._costs_bounds
        try:
            with np.errstate(all='ignore'):
                # demand: delta and the log Jacobian of shares with respect to delta, for all markets at once or
                #   market by market
                market_probabilities: List[Tuple[Any, Array, Array, Optional[Array]]] = []
                batched = self._batched
                supply_done = False
                if problem._dynamics is not None:
                    inversion = invert_panels(problem, sigma, pi, beta, start_delta, self._iteration, self._shares_bounds)
                    if inversion is None:
                        return None
                    delta = inversion.delta
                    log_jacobian += inversion.demand_jacobian + inversion.supply_jacobian
                    if self.supply:
                        costs = inversion.costs
                        if np.any(costs < lower) or np.any(costs > upper):
                            return None
                        if problem.costs_type == 'log':
                            if np.any(costs <= 0):
                                return None
                            tilde_costs = np.log(costs)
                            log_jacobian -= float(tilde_costs.sum())
                        else:
                            tilde_costs = costs
                        supply_done = True
                elif batched is not None:
                    mu, coefficients = batched.compute_mu_and_coefficients(sigma, pi)
                    prepared = batched.prepare(mu)
                    solution = batched.solve(batched.stack(start_delta), prepared, (sigma, pi, rho))
                    if not (solution['handled'].all() and solution['converged'].all()):
                        return None
                    probabilities = batched.compute_probabilities(prepared, solution['delta'])
                    logdets = batched.log_det_shares_by_delta(probabilities)
                    if not np.isfinite(logdets).all():
                        return None
                    log_jacobian -= float(logdets.sum())
                    delta = batched.unstack(solution['delta'])
                    if not np.isfinite(delta).all():
                        return None
                    if self.supply:
                        batched_supply = self._batched_supply
                        if batched_supply is not None:
                            eta_stacked, supply_log_jacobian = batched_supply.evaluate(coefficients, beta, probabilities, pi)
                            if eta_stacked is not None and np.isfinite(supply_log_jacobian):
                                costs_stacked = batched_supply.prices - eta_stacked
                                valid_costs = costs_stacked[batched.product_mask]
                                if not np.isfinite(valid_costs).all():
                                    return None
                                if np.any(valid_costs < lower) or np.any(valid_costs > upper):
                                    return None
                                if problem.costs_type == 'log':
                                    if np.any(valid_costs <= 0):
                                        return None
                                    log_valid = np.log(valid_costs)
                                    log_jacobian -= float(log_valid.sum())
                                    tilde_costs = np.empty((problem.N, 1), np.float64)
                                    tilde_costs[batched.rows, 0] = log_valid
                                else:
                                    tilde_costs = np.empty((problem.N, 1), np.float64)
                                    tilde_costs[batched.rows, 0] = valid_costs
                                log_jacobian += supply_log_jacobian
                                supply_done = True
                        if not supply_done:
                            for k, t in enumerate(batched.market_ids):
                                Jt, It = int(batched.J[k]), int(batched.I[k])
                                market_probabilities.append(
                                    (t, problem._product_market_indices[t], probabilities[k, :Jt, :It], None)
                                )
                else:
                    for t in problem.unique_market_ids:
                        indices = problem._product_market_indices[t]
                        market = self._templates[t].reparameterize(parameters, sigma, pi, rho, beta)
                        delta_t, _, stats, errors = market.safely_compute_delta(
                            start_delta[indices], self._iteration, self._fp_type, self._shares_bounds
                        )
                        if errors or not stats.converged or not np.isfinite(delta_t).all():
                            return None
                        probabilities_t, conditionals_t = market.compute_probabilities(delta_t)
                        sign, logdet = _log_det_shares_by_delta(market, probabilities_t, conditionals_t)
                        if sign <= 0 or not np.isfinite(logdet):
                            return None
                        log_jacobian -= logdet
                        delta[indices] = delta_t
                        market_probabilities.append((t, indices, probabilities_t, conditionals_t))

                # supply: Bertrand-Nash markups, implied costs, and the log Jacobian of the markup equation
                for t, indices, probabilities_t, conditionals_t in (
                    market_probabilities if (self.supply and not supply_done) else []
                ):
                    market = self._templates[t].reparameterize(parameters, sigma, pi, rho, beta)
                    eta, supply_log_jacobian = _markups_and_log_jacobian(market, probabilities_t, conditionals_t)
                    costs = market.products.prices - eta
                    if not np.isfinite(supply_log_jacobian) or not np.isfinite(costs).all():
                        return None
                    if np.any(costs < lower) or np.any(costs > upper):
                        return None
                    if problem.costs_type == 'log':
                        if np.any(costs <= 0):
                            return None
                        tilde_costs[indices] = np.log(costs)
                        log_jacobian -= float(np.log(costs).sum())
                    else:
                        tilde_costs[indices] = costs
                    log_jacobian += supply_log_jacobian
        except (np.linalg.LinAlgError, FloatingPointError, ValueError, ZeroDivisionError,
                exceptions.DeltaConvergenceError, exceptions.BellmanConvergenceError, exceptions.DynamicPriceDerivativesError):
            return None
        if not np.isfinite(log_jacobian):
            return None

        # responses of the two linear equations (theta-linear parameters moved to the left, fixed effects absorbed)
        y1 = delta.copy()
        if self._X1_theta is not None:
            y1 -= self._X1_theta @ np.c_[beta[self._theta_beta_index.reshape(beta.shape)]]
        y1 = self._absorb_matrix(y1).ravel()
        if self.supply:
            y2 = tilde_costs.copy()
            if self._X3_theta is not None:
                y2 -= self._X3_theta @ np.c_[gamma[self._theta_gamma_index.reshape(gamma.shape)]]
            y2 = self._absorb_matrix(y2).ravel()
        else:
            y2 = self._y_second
        if not (np.isfinite(y1).all() and np.isfinite(y2).all()):
            return None
        Xd, Xs = self._X_demand, self._X_second
        stats = {
            'Xd_y1': Xd.T @ y1, 'Xd_y2': Xd.T @ y2, 'Xs_y1': Xs.T @ y1, 'Xs_y2': Xs.T @ y2,
            'y11': float(y1 @ y1), 'y12': float(y1 @ y2), 'y22': float(y2 @ y2),
        }
        return {'delta': delta, 'log_jacobian': float(log_jacobian), 'stats': stats}

    def _ols_coefficients(self, stats: Dict[str, Any]) -> Tuple[Array, Array]:
        """Equation-by-equation OLS coefficients."""
        Kd, Ks = self._K
        if Kd:
            beta = (
                self._XdXd_inv @ stats['Xd_y1'] if self._XdXd_inv is not None
                else scipy.linalg.cho_solve(self._XdXd_chol, stats['Xd_y1'], check_finite=False)
            )
        else:
            beta = np.zeros(0)
        if Ks:
            gamma = (
                self._XsXs_inv @ stats['Xs_y2'] if self._XsXs_inv is not None
                else scipy.linalg.cho_solve(self._XsXs_chol, stats['Xs_y2'], check_finite=False)
            )
        else:
            gamma = np.zeros(0)
        return beta, gamma

    def _residual_crossproducts(self, stats: Dict[str, Any], beta: Array, gamma: Array) -> Array:
        """E'E of the (absorbed) residuals at linear coefficients (beta, gamma)."""
        e11 = stats['y11'] - 2 * beta @ stats['Xd_y1'] + beta @ self._XdXd @ beta
        e22 = stats['y22'] - 2 * gamma @ stats['Xs_y2'] + gamma @ self._XsXs @ gamma
        e12 = stats['y12'] - beta @ stats['Xd_y2'] - gamma @ stats['Xs_y1'] + beta @ self._XdXs @ gamma
        return np.array([[e11, e12], [e12, e22]])

    def _ols_covariance(self, stats: Dict[str, Any]) -> Array:
        """Residual covariance from equation-by-equation OLS."""
        return self._residual_crossproducts(stats, *self._ols_coefficients(stats)) / self.n_effective

    def _collapsed(self, stats: Dict[str, Any], covariance: Array) -> Optional[Dict[str, Any]]:
        """Log likelihood of the two linear equations given Sigma with the conjugate linear parameters integrated out
        (up to a constant), and their conditional mean and precision factor."""
        inverse, logdet = _inverse_2x2(covariance)
        if not np.isfinite(logdet):
            return None
        p11, p12, p22 = inverse[0, 0], inverse[0, 1], inverse[1, 1]
        Kd, Ks = self._K
        quadratic = p11 * stats['y11'] + 2 * p12 * stats['y12'] + p22 * stats['y22'] + self._prior_quadratic
        value = -0.5 * self.n_effective * logdet
        if Kd + Ks == 0:
            return {'log_likelihood': value - 0.5 * quadratic, 'mean': np.zeros(0), 'factor': np.zeros((0, 0))}
        precision = np.empty((Kd + Ks, Kd + Ks))
        precision[:Kd, :Kd] = p11 * self._XdXd
        precision[:Kd, Kd:] = p12 * self._XdXs
        precision[Kd:, :Kd] = precision[:Kd, Kd:].T
        precision[Kd:, Kd:] = p22 * self._XsXs
        precision += self._prior_precision
        rhs = np.empty(Kd + Ks)
        rhs[:Kd] = p11 * stats['Xd_y1'] + p12 * stats['Xd_y2']
        rhs[Kd:] = p12 * stats['Xs_y1'] + p22 * stats['Xs_y2']
        rhs += self._prior_precision_mean
        try:
            factor = np.linalg.cholesky(precision)
        except np.linalg.LinAlgError:
            return None
        mean = scipy.linalg.cho_solve((factor, True), rhs, check_finite=False)
        value -= 0.5 * (quadratic - rhs @ mean) + np.log(np.diag(factor)).sum()
        return {'log_likelihood': float(value), 'mean': mean, 'factor': factor}

    def _log_inverse_wishart(self, covariance: Array) -> float:
        """Log density of the inverse-Wishart prior on Sigma, up to a constant."""
        df, scale = self.covariance_prior
        inverse, logdet = _inverse_2x2(covariance)
        if not np.isfinite(logdet):
            return -np.inf
        return float(-0.5 * (df + 3) * logdet - 0.5 * np.trace(scale @ inverse))

    def _theta_log_target(
            self, prior: float, evaluation: Dict[str, Any], state: types.SimpleNamespace,
            ols_factor: Optional[Array] = None) -> Tuple[float, Optional[Array], Optional[Dict]]:
        """Log density of theta given Psi (rescaled) or Sigma, with the linear parameters integrated out."""
        stats = evaluation['stats']
        if self.rescale_covariance:
            factor = _cholesky_2x2(self._ols_covariance(stats)) if ols_factor is None else ols_factor
            if factor is None:
                return -np.inf, None, None
            covariance = factor @ state.psi @ factor.T
        else:
            factor = None
            covariance = state.covariance
        collapsed = self._collapsed(stats, covariance)
        if collapsed is None:
            return -np.inf, None, None
        value = prior + evaluation['log_jacobian'] + collapsed['log_likelihood']
        if self.rescale_covariance:
            value += self._log_inverse_wishart(covariance) + 3.0 * (np.log(factor[0, 0]) + np.log(factor[1, 1]))
        return float(value), covariance, collapsed

    def evaluate(self, thetas: Any) -> Dict[str, Array]:
        """Profile log likelihood at each row of ``thetas`` (e.g., a grid over a ridge), maximized over the linear
        parameters and Sigma by iterated feasible GLS, together with the log Jacobian and the maximizing Sigma.
        Rows at which the density is zero get ``-inf``."""
        thetas = np.atleast_2d(np.asarray(thetas, np.float64))
        if thetas.shape[1] != self.start.size:
            raise ValueError(f"thetas must have {self.start.size} columns: {self.names}.")
        output: Dict[str, List] = {'log_likelihood': [], 'log_jacobian': [], 'covariance': [], 'linear': []}
        delta = self.delta
        for theta in thetas:
            evaluation = None
            if self._in_support(theta):
                evaluation = self._evaluate_theta(theta, delta)
            if evaluation is None:
                output['log_likelihood'].append(-np.inf)
                output['log_jacobian'].append(np.nan)
                output['covariance'].append(np.full(3, np.nan))
                output['linear'].append(np.full(sum(self._K), np.nan))
                continue
            delta = evaluation['delta']
            log_likelihood, covariance, linear = self._profile(evaluation)
            output['log_likelihood'].append(log_likelihood)
            output['log_jacobian'].append(evaluation['log_jacobian'])
            output['covariance'].append(_covariance_summary(covariance))
            output['linear'].append(linear)
        return {k: np.array(v) for k, v in output.items()}

    def _profile(self, evaluation: Dict[str, Any], iterations: int = 100) -> Tuple[float, Array, Array]:
        """Maximize the likelihood over the linear parameters and Sigma given theta (iterated feasible GLS)."""
        stats = evaluation['stats']
        Kd = self._K[0]
        covariance = self._ols_covariance(stats)
        linear = np.r_[self._ols_coefficients(stats)]
        for _ in range(iterations):
            collapsed = self._collapsed_flat(stats, covariance)
            linear = collapsed
            new = self._residual_crossproducts(stats, linear[:Kd], linear[Kd:]) / self.n_effective
            converged = np.allclose(new, covariance, rtol=1e-12, atol=0)
            covariance = new
            if converged:
                break
        _, logdet = _inverse_2x2(covariance)
        value = evaluation['log_jacobian'] - 0.5 * self.n_effective * (logdet + 2 * np.log(2 * np.pi) + 2)
        return float(value), covariance, linear

    def _collapsed_flat(self, stats: Dict[str, Any], covariance: Array) -> Array:
        """GLS coefficients given Sigma (ignoring priors)."""
        inverse, _ = _inverse_2x2(covariance)
        p11, p12, p22 = inverse[0, 0], inverse[0, 1], inverse[1, 1]
        if sum(self._K) == 0:
            return np.zeros(0)
        precision = np.block([[p11 * self._XdXd, p12 * self._XdXs], [p12 * self._XdXs.T, p22 * self._XsXs]])
        rhs = np.r_[p11 * stats['Xd_y1'] + p12 * stats['Xd_y2'], p12 * stats['Xs_y1'] + p22 * stats['Xs_y2']]
        return scipy.linalg.solve(precision, rhs, assume_a='pos')

    # --- sampling -----------------------------------------------------------------------------------------------------

    def _run_chain(
            self, start: Array, seed: np.random.SeedSequence, warmup: int, draws: int, thin: int,
            target_acceptance: Optional[float], adapt_covariance: bool, delayed_acceptance: bool = False,
            report: Optional[Callable] = None) -> Dict:
        """Run one Metropolis-within-Gibbs chain."""
        rng = np.random.default_rng(seed)
        counts = {'evaluations': 0, 'failed': 0, 'prior_zero': 0}
        warm = types.SimpleNamespace(current=self.delta.copy(), candidate=None)
        state = types.SimpleNamespace(covariance=None, psi=np.eye(2))
        df, scale = self.covariance_prior
        Kd = self._K[0]
        output: Dict[str, Any] = {}

        def log_target(theta: Array) -> Tuple[float, Any]:
            prior = self.log_prior_density(theta)
            if not np.isfinite(prior):
                counts['prior_zero'] += 1
                return -np.inf, None
            counts['evaluations'] += 1
            evaluation = self._evaluate_theta(theta, warm.current)
            if evaluation is None:
                counts['failed'] += 1
                warm.candidate = None
                return -np.inf, None
            warm.candidate = evaluation['delta']
            ols_factor = _cholesky_2x2(self._ols_covariance(evaluation['stats'])) if self.rescale_covariance else None
            if self.rescale_covariance and ols_factor is None:
                counts['failed'] += 1
                return -np.inf, None
            value, _, collapsed = self._theta_log_target(prior, evaluation, state, ols_factor=ols_factor)
            if not np.isfinite(value):
                counts['failed'] += 1
                return -np.inf, None
            return value, {
                'prior': prior, 'log_jacobian': evaluation['log_jacobian'], 'stats': evaluation['stats'],
                'collapsed': collapsed, 'ols_factor': ols_factor,
            }

        def on_accept() -> None:
            if warm.candidate is not None:
                warm.current = warm.candidate

        def gibbs(theta: Array, extra: Dict) -> Tuple[float, Dict]:
            stats = extra['stats']
            collapsed = extra['collapsed']
            ols_factor = extra['ols_factor']

            # linear parameters given theta and Sigma, then Sigma given theta and the linear parameters
            linear = collapsed['mean'].copy()
            if linear.size > 0:
                linear += scipy.linalg.solve_triangular(
                    collapsed['factor'].T, rng.standard_normal(linear.size), lower=False, check_finite=False
                )
            crossproducts = self._residual_crossproducts(stats, linear[:Kd], linear[Kd:])
            covariance = _invwishart_2x2(df + self.n_effective, scale + crossproducts, rng)
            state.covariance = covariance
            if self.rescale_covariance:
                l00, l10, l11 = float(ols_factor[0, 0]), float(ols_factor[1, 0]), float(ols_factor[1, 1])
                factor_inverse = np.array([[1.0 / l00, 0.0], [-l10 / (l00 * l11), 1.0 / l11]])
                state.psi = factor_inverse @ covariance @ factor_inverse.T

            # the current theta's log density under the new conditioning, and what to keep
            evaluation = {'log_jacobian': extra['log_jacobian'], 'stats': stats}
            value, _, new_collapsed = self._theta_log_target(extra['prior'], evaluation, state, ols_factor=ols_factor)
            inverse, logdet = _inverse_2x2(covariance)
            log_likelihood = extra['log_jacobian'] - 0.5 * self.n_effective * (logdet + 2 * np.log(2 * np.pi)) - 0.5 * (
                inverse[0, 0] * crossproducts[0, 0] + 2.0 * inverse[0, 1] * crossproducts[0, 1]
                + inverse[1, 1] * crossproducts[1, 1]
            )
            log_prior_linear = -0.5 * (
                linear @ self._prior_precision @ linear - 2 * linear @ self._prior_precision_mean
            ) if linear.size else 0.0
            kept = {
                'prior': extra['prior'],
                'log_jacobian': extra['log_jacobian'],
                'stats': stats,
                'collapsed': new_collapsed,
                'ols_factor': ols_factor,
                'linear': linear,
                'linear_mean': collapsed['mean'],
                'covariance': covariance,
                'log_likelihood': float(log_likelihood),
                'log_posterior': float(
                    extra['prior'] + log_likelihood + log_prior_linear + self._log_inverse_wishart(covariance)
                ),
            }
            return value, kept

        # start: the covariance of the OLS residuals at the starting values
        chain_start = np.asarray(start, np.float64)
        evaluation = None
        if np.isfinite(self.log_prior_density(chain_start)):
            evaluation = self._evaluate_theta(chain_start, warm.current)
        if evaluation is None:
            output['note'] = "density zero at the dispersed start; started at the centre instead"
            chain_start = self.start.copy()
            evaluation = self._evaluate_theta(chain_start, warm.current)
        warm.current = evaluation['delta']
        state.covariance = self._ols_covariance(evaluation['stats'])
        output['start'] = chain_start
        output.update(_adaptive_metropolis(
            log_target, chain_start, self.lower, self.upper, self.covariance, rng, warmup, draws, thin,
            target_acceptance, adapt_covariance, report, on_accept, gibbs, delayed_acceptance=delayed_acceptance
        ))
        extra = output.pop('extra')
        output['linear'] = np.array([e['linear'] for e in extra]).reshape(draws, sum(self._K))
        output['linear_mean'] = np.array([e['linear_mean'] for e in extra]).reshape(draws, sum(self._K))
        output['covariance'] = np.array([e['covariance'] for e in extra]).reshape(draws, 2, 2)
        output['log_likelihood'] = np.array([e['log_likelihood'] for e in extra])
        output['log_posterior'] = np.array([e['log_posterior'] for e in extra])
        output.update(counts)
        return output

    def _make_results(
            self, outputs: List[Dict], warmup: int, thin: int, total_time: float,
            linear_seed: np.random.SeedSequence) -> 'BayesianBLPResults':
        """Structure the chains' output."""
        return BayesianBLPResults(self, outputs, warmup, thin, total_time)

    def __str__(self) -> str:
        rows = []
        for i, name in enumerate(self.names):
            gmm = _format_value(self.gmm_theta[i]) if self.gmm_theta is not None else ""
            se = _format_value(self.gmm_se[i]) if self.gmm_se is not None else ""
            rows.append([name, str(self.priors[i]), _format_value(self.lower[i]), _format_value(self.upper[i]),
                         _format_value(self.start[i]), gmm, se])
        table = _format_table(
            ["parameter", "prior", "lower", "upper", "start", "GMM", "SE"], rows, "Bayesian BLP setup (theta)"
        )
        problem = self.problem
        if self.supply:
            second = f"Bertrand-Nash supply, {problem.costs_type} costs on X3 ({self._K[1]} conjugate gamma)"
        else:
            second = f"price equation {self.price_equation}(prices) on ZD ({self._K[1]} columns)"
        fixed_effects = (
            f"fixed effects integrated out (rank {self.fixed_effects_rank}, n = {self.n_effective})"
            if self.fixed_effects_rank else f"no fixed effects (n = {self.n_effective})"
        )
        normal = [f"{n}: {p}" for n, p in zip(self.all_linear_names, self.linear_priors) if not isinstance(p, Flat)]
        df, scale = self.covariance_prior
        lines = [
            table,
            f"N = {problem.N}, T = {problem.T}; {second}; {fixed_effects}",
            f"conjugate linear parameters ({sum(self._K)}): {self.demand_linear_names or 'none'}"
            f"{' + ' + str(self._K[1]) + ' price-equation coefficients' if not self.supply else ''}; priors: "
            f"{', '.join(normal) if normal else 'flat'}",
            f"Sigma ~ inverse Wishart(df {df:g}, scale diag {np.diag(scale).round(4).tolist()}"
            f"{', default' if self._default_covariance_prior else ''}); start {self.covariance_names[0]} "
            f"{np.sqrt(self._start_covariance[0, 0]):.4g}, {self.covariance_names[1]} "
            f"{np.sqrt(self._start_covariance[1, 1]):.4g}; rescaled covariance moves: {self.rescale_covariance}",
            f"contractions: {self.contraction}"
            + ("; supply Jacobian: batched firm blocks" if self._batched_supply is not None else ""),
        ]
        if self.log_prior is not None:
            lines.append(f"joint log prior: {getattr(self.log_prior, '__name__', 'callable')}")
        return "\n".join(lines + self.notes)


# ----------------------------------------------------------------------------------------------------------------------
# results
# ----------------------------------------------------------------------------------------------------------------------

class BayesianBLPResults(QuasiBayesResults):
    """Draws from the Bayesian BLP posterior with summaries and diagnostics.

    Attributes are those of :class:`QuasiBayesResults`, with ``linear`` the Gibbs draws of the conjugate linear
    parameters (``beta`` and, with a supply side, ``gamma``) and ``linear_hat`` their conditional means given theta
    and Sigma. In addition:

    Attributes
    ----------
    covariance : `ndarray`
        Draws of the 2 x 2 error covariance, (chains, draws, 2, 2).
    covariance_names : `list`
        Names of the summarized covariance parameters (sds and correlation).
    price_equation : `ndarray`
        Without a supply side, draws of the price-equation coefficients on ZD, (chains, draws, MD).
    log_likelihood : `ndarray`
        Log likelihood (fixed effects integrated out) at each draw.
    """

    _title = "Bayesian BLP posterior"

    def __init__(
            self, sampler: BayesianBLP, outputs: List[Dict], warmup: int, thin: int, total_time: float) -> None:
        self.sampler = sampler
        self.names = list(sampler.names)
        self.linear_names = list(sampler.linear_names)
        self.covariance_names = list(sampler.covariance_names)
        self.warmup = warmup
        self.thin = thin
        self.total_time = total_time
        self.theta = np.stack([o['theta'] for o in outputs])
        self.log_posterior = np.stack([o['log_posterior'] for o in outputs])
        self.log_likelihood = np.stack([o['log_likelihood'] for o in outputs])
        self.objective = np.full(self.log_likelihood.shape, np.nan)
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

        # linear parameters: the demand part, then gamma (supply) or the price equation (demand only)
        linear = np.stack([o['linear'] for o in outputs])
        linear_mean = np.stack([o['linear_mean'] for o in outputs])
        Kd, Ks = sampler._K
        K = Kd + (Ks if sampler.supply else 0)
        self.linear = linear[..., :K]
        self.linear_hat = linear_mean[..., :K]
        self.price_equation = linear[..., Kd:] if not sampler.supply else np.zeros(linear.shape[:2] + (0,))
        self.covariance = np.stack([o['covariance'] for o in outputs])
        sd = np.sqrt(np.stack([self.covariance[..., 0, 0], self.covariance[..., 1, 1]], axis=-1))
        self._covariance_draws = np.concatenate(
            [sd, (self.covariance[..., 0, 1] / (sd[..., 0] * sd[..., 1]))[..., None]], axis=-1
        )

        # full beta and gamma at each draw (theta elements from theta, conjugate ones from the Gibbs draws)
        parameters = sampler._parameters
        problem = sampler.problem
        self.beta = np.empty((self.chains, self.draws, problem.K1))
        self.gamma = np.empty((self.chains, self.draws, problem.K3))
        eliminated_beta = parameters.eliminated_beta_index.ravel()
        eliminated_gamma = parameters.eliminated_gamma_index.ravel()
        for c in range(self.chains):
            for d in range(self.draws):
                _, _, _, _, beta, gamma = parameters.expand(self.theta[c, d])
                self.beta[c, d] = beta.ravel()
                self.gamma[c, d] = gamma.ravel()
        self.beta[..., eliminated_beta] = self.linear[..., :Kd]
        if sampler.supply:
            self.gamma[..., eliminated_gamma] = self.linear[..., Kd:]

        self.samples = {n: self.theta[..., i] for i, n in enumerate(self.names)}
        self.samples.update({n: self.linear[..., i] for i, n in enumerate(self.linear_names)})
        self.samples.update({n: self._covariance_draws[..., i] for i, n in enumerate(self.covariance_names)})
        if not sampler.supply:
            self.samples.update({n: self.price_equation[..., i] for i, n in enumerate(sampler.second_names)})
        chain, draw = np.unravel_index(np.argmax(self.log_posterior), self.log_posterior.shape)
        self.map_theta = self.theta[chain, draw].copy()
        self.map_index = (int(chain), int(draw))
        self._summary_cache: Dict[float, Dict[str, Array]] = {}

    def _blocks(self) -> Tuple[List[str], Array, Array, Array]:
        """Theta, the conjugate linear parameters (not the price equation), and the error covariance."""
        names, stacked, gmm, se = super()._blocks()
        names = names + self.covariance_names
        stacked = np.concatenate([stacked, self._covariance_draws], axis=-1)
        covariance_gmm = self.sampler._gmm_covariance_summary
        gmm = np.r_[gmm, covariance_gmm if covariance_gmm is not None else np.full(3, np.nan)]
        se = np.r_[se, np.full(3, np.nan)]
        return names, stacked, gmm, se

    def _footer(self, summary: Dict[str, Array]) -> str:
        """Diagnostics below the summary table."""
        sampler = self.sampler
        footer = (
            f"acceptance {self.acceptance.min():.2f}-{self.acceptance.max():.2f}, failed evaluations "
            f"{self.failed.sum()} of {self.evaluations.sum()}, max R-hat {np.nanmax(summary['rhat']):.3f}, "
            f"min ESS {np.nanmin(summary['ess_bulk']):.0f}"
        )
        footer += (
            f"\nlinear parameters and Sigma: Gibbs draws (fixed effects integrated out, n = {sampler.n_effective}); "
            f"GMM column for Sigma: from GMM residuals"
        )
        if not sampler.supply:
            footer += f"; price equation on ZD ({self.price_equation.shape[-1]} coefficients) in .price_equation"
        return footer
