"""BLP-specific exceptions."""

import collections
from typing import Any, List, Sequence

from .utilities.basics import (
    Error,
    DerivedError,
    NumericalError,
    MultipleReversionError,
    InversionError,
    InversionReplacementError,
)


class MultipleErrors(Error):
    """Multiple errors that occurred around the same time."""

    _errors: List[Error]

    def __new__(cls, errors: Sequence[Error]) -> Any:
        """Defer to the class of a singular error."""
        if len(errors) == 1:
            return next(iter(errors))
        return super().__new__(cls)

    def __init__(self, errors: Sequence[Error]) -> None:
        """Store distinct errors."""
        self._errors = list(collections.OrderedDict.fromkeys(errors))

    def __str__(self) -> str:
        """Combine all the error messages."""
        return "\n".join(str(e) for e in self._errors)


class NonpositiveCostsError(Error):
    """Encountered nonpositive marginal costs in a log-linear specification.

    This problem can sometimes be mitigated by bounding costs from below, choosing more reasonable initial parameter
    values, setting more conservative parameter bounds, or using a linear costs specification.

    """


class NonpositiveSyntheticCostsError(Error):
    """Encountered nonpositive synthetic marginal costs in a log-linear specification.

    This problem can sometimes be mitigated by more reasonable initial parameter values or using a linear costs
    specification.

    """


class InvalidParameterCovariancesError(Error):
    """Failed to compute standard errors because of invalid estimated covariances of GMM parameters."""


class InvalidMomentCovariancesError(Error):
    """Failed to compute a weighting matrix because of invalid estimated covariances of GMM moments."""


class GenericNumericalError(NumericalError):
    """Encountered a numerical error."""


class DeltaNumericalError(NumericalError):
    r"""Encountered a numerical error when computing :math:`\delta`.

    This problem is often due to prior problems, overflow, or nonpositive shares, and can sometimes be mitigated by
    choosing smaller initial parameter values, setting more conservative bounds on parameters or shares, rescaling data,
    removing outliers, changing the floating point precision, or using different optimization, iteration, or integration
    configurations.

    """


class CostsNumericalError(NumericalError):
    """Encountered a numerical error when computing marginal costs.

    This problem is often due to prior problems or overflow and can sometimes be mitigated by choosing smaller initial
    parameter values, setting more conservative bounds, rescaling data, removing outliers, changing the floating point
    precision, or using different optimization or cost configurations.

    """


class MicroMomentsNumericalError(NumericalError):
    """Encountered a numerical error when computing micro moments.

    This problem is often due to prior problems, overflow, or nonpositive shares, and can sometimes be mitigated by
    choosing smaller initial parameter values, setting more conservative bounds, rescaling data, removing outliers,
    changing the floating point precision, or using different optimization, iteration, or integration configurations.

    """


class XiByThetaJacobianNumericalError(NumericalError):
    r"""Encountered a numerical error when computing the Jacobian (holding :math:`\beta` fixed) of :math:`\xi`
    (equivalently, of :math:`\delta`) with respect to :math:`\theta`.

    This problem is often due to prior problems, overflow, or nonpositive shares, and can sometimes be mitigated by
    choosing smaller initial parameter values, setting more conservative bounds, rescaling data, removing outliers,
    changing the floating point precision, or using different optimization, iteration, or integration configurations.

    """


class OmegaByThetaJacobianNumericalError(NumericalError):
    r"""Encountered a numerical error when computing the Jacobian (holding :math:`\gamma` fixed) of :math:`\omega`
    (equivalently, of transformed marginal costs) with respect to :math:`\theta`.

    This problem is often due to prior problems or overflow, and can sometimes be mitigated by choosing smaller initial
    parameter values, setting more conservative bounds, rescaling data, removing outliers, changing the floating point
    precision, or using different optimization or cost configurations.

    """


class MicroMomentsByThetaJacobianNumericalError(NumericalError):
    r"""Encountered a numerical error when computing the Jacobian of micro moments with respect to :math:`\theta`."""


class MicroMomentCovariancesNumericalError(NumericalError):
    """Encountered a numerical error when computing micro moment covariances."""


class SyntheticPricesNumericalError(NumericalError):
    """Encountered a numerical error when computing synthetic prices.

    This problem is often due to prior problems or overflow and can sometimes be mitigated by making sure that the
    specified parameters are reasonable. For example, the parameters on prices should generally imply a downward sloping
    demand curve.

    """


class SyntheticSharesNumericalError(NumericalError):
    """Encountered a numerical error when computing synthetic shares.

    This problem is often due to prior problems or overflow and can sometimes be mitigated by making sure that the
    specified parameters are reasonable. For example, the parameters on prices should generally imply a downward sloping
    demand curve.

    """


class SyntheticDeltaNumericalError(NumericalError):
    r"""Encountered a numerical error when computing the synthetic :math:`\delta`.

    This problem is often due to prior problems, overflow, or nonpositive shares, and can sometimes be mitigated by
    making sure that the specified parameters are reasonable.

    """


class SyntheticCostsNumericalError(NumericalError):
    """Encountered a numerical error when computing synthetic marginal costs.

    This problem is often due to prior problems or overflow and can sometimes be mitigated by making sure that the
    specified parameters are reasonable.

    """


class SyntheticMicroDataNumericalError(NumericalError):
    """Encountered a numerical error when computing synthetic micro data."""


class SyntheticMicroMomentsNumericalError(NumericalError):
    """Encountered a numerical error when computing synthetic micro moments."""


class MicroScoresNumericalError(NumericalError):
    """Encountered a numerical error when computing micro scores."""


class EquilibriumRealizationNumericalError(NumericalError):
    """Encountered a numerical error when solving for a realization of equilibrium prices and shares."""


class JacobianRealizationNumericalError(NumericalError):
    r"""Encountered a numerical error when computing a realization of the Jacobian (holding :math:`\beta` fixed) of
    :math:`\xi` (equivalently, of :math:`\delta`) or :math:`\omega` (equivalently, of transformed marginal costs)
    with respect to :math:`\theta`.

    """


class PostEstimationNumericalError(NumericalError):
    """Encountered a numerical error when computing a post-estimation output."""


class AbsorptionError(DerivedError):
    """A fixed effect absorption procedure failed to properly absorb fixed effects.

    Consider configuring absorption options or choosing a different absorption method. For information about absorption
    options and defaults, refer to the PyHDFE package's documentation.

    """


class ClippedSharesError(Error):
    r"""Shares were clipped during the final iteration of the fixed point routine for computing :math:`\delta`."""


class ThetaConvergenceError(Error):
    """The optimization routine failed to converge.

    This problem can sometimes be mitigated by choosing more reasonable initial parameter values, setting more
    conservative bounds, or configuring other optimization settings.

    """


class DeltaConvergenceError(Error):
    r"""The fixed point computation of :math:`\delta` failed to converge.

    This problem can sometimes be mitigated by increasing the maximum number of fixed point iterations, increasing the
    fixed point tolerance, choosing more reasonable initial parameter values, setting more conservative parameter or
    share bounds, or using different iteration or optimization configurations.

    """


class BellmanConvergenceError(Error):
    r"""Newton's method for the consumers' Bellman equation in a dynamic problem failed to converge for some types.

    This problem can sometimes be mitigated by increasing ``bellman_max_iterations`` or ``bellman_tol`` in
    :class:`DynamicProblem`, choosing more reasonable initial parameter values, or setting more conservative parameter
    bounds.

    """


class DynamicFiniteDifferencesConvergenceError(Error):
    r"""The fixed point computation of :math:`\delta` at perturbed parameters failed to converge in a dynamic problem,
    so its finite-difference gradient is unreliable.

    This problem can sometimes be mitigated by increasing the maximum number of fixed point iterations or evaluations,
    choosing more reasonable initial parameter values, or setting more conservative parameter bounds.

    """

    _failed: int
    _total: int

    def __init__(self, failed: int, total: int) -> None:
        """Store counts of failed solves."""
        super().__init__()
        self._failed = failed
        self._total = total

    def __str__(self) -> str:
        """Supplement the error with the counts."""
        return f"{super().__str__()} Number of failed solves: {self._failed} out of {self._total}."


class DynamicPriceDerivativesError(Error):
    r"""The derivatives of market shares with respect to prices could not be computed for at least one panel of a
    dynamic problem, so marginal costs (and their Jacobian) are unreliable in its pricing groups.

    This happens when value functions cannot be solved, or with repeat purchases, when the response of inclusive values
    to prices is not well-defined (beliefs respond so strongly that the discounted derivative of expected values with
    respect to the current inclusive value is at least one). Choosing more reasonable parameter values may help.

    """


class DynamicPostEstimationError(Error):
    r"""The derivatives of market shares with respect to prices could not be computed for at least one panel of a
    dynamic problem, so elasticities, marginal costs, markups, and other post-estimation outputs are not defined in its
    markets (and, for marginal costs, in all markets of its pricing groups), which are reported as NaN.

    This happens when value functions cannot be solved, when the response of inclusive values to prices is not
    well-defined, or when shares at the estimated mean utilities and parameters do not match observed shares because
    estimation did not solve the share equations (or, in rare cases, because inclusive values have more than one
    solution).

    """


class DynamicJacobianConvergenceError(Error):
    r"""The implicit differentiation of :math:`\delta` with respect to parameters failed in a dynamic problem, so its
    gradient is unreliable.

    This problem can sometimes be mitigated by choosing more reasonable initial parameter values, setting more
    conservative parameter bounds, or computing gradients with finite differences (``gradient_method`` in
    :class:`DynamicProblem`).

    """


class DynamicEvaluationRejectedError(Error):
    r"""At least one panel of a dynamic problem failed (its mean utilities, their Jacobian, or its supply side could not
    be computed), so the objective evaluation was rejected: the objective was set to ``1e10`` (times
    ``error_punishment``) and its gradient to the last accepted gradient, or to NaN if no evaluation had been accepted
    yet, so that optimizers do not treat reverted values as a solution.

    With ``error_behavior='revert'``, reverted values would otherwise give a finite objective and, at the first
    evaluation, a zero gradient, which optimizers take for convergence. Choosing more reasonable initial parameter
    values or more conservative parameter bounds may help.

    """


class SyntheticPricesConvergenceError(Error):
    """The fixed point computation of synthetic prices failed to converge.

    This problem can sometimes be mitigated by increasing the maximum number of fixed point iterations, increasing the
    fixed point tolerance, configuring other iteration settings, or making sure the specified parameters are reasonable.
    For example, the parameters on prices should generally imply a downward sloping demand curve.

    """


class SyntheticDeltaConvergenceError(Error):
    r"""The fixed point computation of the synthetic :math:`\delta` failed to converge.

    This problem can sometimes be mitigated by increasing the maximum number of fixed point iterations, increasing the
    fixed point tolerance, choosing more reasonable parameter values, or using a different iteration configuration.

    """


class EquilibriumPricesConvergenceError(Error):
    """The fixed point computation of equilibrium prices failed to converge.

    This problem can sometimes be mitigated by increasing the maximum number of fixed point iterations, increasing the
    fixed point tolerance, or configuring other iteration settings.

    """


class ObjectiveReversionError(Error):
    """Reverted a problematic GMM objective value."""


class GradientReversionError(MultipleReversionError):
    """Reverted problematic elements in the GMM objective gradient."""


class DeltaReversionError(MultipleReversionError):
    r"""Reverted problematic elements in :math:`\delta`."""


class CostsReversionError(MultipleReversionError):
    """Reverted problematic marginal costs."""


class MicroMomentsReversionError(MultipleReversionError):
    """Reverted problematic micro moments."""


class XiByThetaJacobianReversionError(MultipleReversionError):
    r"""Reverted problematic elements in the Jacobian (holding :math:`\beta` fixed) of :math:`\xi` (equivalently, of
    :math:`\delta`) with respect to :math:`\theta`.

    """


class OmegaByThetaJacobianReversionError(MultipleReversionError):
    r"""Reverted problematic elements in the Jacobian (holding :math:`\gamma` fixed) of :math:`\omega` (equivalently, of
    transformed marginal costs) with respect to :math:`\theta`.

    """


class MicroMomentsByThetaJacobianReversionError(MultipleReversionError):
    r"""Reverted problematic elements in the Jacobian of micro moments with respect to :math:`\theta`."""


class HessianEigenvaluesError(InversionError):
    """Failed to compute eigenvalues for the GMM objective's (reduced) Hessian matrix."""


class ProfitHessianEigenvaluesError(InversionError):
    """Failed to compute eigenvalues for a firm's profit Hessian."""


class FittedValuesInversionError(InversionReplacementError):
    """Failed to invert an estimated covariance when computing fitted values.

    There are probably collinearity issues.

    """


class SharesByXiJacobianInversionError(InversionReplacementError):
    r"""Failed to invert a Jacobian of shares with respect to :math:`\xi` when computing the Jacobian (holding
    :math:`\beta` fixed) of :math:`\xi` (equivalently, of :math:`\delta`) with respect to :math:`\theta`.

    """


class IntraFirmJacobianInversionError(InversionReplacementError):
    r"""Failed to invert an intra-firm Jacobian of shares with respect to prices."""


class PassthroughInversionError(InversionReplacementError):
    r"""Failed to invert the matrix to recover the passthrough matrix."""


class LinearParameterCovariancesInversionError(InversionReplacementError):
    """Failed to invert an estimated covariance matrix of linear parameters.

    One or more data matrices may be highly collinear.

    """


class GMMParameterCovariancesInversionError(InversionReplacementError):
    """Failed to invert an estimated covariance matrix of GMM parameters.

    One or more data matrices may be highly collinear.

    """


class GMMMomentCovariancesInversionError(InversionReplacementError):
    """Failed to invert an estimated covariance matrix of GMM moments.

    One or more data matrices may be highly collinear.

    """


class WaldInversionError(InversionReplacementError):
    """Failed to invert the matrix in the Wald statistic expression."""
