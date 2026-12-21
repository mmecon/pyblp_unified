"""Bernstein basis for the utility of disposable income."""

import numpy as np
import scipy.special

from .income import IncomeSieve
from ..utilities.basics import Array


class BernsteinIncome(IncomeSieve):
    """Use the cumulative Bernstein basis with nonnegative coefficient increments."""

    name = 'Bernstein'
    coefficient_prefix = 'bernstein_step'

    @staticmethod
    def _bernstein(index: Array, degree: int) -> Array:
        k = np.arange(degree + 1)
        x = index[..., None]
        return scipy.special.comb(degree, k) * x ** k * (1 - x) ** (degree - k)

    def _index_basis(self, index: Array, order: int) -> Array:
        if order == 0:
            basis = self._bernstein(index, self.degree)
            return np.cumsum(basis[..., :0:-1], axis=-1)[..., ::-1]
        if order == 1:
            return self.degree * self._bernstein(index, self.degree - 1)
        if self.degree == 1:
            return np.zeros((*index.shape, self.degree))
        inner = self._bernstein(index, self.degree - 2)
        padding = np.zeros((*index.shape, 1))
        return self.degree * (self.degree - 1) * (
            np.concatenate([padding, inner], axis=-1) - np.concatenate([inner, padding], axis=-1)
        )


class InverseBernsteinIncome(BernsteinIncome):
    """Use f(q) = -1 / H(q), where H is a Bernstein polynomial anchored at zero."""

    name = 'Inverse Bernstein'
    coefficient_prefix = 'inverse_bernstein_step'

    def _positive_inverse(self, design: Array, increments: Array, affordable: Array) -> Array:
        denominator = design @ increments
        return np.divide(1, denominator, out=np.zeros_like(denominator), where=affordable)

    def evaluate(self, disposable: Array, increments: Array, order: int = 0) -> Array:
        """Evaluate f and its income derivatives on the affordable side of the budget."""
        affordable = disposable > 0
        positive = np.maximum(disposable, 0)
        inverse = self._positive_inverse(self.basis(positive), increments, affordable)
        if order == 0:
            return np.where(affordable, -inverse, -np.inf)
        first = self.basis(positive, 1) @ increments
        if order == 1:
            return first * inverse**2
        second = self.basis(positive, order) @ increments
        return (second - 2 * first**2 * inverse) * inverse**2

    def market_design(self, prices: Array, income: Array) -> tuple:
        """Cache the designs for H(y - p), H(y), and the derivative of H(y - p)."""
        disposable = income - prices
        positive = np.maximum(disposable, 0)
        return self.basis(positive), self.basis(income), self.basis(positive, 1), disposable > 0

    def market_effect(self, prices: Array, income: Array, increments: Array) -> Array:
        """Evaluate the income utility relative to the outside good at new prices."""
        return self.evaluate(income - prices, increments) - self.evaluate(income, increments)

    def market_components(self, design: tuple, increments: Array) -> tuple:
        """Evaluate utility, its price derivative, and both Jacobians with respect to increments."""
        inside, outside, slope, affordable = design
        inverse_inside = self._positive_inverse(inside, increments, affordable)
        inverse_outside = 1 / (outside @ increments)
        utility = np.where(affordable, inverse_outside - inverse_inside, -np.inf)
        inverse_squared = inverse_inside**2
        slope_value = slope @ increments
        price_derivative = -slope_value * inverse_squared

        # Zero choice probabilities make derivatives of utility irrelevant at and below the cutoff.
        inside_jacobian = inside * inverse_squared[..., None]
        utility_jacobian = np.where(
            affordable[..., None], inside_jacobian - outside * inverse_outside[..., None]**2, 0
        )
        derivative_jacobian = (
            2 * (slope_value * inverse_inside)[..., None] * inside_jacobian
            - slope * inverse_squared[..., None]
        )
        return utility, price_derivative, utility_jacobian, derivative_jacobian
