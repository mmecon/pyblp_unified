"""Common machinery for sieves in disposable income."""

import abc
from typing import Optional

import numpy as np
import sympy as sp

from .formulation import ColumnFormulation, Formulation
from .. import options
from ..utilities.basics import Array, extract_matrix


class IncomeSieve(Formulation, abc.ABC):
    """Normalize the income index and continue the sieve linearly outside its fitted range."""

    name: str
    coefficient_prefix: str

    def __init__(self, degree: int, lower: float, upper: float, scale: Optional[float]) -> None:
        super().__init__('0 + income')
        self.degree = degree
        self.lower = lower
        self.upper = upper
        self.scale = scale

    def __reduce__(self) -> tuple:
        return type(self), (self.degree, self.lower, self.upper, self.scale)

    def _build_matrix(self, data, fallback_index=None, ignore_na=False) -> tuple:
        income = extract_matrix(data, 'income')
        if income is None or income.shape[1] != 1:
            raise ValueError("agent_data must have a single income column.")
        income = income.astype(options.dtype)
        if not np.isfinite(income).all() or (income <= 0).any():
            raise ValueError("Incomes must be finite and positive.")
        labels = ['income', *(f'{self.coefficient_prefix}_{k}' for k in range(1, self.degree + 1))]
        columns = [ColumnFormulation(label, sp.Symbol(label)) for label in labels]
        return np.c_[income, np.zeros((income.size, self.degree))], columns, {'income': income}

    @abc.abstractmethod
    def _index_basis(self, index: Array, order: int) -> Array:
        """Evaluate the basis or a derivative on the unit interval."""

    def basis(self, disposable: Array, order: int = 0) -> Array:
        """Evaluate the basis or its derivatives in original income units."""
        width = self.upper - self.lower
        index = disposable if self.scale is None else np.arcsinh(disposable / self.scale)
        z = (index - self.lower) / width
        x = np.clip(z, 0, 1)
        if order == 0:
            basis = self._index_basis(x, 0)
            if np.any(x != z):
                basis += (z - x)[..., None] * self._index_basis(x, 1)
            return basis

        first = self._index_basis(x, 1)
        slope = np.ones_like(disposable) if self.scale is None else 1 / np.hypot(self.scale, disposable)
        if order == 1:
            return first * (slope / width)[..., None]
        if order != 2:
            raise ValueError("Only the first two income derivatives are supported.")

        second = self._index_basis(x, 2)
        second *= ((z >= 0) & (z <= 1))[..., None]
        result = second * (slope / width)[..., None] ** 2
        if self.scale is not None:
            result -= first * (disposable * slope ** 3 / width)[..., None]
        return result

    def market_basis(self, prices: Array, income: Array, order: int = 0) -> Array:
        """Return the J x I x degree utility basis or its price derivatives."""
        disposable = income - prices
        if order == 0:
            return self.basis(disposable) - self.basis(income)
        return (-1) ** order * self.basis(disposable, order)
