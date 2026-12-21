"""Contractions of individual choice probability derivatives used during estimation."""

from typing import Dict, Iterator, Mapping, Optional, Tuple

import numpy as np

from . import _rust
from ..utilities.basics import Array


class LogitProbabilityTangents(Mapping[int, Array]):
    """Factored total derivative P[j,i] * (xi[j,p] + x[j,p] * v[i,p] - mean[i,p])."""

    def __init__(self, probabilities: Array, xi: Array, x: Array, v: Array, means: Array) -> None:
        self.probabilities = probabilities
        self.xi = xi
        self.x = x
        self.v = v
        self.means = means
        # Pack the factors so each contraction reads the large probability matrix once.
        self.product_factors = np.column_stack((xi, x, np.ones(x.shape[0], x.dtype)))
        self.agent_factors = np.column_stack((v, means, np.ones(v.shape[0], v.dtype)))
        self.dense: Dict[int, Array] = {}
        self.finite = all(np.isfinite(a).all() for a in (probabilities, xi, x, v, means))

    def slice_agents(self, indices: Array, probabilities: Array) -> 'LogitProbabilityTangents':
        """Restrict the integration dimension for a micro computation chunk."""
        return LogitProbabilityTangents(
            probabilities, self.xi, self.x, self.v[indices], self.means[indices]
        )

    def __len__(self) -> int:
        return self.x.shape[1]

    def __iter__(self) -> Iterator[int]:
        return iter(range(len(self)))

    def __getitem__(self, p: int) -> Array:
        """Materialize only the directions requested by callers that need individual probabilities."""
        if p not in range(len(self)):
            raise KeyError(p)
        if p not in self.dense:
            tangent = self.x[:, p, None] * self.v[:, p]
            tangent += self.xi[:, p, None]
            tangent -= self.means[:, p]
            tangent *= self.probabilities
            self.dense[p] = tangent
        return self.dense[p]

    def sum_products(self, indices: Array, weights: Optional[Array] = None) -> Array:
        """Sum over selected products, optionally weighting their rows, giving an I x P derivative."""
        probabilities = self.probabilities[indices]
        if weights is not None:
            probabilities = probabilities * weights
        sums = probabilities.T @ self.product_factors[indices]
        parameters = len(self)
        return sums[:, :parameters] + sums[:, parameters:-1] * self.v - sums[:, -1:] * self.means

    def sum_agents(self, weights: Array) -> Array:
        """Contract with J x I weights over agents, giving a J x P derivative."""
        weighted = weights * self.probabilities
        sums = weighted @ self.agent_factors
        parameters = len(self)
        return sums[:, -1:] * self.xi + sums[:, :parameters] * self.x - sums[:, parameters:-1]


class FirstChoiceTangents:
    """Integrate first-choice derivatives when survey weights depend only on the agent."""

    def __init__(self, tangents: LogitProbabilityTangents, weights: Array, outside: bool) -> None:
        self.tangents = tangents
        self.weights = weights
        self.outside = outside
        self.group_sums: Dict[bytes, Array] = {}
        self.last_choices: Optional[Array] = None

    @staticmethod
    def find_category(values: Array) -> Optional[Tuple[Array, Array]]:
        """Verify that the callback values are a demographic times a product category mask."""
        if _rust.supports(values):
            return _rust.find_first_choice_category(values)

        # Survey parts often report a demographic for buyers in a product category. Verify this representation
        # against the entire callback result. Parts for different demographics can then share the category sums.
        row = values[0]
        if not row.any():
            row = values[np.argmax(values.any(axis=1))]
        choices = row != 0
        column = choices.argmax()
        if (row[choices] == row[column]).all():
            demographic = values[:, column]
            if np.isfinite(demographic).all() and np.array_equal(values, np.where(choices, demographic[:, None], 0)):
                return choices, demographic
        return None

    def integrate(self, values: Array) -> Array:
        """Contract all parameter derivatives with one micro part's I x choices array."""
        category = self.find_category(values)
        self.last_choices = None if category is None else category[0]
        if category is not None:
            choices, demographic = category
            # The outside derivative is minus the sum of the inside derivatives.
            complement = self.outside and choices[0]
            inside = choices[1:] if self.outside else choices
            if complement:
                inside = ~inside
            key = inside.tobytes()
            sums = self.group_sums.get(key)
            if sums is None:
                selected = np.flatnonzero(inside)
                sums = self.tangents.sum_products(selected).T
                # Bound auxiliary storage by the size of one full set of probability tangents.
                if len(self.group_sums) < inside.size:
                    self.group_sums[key] = sums
            result = sums @ (self.weights * demographic)
            return -result if complement else result

        if self.outside:
            values = values[:, 1:] - values[:, :1]
        weighted_values = np.ascontiguousarray(values.T * self.weights)
        return self.tangents.sum_agents(weighted_values).sum(axis=0)
