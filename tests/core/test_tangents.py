"""Check factored probability derivatives against the explicit J x I x P calculation."""

from types import SimpleNamespace

import numpy as np
import pytest

from pyblp.markets.market import Market
from pyblp.markets.tangents import FirstChoiceTangents, LogitProbabilityTangents
from pyblp.micro import MicroDataset


@pytest.fixture
def probability_tangents():
    rng = np.random.default_rng(42)
    J, I, P = 7, 9, 4
    probabilities = rng.uniform(size=(J, I))
    probabilities /= 1 + probabilities.sum(axis=0)
    xi, x = rng.normal(size=(2, J, P))
    v = rng.normal(size=(I, P))
    utility = xi[:, None] + x[:, None] * v
    means = (probabilities[..., None] * utility).sum(axis=0)
    explicit = probabilities[..., None] * (utility - means)
    return LogitProbabilityTangents(probabilities, xi, x, v, means), explicit


def test_weighted_probability_derivatives(probability_tangents):
    tangents, explicit = probability_tangents
    indices = np.array([5, 0, 3])
    weights = np.array([[2], [-1], [0.25]])
    np.testing.assert_allclose(tangents.sum_products(indices, weights), (explicit[indices] * weights[..., None]).sum(0))
    agent_weights = np.arange(explicit.shape[0] * explicit.shape[1]).reshape(explicit.shape[:2]) / 13
    np.testing.assert_allclose(tangents.sum_agents(agent_weights), (explicit * agent_weights[..., None]).sum(1))
    chunk = tangents.slice_agents(indices, tangents.probabilities[:, indices])
    np.testing.assert_allclose(np.stack(list(chunk.values()), axis=-1), explicit[:, indices])


@pytest.mark.parametrize('outside', [False, True])
def test_first_choice_derivatives(probability_tangents, outside):
    tangents, explicit = probability_tangents
    if outside:
        explicit = np.concatenate([-explicit.sum(axis=0, keepdims=True), explicit])
    choices, agents = explicit.shape[:2]
    weights = np.linspace(-0.1, 0.6, agents)
    first_choice = FirstChoiceTangents(tangents, weights, outside)
    demographic = np.arange(agents) - 2.0
    demographic[0] = 0
    indicator = (np.arange(choices) % 2 == 0)
    values = np.outer(demographic, indicator)
    almost_factored = values.copy()
    almost_factored[-1, -1] += 1
    for part in (values, 3 * values, np.outer(demographic, ~indicator), np.ones_like(values),
                 np.zeros_like(values), almost_factored):
        expected = np.einsum('jip,i,ij->p', explicit, weights, part)
        np.testing.assert_allclose(first_choice.integrate(part), expected, atol=1e-13)


@pytest.mark.parametrize('vary_agent_weights', [False, True])
def test_mixed_survey_weights(probability_tangents, vary_agent_weights):
    """Two datasets can share outside probabilities while using different derivative representations."""
    tangents, _ = probability_tangents
    J, I = tangents.probabilities.shape
    market = object.__new__(Market)
    market.t, market.J, market.I = 0, J, I
    market.products, market.agents = np.arange(J), np.arange(I)
    market.parameters = SimpleNamespace(P=len(tangents))
    market.agent_weights = np.full((I, 1), 1 / I)
    survey = np.ones((I, J + 1))
    if vary_agent_weights:
        survey *= np.arange(1, I + 1)[:, None]
    uniform = MicroDataset("weighted agents", 50, lambda t, p, a: survey)
    varying = MicroDataset("weighted choices", 50, lambda t, p, a: survey * np.arange(J + 1))
    args = dict(datasets=[uniform, varying], delta=np.zeros((J, 1)), probabilities=tangents.probabilities,
                probabilities_tangent_mapping=tangents, compute_jacobians=True)
    _, _, dense, denominators = market.compute_micro_dataset_contributions(**args)
    factored = {}
    _, _, mixed, mixed_denominators = market.compute_micro_dataset_contributions(**args, first_choice_tangents=factored)
    assert set(factored) == {uniform}
    values = np.outer(np.arange(I), np.arange(J + 1))
    np.testing.assert_allclose(factored[uniform].integrate(values),
                               [np.vdot(dense[uniform, p], values) for p in tangents], atol=1e-13)
    for p in tangents:
        np.testing.assert_equal(mixed[varying, p], dense[varying, p])
        for dataset in (uniform, varying):
            np.testing.assert_allclose(mixed_denominators[dataset, p], denominators[dataset, p], atol=1e-13)


@pytest.mark.parametrize('order', ['C', 'F'])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_first_choice_category(order, dtype):
    choices = np.array([False, True, False, True])
    demographic = np.array([-0.0, -2.0, 1.0])
    values = np.array(np.outer(demographic, choices), dtype=dtype, order=order)
    found = FirstChoiceTangents.find_category(values)
    assert found is not None
    np.testing.assert_array_equal(found[0], choices)
    np.testing.assert_array_equal(found[1], demographic)

    values[0, 0] = np.inf
    assert FirstChoiceTangents.find_category(values) is None
    values[0, 0] = -0.0
    values[-1, -1] = np.nan
    assert FirstChoiceTangents.find_category(values) is None
