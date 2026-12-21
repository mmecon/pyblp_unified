"""Recompute the ten Petrin moments and 130 PyBLP derivatives used by the standalone example."""
import json
from pathlib import Path

import numpy as np

import petrin


def main():
    root = Path(__file__).resolve().parents[1]
    reference = root / 'contributions/matheconlib/docs/petrin-micro/reference.json'
    ref = json.loads(reference.read_text())
    petrin.pyblp.options.verbose = False
    problem, moments, _, _ = petrin.build()
    with np.load(root/'benchmarks/unified-3/petrin.npz', allow_pickle=False) as fit:
        result = petrin.solve(problem, moments, fit['updated__sigma'], fit['updated__pi'], 'grad')
        np.testing.assert_allclose(result.delta, fit['updated__delta'], rtol=0, atol=1e-9)
        np.testing.assert_allclose(result.micro, fit['updated__micro'], rtol=0, atol=1e-10)
    np.testing.assert_array_equal(result.theta.ravel(), ref['theta'])
    np.testing.assert_array_equal([m.name for m in moments], ref['names'])
    np.testing.assert_array_equal([m.value for m in moments], ref['targets'])
    np.testing.assert_allclose(result.micro_values.ravel(), ref['model'], atol=1e-10, rtol=0)
    np.testing.assert_allclose(result.micro_by_theta_jacobian, ref['residual_jacobian'], atol=1e-9, rtol=0)
    print(f'{petrin.pyblp.__version__} reproduced the 10 Petrin reference moments and all 130 derivatives.')


if __name__ == '__main__':
    main()
