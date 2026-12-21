"""Fixed Petrin estimator, input guards and reproducibility across worker allocations."""
from dataclasses import fields
from io import BytesIO
import os
from pathlib import Path

import numpy as np
import pytest

from pyblp import petrin, petrin_native as native


@pytest.mark.parametrize('workers', [0, -1, 14, True, 6.0])
def test_worker_count(workers):
    with pytest.raises(ValueError, match='workers'):
        petrin.fit_broyden(workers)


def test_stage_validation():
    for raw in (b'', b'theta 13\n' + bytes(8), b'theta 13\n' + np.full(13, np.nan, '<f8').tobytes()):
        with pytest.raises(ValueError, match='theta'):
            native._stage(BytesIO(raw), 0, np.zeros((10, 1)))


def test_original_inputs(monkeypatch, tmp_path):
    native._data_directory()
    path = tmp_path / 'petrin_products.csv'
    (tmp_path / 'petrin_agents.csv').write_text('changed')
    monkeypatch.setattr(native.data, 'PETRIN_PRODUCTS_LOCATION', str(path))
    with pytest.raises(ValueError, match='petrin_agents.csv'):
        native._data_directory()


def test_broyden_fit(monkeypatch):
    engine = Path(os.environ.get('PYBLP_PETRIN_BROYDEN_TEST', native._DEFAULT))
    if not engine.exists() and 'PYBLP_PETRIN_BROYDEN_TEST' not in os.environ:
        pytest.skip('Build the optional native Petrin Broyden estimator first.')
    fit = petrin.fit_broyden(workers=6, executable=engine)
    assert fit.workers == 6 and 0 < fit.elapsed <= fit.wall_time
    assert fit.pilot.hessian is None and fit.pilot.fp_ok
    assert fit.first.W.tobytes() == fit.pilot.updated_W.tobytes()
    assert fit.final.W.tobytes() == fit.first.updated_W.tobytes()
    archive = Path(__file__).resolve().parents[2] / 'benchmarks/petrin-959/adjoint-1.npz'
    with np.load(archive, allow_pickle=False) as previous:
        for i, stage in enumerate((fit.first, fit.final), 1):
            assert stage.converged and stage.fp_ok and stage.step == i
            assert stage.hessian.shape == (13, 13) and stage.moments_jacobian.shape == (73, 38)
            assert stage.parameters.shape == (38, 1) and stage.micro_values.shape == (10, 1)
            assert stage.delta.shape == stage.tilde_costs.shape == (2407, 1)
            assert (stage.se > 0).all() and stage.objective_evaluations > stage.optimization_iterations
            np.testing.assert_allclose(stage.se, np.sqrt(np.diag(stage.parameter_covariances) / 2407))
            for key in ('parameters', 'se', 'objective', 'micro_values'):
                np.testing.assert_allclose(getattr(stage, key), previous[f'step{i}_{key}'], rtol=1e-5, atol=1e-8)
    for name in ('FULL_FORWARD', 'AUDIT_POINT', 'CHECK_DESIGN'):
        monkeypatch.setenv(name, 'unused')
    other = petrin.fit_broyden(workers=4, executable=engine)
    assert other.workers == 4
    for name in ('pilot', 'first', 'final'):
        for field in fields(native.Stage):
            if field.name == 'elapsed':
                continue
            left, right = [getattr(getattr(x, name), field.name) for x in (fit, other)]
            if isinstance(left, np.ndarray):
                assert left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()
            else:
                assert left == right
