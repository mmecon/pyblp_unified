"""Contract checks for the optional, separately selected automobile estimator."""
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import pytest

from pyblp import automobile


@pytest.mark.parametrize('bad', [0, -1, 21, True, 1.5])
def test_bad_workers(bad):
    with pytest.raises(ValueError, match='workers'):
        automobile.fit(workers=bad)


def test_wrong_data(tmp_path):
    specimen = tmp_path / 'blp_agents.csv'
    specimen.write_bytes(b'changed\n')
    with pytest.raises(ValueError, match='original'):
        automobile._verify(specimen)


def test_no_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(automobile, '_check_system', lambda: None)
    with pytest.raises(FileExistsError):
        automobile.fit(executable=sys.executable, output=tmp_path)
    assert not list(tmp_path.iterdir())


def test_incomplete_or_corrupt_output(tmp_path):
    with pytest.raises(ValueError):
        automobile._read_result(tmp_path, 'stage 1: Q=2', 1)
    log = 'stage 2: Q=1.5 alpha=3 log_share=1e-14 clips=0\nworkers=1 carry=true primal=1 elapsed=1.2\n'
    stage = tmp_path / 'stage2'
    stage.mkdir()
    (stage / 'coef.bin').write_bytes(b'bad')
    with pytest.raises(ValueError, match='length'):
        automobile._read_result(tmp_path, log, 1)
    np.full(11, np.nan, dtype='<f8').tofile(stage / 'coef.bin')
    with pytest.raises(ValueError, match='Nonfinite'):
        automobile._read_result(tmp_path, log, 1)


@pytest.mark.skipif(sys.platform != 'darwin' or platform.machine() != 'arm64' or
                    not all(shutil.which(x) for x in ('rustc', 'clang')), reason='Requires the Apple Silicon toolchain.')
def test_native_fit(tmp_path):
    executable = automobile.build(tmp_path / 'native')
    one = automobile.fit(executable=executable, workers=1, output=tmp_path / 'one')
    many = automobile.fit(executable=executable, workers=7, output=tmp_path / 'many')
    for key in ('theta', 'delta', 'costs', 'standard_errors', 'beta', 'gamma', 'W', 'gradient', 'moments'):
        np.testing.assert_array_equal(getattr(one, key), getattr(many, key))
    assert one.theta.shape == (16,) and one.standard_errors.size == 27
    assert one.beta.size == 5 and one.gamma.size == 6 and one.W.shape == (31, 31)
    assert one.costs.shape == (2217,) and (one.costs > 0).all()
    assert one.reported_objective == pytest.approx(245.294, abs=.005)
    assert one.elapsed > 0
    assert Path(one.output, 'trials.csv').read_bytes() == Path(many.output, 'trials.csv').read_bytes()
