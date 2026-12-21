"""Optional adapter for Victor H. Aguiar's fixed 200-draw BLP automobile example.

This separate estimator uses the supplied automobile inputs and its own optimizer.
It is never selected by Problem.solve, BayesianBLP or QuasiBayes.
"""
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from .. import data
from ..version import __version__


__all__ = ['AutomobileResults', 'build', 'fit']
_SOURCE = Path(__file__).resolve().with_name('src')
_DEFAULT = Path(sys.prefix) / 'share' / 'pyblp' / f'automobile-{__version__}' / 'fit'
_DIGESTS = {
    'blp_products.csv': 'd203985e5caf6fbcf518ef4ca81748b06f749a3822277dddf8e77bc004859a01',
    'blp_agents.csv': '40d0c6c0fcdaf6ae2b238f89d4ae7674f9419c81191908bd5c0cf86605a05cc8',
    'lbfgsb.c': '0519789db86a2f80398b6c8e14d081fcd95b6136574388b36751042ea8861f5d',
}


@dataclass(frozen=True)
class AutomobileResults:
    """Final two-step results in the upstream order. The 16th theta is positive price sensitivity.

    Standard errors are ordered as the 16 nonlinear parameters, five demand
    coefficients, then six cost coefficients. The log reports the objective
    to twelve decimal places. Elapsed time is the engine's internal fit timer.
    """
    theta: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray
    standard_errors: np.ndarray
    delta: np.ndarray
    costs: np.ndarray
    moments: np.ndarray
    gradient: np.ndarray
    W: np.ndarray
    reported_objective: float
    elapsed: float
    output: Path


def _check_system():
    if sys.platform != 'darwin' or platform.machine() != 'arm64':
        raise RuntimeError('The automobile example requires Apple Silicon and macOS Accelerate.')


def _verify(path):
    if sha256(path.read_bytes()).hexdigest() != _DIGESTS[path.name]:
        raise ValueError(f'The automobile example requires the original {path.name}.')


def build(directory):
    """Build the pinned estimator offline in a new directory. Return the executable path."""
    _check_system()
    for tool in ('clang', 'rustc'):
        if not shutil.which(tool):
            raise RuntimeError(f'Building the automobile example requires {tool} on PATH.')
    source = _SOURCE / 'lbfgsb.c'
    _verify(source)
    work = Path(directory).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=False)
    (work / '__lbfgsb.h').write_text('#include <math.h>\n#include <Accelerate/Accelerate.h>\n')
    obj = work / 'optimizer.o'
    subprocess.run(['clang', '-O3', '-Wno-deprecated-declarations', '-I', str(work),
                    '-c', str(source), '-o', str(obj)], check=True)
    target = work / 'fit'
    subprocess.run(['rustc', '--edition', '2021', '-C', 'opt-level=3', '-C', 'target-cpu=native',
                    '-C', 'codegen-units=1', '-C', f'link-arg={obj}', '-D', 'warnings',
                    str(_SOURCE / 'fit.rs'), '-o', str(target)], check=True)
    return target


def _read_result(directory, log, workers):
    def array(name, size):
        file = directory / 'stage2' / f'{name}.bin'
        if file.stat().st_size != 8 * size:
            raise ValueError(f'Invalid length for {file}.')
        values = np.fromfile(file, dtype='<f8')
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite values in {file}.')
        return values

    timer = re.search(rf'^workers={workers} carry=true .* elapsed=([\d.]+)$', log, re.M)
    final = re.search(r'^stage 2: Q=([\d.eE+\-]+) .* log_share=([\d.eE+\-]+) ', log, re.M)
    if not timer or not final or not float(final[2]) < 1e-12:
        raise ValueError('The automobile fit did not report a valid final share inversion.')
    linear = array('coef', 11)
    return AutomobileResults(
        array('theta', 16), linear[:5], linear[5:], array('se', 27), array('delta', 2217),
        array('costs', 2217), array('moments', 31), array('gradient', 16), array('W', 31**2).reshape(31, 31),
        float(final[1]), float(timer[1]), directory,
    )


def fit(*, workers=1, executable=None, output=None):
    """Estimate the fixed static automobile specification with a previously built executable.

    Pass a path from build() or use the executable provided in this project environment.
    The destination must be new. Without an explicit path the full logs, optimizer trace
    and three sets of stage arrays are retained in a new temporary directory.
    """
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or not 1 <= workers <= 20:
        raise ValueError('workers must be an integer between 1 and 20, the number of annual markets.')
    _check_system()
    program = _DEFAULT if executable is None else Path(executable).expanduser().resolve()
    if not program.is_file():
        raise FileNotFoundError('Build the automobile estimator first and pass its path as executable.')
    inputs = Path(data.BLP_PRODUCTS_LOCATION).resolve().parent
    for name in ('blp_products.csv', 'blp_agents.csv'):
        _verify(inputs / name)
    if output is None:
        directory = Path(tempfile.mkdtemp(prefix='pyblp-automobile-'))
    else:
        directory = Path(output).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, LC_ALL='C', VECLIB_MAXIMUM_THREADS='1')
    logfile = directory / 'fit.log'
    with logfile.open('x') as stream:
        process = subprocess.run([str(program), str(inputs), str(directory), str(workers), 'carry'],
                                 stdout=stream, stderr=subprocess.STDOUT, env=env)
    if process.returncode:
        raise RuntimeError(f'Automobile fit failed. See {logfile}.')
    return _read_result(directory, logfile.read_text(), workers)
