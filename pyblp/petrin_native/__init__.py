"""Victor H. Aguiar's fixed Petrin specification with persistent native workers.

The independent Broyden estimator follows MathEconLib #959. Its arithmetic
differs from the general PyBLP solver. See NOTICE.txt for provenance.
"""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np

from .. import data
from ..version import __version__


_SOURCE = Path(__file__).resolve().with_name('src')
_DEFAULT = Path(sys.prefix) / 'share' / 'pyblp' / f'petrin-broyden-{__version__}' / 'fit'
_DIGESTS = {
    'petrin_agents.csv': '9542ae0239c500f2082c0174aa637a22534ce106c8f0e75ce848623952ee75dc',
    'petrin_products.csv': 'f224cb11de3f41904fee159037a6b2fb1429277082efa5c1574d9164e815bc12',
    'petrin_values.csv': '8311f8b0b4fb40fdc3cf4db2de54292c56543d3b9db91186a5d903c6865433ad',
}
_SHAPES = {
    'theta': (13,), 'beta': (13, 1), 'gamma': (12, 1), 'delta': (2407, 1), 'tilde_costs': (2407, 1),
    'xi': (2407, 1), 'omega': (2407, 1), 'xi_by_theta_jacobian': (2407, 13), 'omega_by_theta_jacobian': (2407, 13),
    'micro': (10, 1), 'micro_by_theta_jacobian': (10, 13), 'moments': (73, 1), 'moments_jacobian': (73, 38),
    'gradient': (13, 1), 'objective': (), 'moments_covariances': (73, 73), 'W': (73, 73), 'updated_W': (73, 73),
    'parameter_covariances': (38, 38), 'parameter_sensitivity': (38, 73), 'se': (38,), 'diagnostics': (6,),
    'hessian': (13, 13), 'eigenvalues': (13,), 'stats': (4,),
}


@dataclass(frozen=True)
class Stage:
    """One GMM step. Shapes and parameter order match the tutorial. The pilot has no Hessian."""
    step: int
    theta: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray
    delta: np.ndarray
    tilde_costs: np.ndarray
    xi: np.ndarray
    omega: np.ndarray
    xi_by_theta_jacobian: np.ndarray
    omega_by_theta_jacobian: np.ndarray
    micro: np.ndarray
    micro_values: np.ndarray
    micro_by_theta_jacobian: np.ndarray
    moments: np.ndarray
    moments_jacobian: np.ndarray
    gradient: np.ndarray
    objective: np.ndarray
    moments_covariances: np.ndarray
    W: np.ndarray
    updated_W: np.ndarray
    parameter_covariances: np.ndarray
    parameter_sensitivity: np.ndarray
    se: np.ndarray
    diagnostics: np.ndarray
    hessian: np.ndarray | None
    eigenvalues: np.ndarray | None
    elapsed: float
    optimization_iterations: int
    objective_evaluations: int
    rejected_trials: int

    @property
    def parameters(self):
        return np.vstack((self.theta[:, None], self.beta, self.gamma))

    @property
    def sigma(self):
        out = np.zeros((11, 11))
        rows = [0, 2, 3, 4, 5, 6]
        out[rows, rows] = self.theta[:6]
        return out

    @property
    def pi(self):
        out = np.zeros((11, 9))
        out[1, 1:4] = self.theta[6:9]
        out[7:11, 4] = self.theta[9:]
        return out

    @property
    def converged(self):
        return self.step > 0 and bool(np.max(np.abs(self.gradient)) <= 1e-4)

    @property
    def fp_ok(self):
        return bool(self.diagnostics[0] <= 2e-13)


@dataclass(frozen=True)
class Fit:
    """A complete fit. elapsed includes worker startup and shutdown. wall_time includes the Python call."""
    pilot: Stage
    first: Stage
    final: Stage
    workers: int
    elapsed: float
    wall_time: float


def _check_system():
    if sys.platform != 'darwin' or platform.machine() != 'arm64':
        raise RuntimeError('The native Petrin Broyden fit requires Apple Silicon and macOS Accelerate.')


def build(directory=None):
    """Compile the native estimator once, without Cargo or network access."""
    _check_system()
    target = _DEFAULT if directory is None else Path(directory).expanduser().resolve() / 'fit'
    if target.is_file():
        return target
    if not shutil.which('rustc'):
        raise RuntimeError('Put rustc on PATH to build the optional Petrin Broyden engine.')
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['rustc', '--edition=2021', '-C', 'opt-level=3', '-C', 'target-cpu=native',
                    '-C', 'codegen-units=1', '-D', 'warnings', str(_SOURCE / 'main.rs'), '-o', str(target)],
                   check=True)
    return target


def _data_directory():
    root = Path(data.PETRIN_PRODUCTS_LOCATION).parent
    for name, digest in _DIGESTS.items():
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'The fixed Petrin benchmark requires the original {name}.')
    return root


def _stage(stream, step, targets):
    fields = {}
    for name, shape in _SHAPES.items():
        if step == 0 and name in ('hessian', 'eigenvalues'):
            fields[name] = None
            continue
        size = int(np.prod(shape))
        if stream.readline() != f'{name} {size}\n'.encode():
            raise ValueError(f'Unexpected Petrin field at step {step}, expected {name}.')
        a = np.frombuffer(stream.read(8 * size), dtype='<f8')
        if a.size != size or not np.isfinite(a).all():
            raise ValueError(f'Incomplete or nonfinite Petrin output for {name}.')
        fields[name] = a.reshape(shape)
    elapsed, it, calls, rejected = fields.pop('stats')
    if elapsed < 0 or calls < 1 or any(v < 0 or v != int(v) for v in (it, calls, rejected)):
        raise ValueError('Invalid Petrin solver statistics.')
    result = Stage(step=step, elapsed=float(elapsed), optimization_iterations=int(it),
                   objective_evaluations=int(calls), rejected_trials=int(rejected),
                   micro_values=targets - fields['micro'], **fields)
    if not result.fp_ok or result.diagnostics[4] <= 0 or (step and not result.converged):
        raise ValueError(f'Petrin step {step} failed the convergence checks.')
    return result


def fit(workers=6, *, executable=None):
    """Estimate both GMM steps with the bundled data, fixed draws, ten CEX ratios and clustered inference."""
    start = time.perf_counter()
    if type(workers) is not int or not 1 <= workers <= 13:
        raise ValueError('workers must be an integer from 1 to 13.')
    _check_system()
    engine = _DEFAULT if executable is None else Path(executable).expanduser().resolve()
    if not engine.is_file():
        raise FileNotFoundError('Run pyblp.petrin.build_broyden() first.')
    root = _data_directory()
    # The file alternates demographics within a class. PyBLP groups the four classes by demographic.
    values = np.loadtxt(root / 'petrin_values.csv', delimiter=',', skiprows=1, usecols=1)
    targets = values[[0, 2, 4, 6, 1, 3, 5, 7, 8, 9], None]
    # Confine thread controls and the upstream diagnostic flags to the child.
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1')
    for key in ('AUDIT_POINT', 'CHECK_DESIGN', 'FULL_FORWARD'):
        env.pop(key, None)
    run = subprocess.run([str(engine), str(root), '--stream', str(workers)], env=env, capture_output=True)
    if run.returncode:
        raise RuntimeError(f'Native Petrin estimation failed. {run.stderr.decode(errors="replace")[-1400:]}')
    stream = BytesIO(run.stdout)
    header = stream.readline().split()
    if len(header) != 3 or header[:2] != [b'petrin-v1', str(workers).encode()]:
        raise ValueError('Invalid Petrin native output header.')
    elapsed = float(header[2])
    if not 0 < elapsed < np.inf:
        raise ValueError('Invalid elapsed time.')
    stages = [_stage(stream, step, targets) for step in range(3)]
    if stream.read(1):
        raise ValueError('Unexpected trailing Petrin data.')
    return Fit(*stages, workers, elapsed, time.perf_counter() - start)
