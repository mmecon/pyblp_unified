"""Compiled kernels for DynamicProblem with repeat purchases (see _bellman.c): the Bellman equations of holdings,
the recovery of mean utilities in the joint mapping of dynamic_joint.py, and the linear solves of the factored
derivatives of dynamic_factored.py.

The C source is compiled with the system C compiler (the CC environment variable, or cc) the first time it is needed,
and the shared library is stored in the user cache (or the temporary folder) under
a name that depends on the source, compiler, and platform. Worker processes of pyblp.parallel load the cached library.
If no compiler is available or compilation fails, the NumPy implementation is used. Set
pyblp.options.dynamic_native = False to always use NumPy.
"""

import ctypes
import pathlib
import threading
from typing import Optional, Tuple

import numpy as np

from ..utilities.basics import Array


SOURCE = pathlib.Path(__file__).with_name('_bellman.c')

_lock = threading.Lock()
_library: Optional[ctypes.CDLL] = None
_attempted = False
_problem: Optional[str] = None


def _load(path: pathlib.Path) -> ctypes.CDLL:
    """Load the library and declare the signatures of its functions."""
    library = ctypes.CDLL(str(path))
    pointer = ctypes.c_void_p
    library.solve_holdings.argtypes = (
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, pointer, pointer, pointer, pointer, pointer, pointer,
        ctypes.c_double, ctypes.c_double, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_int64),
    )
    library.solve_holdings.restype = ctypes.c_int64
    library.recover_delta.argtypes = (
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_int64,
        pointer, pointer, pointer, pointer, pointer, pointer, pointer, pointer, pointer, pointer, pointer, pointer,
    )
    library.recover_delta.restype = ctypes.c_int64
    library.solve_directions.argtypes = (
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, pointer, pointer, pointer,
    )
    library.solve_directions.restype = ctypes.c_int64
    return library


def _compile() -> ctypes.CDLL:
    from ..utilities.native import compile_library
    return _load(compile_library(SOURCE))


def get_library() -> Optional[ctypes.CDLL]:
    """Return the compiled library, or None if it could not be built."""
    global _library, _attempted, _problem
    if not _attempted:
        with _lock:
            if not _attempted:
                try:
                    _library = _compile()
                except Exception as exception:
                    _problem = str(exception)
                _attempted = True
    return _library


def get_problem() -> Optional[str]:
    """Describe why the library could not be built, if it could not."""
    return _problem


def solve_holdings(
        grid: Array, flows: Array, transitions: Array, values: Array, derivatives: Optional[Array], beta: float,
        tol: float, max_iterations: int, refactor_ratio: float, shift: Optional[Array] = None) -> Tuple[int, int]:
    """Solve the Bellman equations of the C x H holdings with the compiled kernel. The C x H x S values hold the
    starting values and are overwritten with the solution, and if derivatives are specified, they are overwritten with
    the derivatives of the values with respect to flow utilities. Both must be row-major (they are typically views of
    larger arrays, which are updated in place). Return the largest number of iterations of a holding and the number of
    holdings that did not converge.
    """
    library = get_library()
    assert library is not None
    C, H, S = values.shape
    for array in [values, derivatives]:
        if array is not None and (array.dtype != np.float64 or not array.flags.c_contiguous):
            raise ValueError("Values and derivatives must be row-major arrays of doubles.")
    grid = np.ascontiguousarray(grid, np.float64)
    flows = np.ascontiguousarray(flows, np.float64)
    transitions = np.ascontiguousarray(transitions, np.float64)
    shift_arr = None if shift is None else np.ascontiguousarray(shift, np.float64)
    assert grid.shape == (C, S) and flows.shape == (C, H) and transitions.shape == (C, S, S)
    assert shift_arr is None or shift_arr.shape == (C, S)
    assert derivatives is None or derivatives.shape == values.shape
    iterations = ctypes.c_int64(0)
    failures = library.solve_holdings(
        C, H, S, grid.ctypes.data, flows.ctypes.data, None if shift_arr is None else shift_arr.ctypes.data,
        transitions.ctypes.data, values.ctypes.data,
        None if derivatives is None else derivatives.ctypes.data, beta, tol, max_iterations, refactor_ratio,
        ctypes.byref(iterations),
    )
    if failures < 0:
        raise MemoryError("The Bellman kernel could not allocate its workspace.")
    return int(iterations.value), int(failures)


def recover_delta(
        beta: float, starts: Array, path: Array, expected: Array, mu: Array, purchase: Array, weights: Array,
        entrants: Array, log_sales: Array, exit_hazard: float = 0.0, burn_in_periods: int = 0,
        flow_pre_in: Optional[Array] = None) -> Tuple[Array, Array, Array]:
    """Recover mean utilities from observed sales given paths of inclusive values and expected values of holdings with
    the compiled kernel (see recover_delta in _bellman.c). Return the N mean utilities, the I x H flow utilities of
    holdings, and the T x I implied inclusive values.
    """
    library = get_library()
    assert library is not None
    T, I = path.shape
    N = log_sales.size
    H = N + 2 if burn_in_periods > 0 else N + 1
    inputs = [
        np.ascontiguousarray(starts, np.int64),
        *(np.ascontiguousarray(a, np.float64) for a in [path, expected, mu, purchase, weights, entrants, log_sales])
    ]
    fpre = None if burn_in_periods == 0 else np.ascontiguousarray(flow_pre_in, np.float64)
    assert inputs[2].shape == (T, I, H) and inputs[3].shape == inputs[4].shape == (N, I)
    assert inputs[0].shape == (T,) and inputs[5].shape == (I,) and inputs[6].shape == (T,)
    delta = np.empty(N, np.float64)
    flows = np.empty((I, H), np.float64)
    implied = np.empty((T, I), np.float64)
    status = library.recover_delta(
        T, I, N, beta, float(exit_hazard), int(burn_in_periods),
        None if fpre is None else fpre.ctypes.data,
        *(a.ctypes.data for a in inputs), delta.ctypes.data, flows.ctypes.data, implied.ctypes.data
    )
    if status < 0:
        raise MemoryError("The mean utility kernel could not allocate its workspace.")
    return delta, flows, implied


def solve_directions(transitions: Array, keep: Array, right: Array, beta: float) -> Array:
    """Solve (I - beta diag(keep_h) P) X_h = B_h for the H holdings of one type with the compiled kernel, with one
    factorization of each holding's matrix. The S x S transition matrix P is shared by holdings, keep is H x S, and the
    H x S x R right-hand sides B are not modified. Return the H x S x R solutions.
    """
    library = get_library()
    assert library is not None
    H, S, R = right.shape
    transitions = np.ascontiguousarray(transitions, np.float64)
    keep = np.ascontiguousarray(keep, np.float64)
    solutions = np.array(right, np.float64, order='C', copy=True)
    assert transitions.shape == (S, S) and keep.shape == (H, S)
    status = library.solve_directions(
        H, S, R, beta, transitions.ctypes.data, keep.ctypes.data, solutions.ctypes.data
    )
    if status < 0:
        raise MemoryError("The direction kernel could not allocate its workspace.")
    if status > 0:
        solutions[:] = np.nan
    return solutions
