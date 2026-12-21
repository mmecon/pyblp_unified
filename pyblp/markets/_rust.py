"""Optional native kernels for first-choice micro moments."""

import ctypes
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .. import options
from ..utilities.basics import Array
from ..utilities.native import compile_library


def _load(path):
    # Keep the GIL while the native code borrows a callback's NumPy buffer.
    _library = ctypes.PyDLL(str(path))
    _library.first_choice_category.argtypes = (
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
    )
    _library.first_choice_category.restype = ctypes.c_size_t
    _library.classify_agent_weights.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
    _library.classify_agent_weights.restype = ctypes.c_uint8
    return _library


_library_path = os.environ.get('PYBLP_RUST_LIBRARY')
_library = _load(_library_path) if _library_path else None


@lru_cache(maxsize=1)
def _portable_library():
    """Use the same ABI without requiring Rust to be installed on the user's system."""
    try:
        return _load(compile_library(Path(__file__).with_name('_micro.c')))
    except (OSError, AttributeError, subprocess.SubprocessError):
        return None


def _implementation(array):
    if _library is not None:
        return _library
    if options.unified_fast_paths and options.static_solver_fast_paths and array.size >= 4096:
        return _portable_library()
    return None


def supports(array: Array) -> bool:
    """The native kernels read a nonempty, aligned, row-major matrix of native doubles."""
    return (
        array.ndim == 2 and array.size > 0 and array.dtype == np.float64 and
        array.flags.c_contiguous and array.flags.aligned and _implementation(array) is not None
    )


def find_first_choice_category(values: Array) -> Optional[Tuple[Array, Array]]:
    """Return the product mask and demographic column when every value matches the factored form."""
    assert supports(values)
    rows, columns = values.shape
    choices = np.empty(columns, np.bool_)
    column = _implementation(values).first_choice_category(values.ctypes.data, rows, columns, choices.ctypes.data)
    return (choices, values[:, column]) if column < columns else None


def classify_agent_weights(weights: Array) -> Optional[bool]:
    """Report whether finite agent-only weights are constant across agents."""
    assert supports(weights)
    kind = _implementation(weights).classify_agent_weights(weights.ctypes.data, *weights.shape)
    return kind == 2 if kind else None
