"""Use identical Bellman jets for the two projections in the household derivative."""
from pathlib import Path
import ctypes as ct
import os,json,sys
from types import SimpleNamespace
import stable,reduced
from jac import np,clock,ROOT
src=Path(__file__).resolve().parent
def shared(folder):
    library=ct.CDLL(str(src/folder/'paired.dylib'))
    library.gr_der.argtypes=[ct.c_void_p]
    library.gr_der.restype=ct.c_int
    return SimpleNamespace(gr_der=library.gr_der,project5=reduced.low.project5)
def install():
    reduced.low=shared(os.environ.get('PAIRED','paired1'))
