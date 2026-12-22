"""Install a local Apple Silicon panel while keeping the entire optimizer unchanged."""
from pathlib import Path
import ctypes as ct
import os,weakref
import stable,exact5,joint13
src=Path(__file__).resolve().parent
def install():
    exact5.install()
    obj=ct.CDLL(str(src/os.environ['MINUTE_PANEL']/'panel.dylib'))
    obj.gr_step.argtypes=[ct.POINTER(joint13.Args)]
    obj.gr_step.restype=ct.c_int
    constructor=joint13.Panel.__init__
    def start(p,*a,**kw):
        constructor(p,*a,**kw)
        p.kernel=obj.gr_step
    joint13.Panel.__init__=start
