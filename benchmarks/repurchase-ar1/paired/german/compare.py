"""Run both 12-period solvers on a synthetic, non-confidential panel."""
from pathlib import Path
import ctypes as ct
import numpy as np
from joint import Args
from check_native import example

def compare():
    if not __debug__:raise RuntimeError('Assertions required')
    kernel=ct.CDLL(str(Path(__file__).parent/'paired'/'panel.dylib')).gr_step
    kernel.argtypes=[ct.POINTER(Args)]
    kernel.restype=ct.c_int
    first=None
    for workers,full in ((1,False),(8,False),(8,True)):
        for version in ('previous','paired'):
            panel,shares,d,x=example(workers)
            if version=='paired':panel.kernel=kernel
            fit=panel.solve(shares,d,x,full_tables=full)
            np.testing.assert_allclose(fit['shares'],shares,rtol=0.,atol=1.e-10)
            fields={k:np.asarray(fit[k]) for k in ('delta','path','shares','purchase','cycles')}
            if first is None:first=fields
            for key,actual in fields.items():
                expected=first[key]
                if not (actual.dtype==expected.dtype and actual.shape==expected.shape and actual.tobytes()==expected.tobytes()):
                    raise ValueError((version,workers,full,key,float(np.max(abs(actual-expected)))))
            print(version,'workers',workers,'full grid',full,'cycles',fit['cycles'],'matched')
if __name__=='__main__':compare()
