"""Form C'B and U'H independently and fold the terms in market order."""
import stable,fused,implicit
from jac import np,ct
from pathlib import Path
src=Path(__file__).resolve().parent
lib=ct.CDLL(str(src/'concurrent.dylib'))
lib.concurrent.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]
lib.concurrent.restype=None

def assemble(self):
    p=self.p
    a=(p.ix,p.C,p.H,self.w,p.micro,self.L,self.B,self.D0,self.Zy,self.Zb,self.taste,self.alpha,p.price,self.U,self.S,self.R)
    if not all(v.flags.c_contiguous and v.dtype==np.float64 for v in a[1:]):raise ValueError('bad buffers')
    request=implicit.Job(p.n,p.N,p.jobs,*[v.ctypes.data for v in a])
    if not hasattr(self,'second_product'):self.second_product=np.empty_like(self.S)
    lib.concurrent(ct.byref(request),self.second_product.ctypes.data,int(not self.projected))
def install():
    stable.Low.assemble=assemble
