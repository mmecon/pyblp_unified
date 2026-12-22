"""Use an in-place native LAPACK factorization of the product system."""
import reduced
from reduced import PackedSolver,Low,Counted,GMM,ct,ROOT,fast,run,np,clock
from scipy.linalg import lu_solve
import os,json,sys,resource
native=ct.CDLL(str(ROOT/'directions/lu.dylib'))
native.factor13.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p]
native.factor13.restype=ct.c_int
def factor(A):
    if not (A.ndim==2 and A.shape[0]==A.shape[1] and A.flags.c_contiguous
            and A.dtype==np.float64 and A.flags.writeable):
        raise ValueError('incompatible Schur matrix')
    piv=np.empty(len(A),dtype=np.int32)
    info=native.factor13(len(A),A.ctypes.data,piv.ctypes.data)
    if info or piv.min()<0 or piv.max()>=len(A):raise np.linalg.LinAlgError('invalid LU')
    return A.T,piv

class Native(Low):
    def solve_linear(self):
        self.lu=factor(self.S)
        self.dd=dd=lu_solve(self.lu,-self.R,trans=1,check_finite=False)
        yd=self.Zy.copy()
        for t,sl in enumerate(self.m.parts):
            yd[:,t]+=self.p.H[:,sl]@dd[sl]
        self.dx=self.L@yd
        self.dy=yd
        self.slopes=np.concatenate((dd.T,self.dx.transpose(2,1,0).reshape(13,-1)),axis=1)
        if not np.isfinite(self.slopes).all():
            raise ArithmeticError('unstable implicit solve')

class Search(Counted):
    def solve(self,stage,z,prev=None,limit=110):
        method=os.environ.get('SEARCH','trust')
        if method=='secant' or (method=='hybrid' and stage=='W2'):
            return GMM.solve(self,stage,z,prev,limit)
        if method not in ('hybrid','trust'):raise ValueError(method)
        return super().solve(stage,z,prev,limit)
