"""Schur projection in a household-local buffer, plus concurrent finite differences."""
import ctypes as ct
from pathlib import Path
import stable,implicit,reduced
from reduced import Projection, fitted, args_for, np, Low
from implicit import Job

root=Path(__file__).resolve().parent
kernels=ct.CDLL(str(root/'project.dylib'))
diff_lib=ct.CDLL(str(root/'changes.dylib'))
for fn in [kernels.fused_project,kernels.remaining,kernels.overlap_assemble,diff_lib.differences]:
    fn.argtypes=[ct.c_void_p]
    fn.restype=None

class Local(ct.Structure):
    _fields_=Projection._fields_+[('L',ct.c_void_p)]
class Diff(ct.Structure):
    _fields_=[(s,ct.c_int) for s in ('n','N','workers','minus')]+[(s,ct.c_void_p) for s in
              'ix p q pm qm eps dc D0'.split()]

def differences(p,q,eps,dc,d=None,minus=False):
    a=p.ix,p.C,q.C,p.micro,q.micro,eps,dc
    if not all(v.flags.c_contiguous and v.dtype==np.float64 for v in a[1:]):raise ValueError('difference storage')
    if d is not None and not (d.shape==dc.shape and d.dtype==np.float64 and d.flags.c_contiguous):raise ValueError('D0 storage')
    job=Diff(p.n,p.N,p.jobs,int(minus),*[v.ctypes.data for v in a],None if d is None else d.ctypes.data)
    diff_lib.differences(ct.byref(job))

def centered(self,h):
    p=self.p;n,N,T=self.n,self.N,self.T
    q=self.m.panel(self.z,.1)
    self.F=np.empty((n,T,T))
    self.db=np.empty_like(self.F);self.ds=np.empty_like(self.F)
    eps=np.maximum(1.,np.std(self.x,axis=0))*h
    for s in range(T):
        z=self.x.copy()
        z[s]+=eps
        q.step(self.d,z)
        r=(q.micro-p.micro)/eps[:,None,None]
        differences(p,q,eps,self.Dc[s],self.D0[s])
        z[s]=self.x[s]-eps
        q.step(self.d,z)
        r=(r-(q.micro-p.micro)/eps[:,None,None])*.5
        differences(p,q,eps,self.Dc[s],self.D0[s],True)
        self.F[:,:,s]=r[:,:,4]+r[:,:,5]
        self.db[:,:,s]=r[:,:,0]
        self.ds[:,:,s]=r[:,:,1]
    self.L=np.ascontiguousarray(np.linalg.inv(np.eye(T)-self.F))

def partials(self,h=2e-6,central=False):
    self.projected=False
    if central:
        return centered(self,h)
    p=self.p;n,N,T=self.n,self.N,self.T
    base=p.rows[:,:5]
    eps=self.eps
    J=np.empty((n,5,T))
    for s in range(T):
        z=self.x.copy()
        z[s]+=eps
        J[:,:,s]=(fitted(z)-base)/eps[:,None]
    Q=np.ascontiguousarray(np.linalg.qr(J.transpose(0,2,1),mode='reduced')[0])
    qt=Q.transpose(0,2,1)
    directions=J@Q
    q=self.m.panel(self.z,.1)
    q.key=None
    q.d=self.d.copy()
    q.path=np.ascontiguousarray(self.x.T)
    if not hasattr(self,'dwork'):self.dwork=np.empty((5,n,N))
    dc=self.dwork
    F=np.empty((n,T,5))
    b=np.empty_like(F);s=np.empty_like(F)
    for k in range(5):
        q.rows[:,:5]=base+directions[:,:,k]*eps[:,None]
        if np.any(q.rows[:,2]<=0) or np.any(q.rows[:,4]<=0) or not np.isfinite(q.rows[:,:5]).all():
            self.m.counter['direction_fallback']+=1
            return implicit.Implicit.partials(self,h,central)
        arg=args_for(q)
        ret=q.kernel(ct.byref(arg))
        self.m.counter['fit_directions']+=1
        if ret:raise ArithmeticError('perturbed panel failed '+str(ret))
        delta=(q.micro-p.micro)/eps[:,None,None]
        F[:,:,k]=delta[:,:,4]+delta[:,:,5]
        b[:,:,k]=delta[:,:,0];s[:,:,k]=delta[:,:,1]
        differences(p,q,eps,dc[k])
    self.F=F@qt
    j=np.arange(T)
    self.F[:,j,j]+=self.localF
    self.db=np.ascontiguousarray(b@qt+self.localB[:,0])
    self.ds=np.ascontiguousarray(s@qt+self.localB[:,1])
    self.L=np.ascontiguousarray(np.linalg.inv(np.eye(T)-self.F))
    arrays=(p.ix,Q,dc,self.localC,p.C,p.micro,self.db,self.Dc,self.U,self.L)
    if not all(v.flags.c_contiguous and v.dtype==np.float64 for v in arrays[1:]):raise ValueError('bad projection buffer')
    request=Local(n,N,p.jobs,*[x.ctypes.data for x in arrays])
    kernels.fused_project(ct.byref(request))
    self.projected=True

def assemble(self):
    p=self.p
    a=(p.ix,p.C,p.H,self.w,p.micro,self.L,self.B,self.D0,self.Zy,self.Zb,self.taste,self.alpha,p.price,self.U,self.S,self.R)
    if not all(v.flags.c_contiguous and v.dtype==np.float64 for v in a[1:]):raise ValueError('bad buffers')
    request=Job(p.n,p.N,p.jobs,*[v.ctypes.data for v in a])
    (kernels.remaining if self.projected else kernels.overlap_assemble)(ct.byref(request))
def install():
    Low.partials=partials
    Low.assemble=assemble
