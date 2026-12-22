"""Five fitted transition inputs per household, plus the conditional ledger derivative."""
from lean_memory import PackedScore,PackedSolver,Trial,ROOT,fast,US,GMM,np,run
from jac import args_for,lib,ct,clock,joint13
from implicit import arithmetic
import sys,json,resource,os

if not (lib._name.endswith('/compact/sense.dylib') and arithmetic._name.endswith('/compact/math.dylib')):
    raise ImportError('Load the packed libraries in a fresh process')
low=ct.CDLL(str(ROOT/'directions/low.dylib'))
low.gr_der.argtypes=[ct.c_void_p]
low.gr_der.restype=ct.c_int

class Projection(ct.Structure):
    _fields_=[(s,ct.c_int) for s in ('n','N','jobs')]+[
        (s,ct.c_void_p) for s in 'ix Q d current C buy bgrad Dc D0'.split()]
low.project5.argtypes=[ct.POINTER(Projection)]
low.project5.restype=None

def fitted(x):
    a,r,sd=joint13.fit_ar1(x,.95)
    lo,step=joint13.build_grids(x,a,r,sd,joint13.ST)
    return np.column_stack((a,r,sd,lo,step))

class Low(PackedScore):
    def update(self,a,h=2e-6,central=False):
        self.central=central
        self.h=h
        return super().update(a,h,central)
    def reverse(self,p):
        if self.central:
            return super().reverse(p)
        self.eps=np.ascontiguousarray(self.h*np.maximum(1.,np.std(self.x,axis=0)))
        self.localF=np.empty((self.n,self.T))
        self.localC=np.empty_like(p.C)
        self.localB=np.empty((self.n,2,self.T,self.T))
        arg=args_for(p)
        arrays=(self.B,self.Zb,self.Zy,self.p2,self.taste,self.alpha,
                self.eps,self.localF,self.localC,self.localB)
        d=(ct.c_void_p*11)(ct.addressof(arg),*[v.ctypes.data for v in arrays])
        ret=low.gr_der(d)
        if ret:raise ArithmeticError('conditional ledger failed '+str(ret))
    def partials(self,h=2e-6,central=False):
        # Use the full two-sided construction for inference and the final stopping test.
        if central:
            return super().partials(h,central)
        p=self.p;n,N,T=self.n,self.N,self.T
        base=p.rows[:,:5]
        eps=self.eps
        J=np.empty((n,5,T))
        for s in range(T):
            z=self.x.copy()
            z[s]+=eps
            J[:,:,s]=(fitted(z)-base)/eps[:,None]
        # Column space of J.T spans every effect of a path on fitted
        # parameters. Orthogonal directions avoid division by small singular values.
        Q=np.ascontiguousarray(np.linalg.qr(J.transpose(0,2,1),mode='reduced')[0])
        qt=Q.transpose(0,2,1)
        directions=J@Q
        q=self.m.panel(self.z,.1)
        q.key=None  # perturbed fitted parameters cannot seed a cache hit
        q.d=self.d.copy()
        q.path=np.ascontiguousarray(self.x.T)
        dc=np.empty((5,n,N))
        F=np.empty((n,T,5))
        b=np.empty_like(F);s=np.empty_like(F)
        for k in range(5):
            q.rows[:,:5]=base+directions[:,:,k]*eps[:,None]
            if np.any(q.rows[:,2]<=0) or np.any(q.rows[:,4]<=0) or not np.isfinite(q.rows[:,:5]).all():
                self.m.counter['direction_fallback']+=1
                return super().partials(h,central)
            arg=args_for(q)
            ret=q.kernel(ct.byref(arg))
            self.m.counter['fit_directions']+=1
            if ret:raise ArithmeticError('perturbed panel failed '+str(ret))
            delta=(q.micro-p.micro)/eps[:,None,None]
            F[:,:,k]=delta[:,:,4]+delta[:,:,5]
            b[:,:,k]=delta[:,:,0];s[:,:,k]=delta[:,:,1]
            np.subtract(q.C,p.C,out=dc[k])
            dc[k]/=eps[:,None]
        self.F=F@qt
        j=np.arange(T)
        self.F[:,j,j]+=self.localF
        self.db=np.ascontiguousarray(b@qt+self.localB[:,0])
        self.ds=np.ascontiguousarray(s@qt+self.localB[:,1])
        arrays=(p.ix,Q,dc,self.localC,p.C,p.micro,self.db,self.Dc,self.D0)
        if not all(v.flags.c_contiguous and v.dtype==np.float64 for v in arrays[1:]):
            raise ValueError('bad projection buffer')
        request=Projection(n,N,p.jobs,*[x.ctypes.data for x in arrays])
        low.project5(ct.byref(request))
        self.L=np.ascontiguousarray(np.linalg.inv(np.eye(T)-self.F))

class Counted(Trial):
    def derivatives(self,a,central=False):
        c=self.m.counter
        before=c.copy()
        D=super().derivatives(a,central)
        diff=c-before
        nmaps=1-diff['reused_terminal_map']+diff['fit_directions']+13*diff['direction_fallback']+26*central
        t=self.tally[-1]
        self.tally[-1]=(*t[:4],nmaps,*t[5:])
        return D
