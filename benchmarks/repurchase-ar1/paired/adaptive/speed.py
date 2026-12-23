"""Dynamic Petrin kernels. Use the existing GMM stages and inference."""
from pathlib import Path
import ctypes as ct
import sys, os, time, json
from types import SimpleNamespace
import numpy as np
import timed, stable, fast, finish, install_panel, joint13

def load_kernel(path):
    dll=ct.CDLL(str(Path(path).resolve()))
    try:fun=dll.gr_step
    except AttributeError:fun=dll.gr_perturb
    fun.argtypes=[ct.POINTER(joint13.Args)]
    fun.restype=ct.c_int
    return dll,fun


from reduced import args_for, fitted
import fused

HERE=Path(__file__).resolve().parent

FALLBACK=fused.partials
stats=dict(batches=0,fallback=0)

def partials(self,h=2e-6,central=False):
    if central:
        return FALLBACK(self,h,central)
    self.projected=False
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
    inputs=np.stack([base+directions[:,:,k]*eps[:,None] for k in range(5)])
    if not hasattr(self,'dwork'):self.dwork=np.empty((5,n,N))
    dc=self.dwork
    micro=np.empty((5,n,13,8))
    buffers=inputs,eps,dc,micro
    assert all(v.flags.c_contiguous and v.dtype==np.float64 for v in buffers)
    ok=np.isfinite(inputs).all() and (inputs[:,:,[2,4]]>0).all()
    if not ok or batch(ct.byref(args_for(p)),*[v.ctypes.data for v in buffers]):
        stats['fallback']+=1
        return FALLBACK(self,h,central)
    stats['batches']+=1
    self.m.counter['fit_directions']+=5
    F=np.empty((n,T,5))
    b=np.empty_like(F);s=np.empty_like(F)
    for k in range(5):
        delta=(micro[k]-p.micro)/eps[:,None,None]
        F[:,:,k]=delta[:,:,4]+delta[:,:,5]
        b[:,:,k]=delta[:,:,0];s[:,:,k]=delta[:,:,1]
    self.F=F@qt
    j=np.arange(T)
    self.F[:,j,j]+=self.localF
    self.db=np.ascontiguousarray(b@qt+self.localB[:,0])
    self.ds=np.ascontiguousarray(s@qt+self.localB[:,1])
    self.L=np.ascontiguousarray(np.linalg.inv(np.eye(T)-self.F))
    arrays=(p.ix,Q,dc,self.localC,p.C,p.micro,self.db,self.Dc,self.U,self.L)
    assert all(v.flags.c_contiguous and v.dtype==np.float64 for v in arrays[1:])
    request=fused.Local(n,N,p.jobs,*[x.ctypes.data for x in arrays])
    fused.kernels.fused_project(ct.byref(request))
    self.projected=True

def setup(kernel,options):
    global batch
    os.environ.update(MINUTE_PANEL='reuse4',NEWTON_RADIUS='2.1',TRIAL_TOL='5e-5',ENDPOINT_FD='0')
    install_panel.install()
    if kernel!='reference':
        native=load_kernel(HERE/kernel/'panel.dylib')[1]
        old=joint13.Panel.__init__
        def start(p,*args,**kwargs):
            old(p,*args,**kwargs)
            p.kernel=native
        joint13.Panel.__init__=start
    if 'batch' in options:
        lib=ct.CDLL(str(HERE/'light3/panel.dylib'))
        batch=lib.gr_batch
        batch.argtypes=[ct.POINTER(joint13.Args)]+[ct.c_void_p]*4
        batch.restype=ct.c_int
        stable.Low.partials=partials
    for opt in options:
        if opt.startswith('rev'):
            import paired,reduced
            reduced.low=paired.shared(str(HERE/opt))
    # INSTALL
