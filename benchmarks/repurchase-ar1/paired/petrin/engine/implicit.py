"""Condense the household equations into a product-space Schur complement."""
from jac import *
from scipy.linalg import lu_factor,lu_solve
arithmetic=ct.CDLL(str(ROOT/os.environ.get('SCHUR_LIB','math2.dylib')))
arithmetic.assemble.argtypes=[ct.c_void_p];arithmetic.assemble.restype=None
class Job(ct.Structure):
    _fields_=[(s,ct.c_int) for s in ('n','N','workers')]+[(s,ct.c_void_p) for s in
              'ix C H w micro L B D0 Y Z taste alphas prices U S R'.split()]
def share_change(m,ref,q,fac,out):
    for t,sl in enumerate(m.parts):
        out[:,sl]=(q.C[:,sl]*q.micro[:,t,0,None]-ref.C[:,sl]*ref.micro[:,t,0,None])*fac[:,None]
class Implicit(Derivatives):
    def __init__(self,m):
        super().__init__(m)
        self.D0=np.empty_like(self.B)
        self.Dc=np.empty_like(self.B)
        self.U=np.empty_like(self.B)
        self.S=np.empty((m.N,m.N))
        self.R=np.empty((m.N,13))
        self.load=[]
        assert np.all(self.w==self.w[0])
    def partials(self,h=2e-6,central=False):
        p=self.p;n,N,T=self.n,self.N,self.T
        m=self.m
        q=m.panel(self.z,.1)
        self.F=np.empty((n,T,T))
        self.db=np.empty_like(self.F);self.ds=np.empty_like(self.F)
        tmp=np.empty_like(q.C) if central else None
        eps=np.maximum(1.,np.std(self.x,axis=0))*h
        for s in range(T):
            z=self.x.copy()
            z[s]+=eps
            q.step(self.d,z)
            r=(q.micro-p.micro)/eps[:,None,None]
            np.subtract(q.C,p.C,out=self.Dc[s])
            self.Dc[s]/=eps[:,None]
            share_change(m,p,q,1./eps,self.D0[s])
            if central:
                z[s]=self.x[s]-eps
                q.step(self.d,z)
                r=(r-(q.micro-p.micro)/eps[:,None,None])*.5
                self.Dc[s]-=(q.C-p.C)/eps[:,None]
                self.Dc[s]*=.5
                share_change(m,p,q,1./eps,tmp)
                self.D0[s]-=tmp;self.D0[s]*=.5
            self.F[:,:,s]=r[:,:,4]+r[:,:,5]
            self.db[:,:,s]=r[:,:,0]
            self.ds[:,:,s]=r[:,:,1]
        self.L=np.ascontiguousarray(np.linalg.inv(np.eye(T)-self.F))
    def assemble(self):
        p=self.p
        arrays=(p.ix,p.C,p.H,self.w,p.micro,self.L,self.B,self.D0,self.Zy,self.Zb,self.taste,self.alpha,p.price,self.U,self.S,self.R)
        if not all(v.flags.c_contiguous and v.dtype==np.float64 for v in arrays[1:]):raise ValueError('bad shape')
        arg=Job(p.n,p.N,p.jobs,*[x.ctypes.data for x in arrays])
        arithmetic.assemble(ct.byref(arg))
    def solve_linear(self):
        m=self.m
        pivot=lu_factor(self.S.T,overwrite_a=False,check_finite=False)
        self.lu=pivot
        self.dd=dd=lu_solve(pivot,-self.R,trans=1,check_finite=False)
        yd=self.Zy.copy()
        for t,sl in enumerate(m.parts):
            yd[:,t]+=self.p.H[:,sl]@dd[sl]
        self.dx=self.L@yd
        self.dy=yd
        self.slopes=np.concatenate((dd.T,self.dx.transpose(2,1,0).reshape(13,-1)),axis=1)
    def update(self,a,h=2.e-6,central=False):
        t0=clock()
        self.point(a);t1=clock()
        self.partials(h,central);t2=clock()
        self.assemble();t3=clock()
        self.solve_linear();t4=clock()
        self.load.append([t1-t0,t2-t1,t3-t2,t4-t3])
        return self.slopes
    def perturb(self,a,dir,size):
        m=self.m
        z=a.z+dir*size;d=self.d+self.dd@dir*size;x=self.x+(self.dx@dir).T*size
        p=m.panel(z,.1)
        pred,_,rx=p.step(d,x)
        buy,second,_,_,_,_,alpha,_=p.micro.T
        c,_=pricing(m,p.C,buy,second,alpha,p.weight)
        micro=m.ratios(p.C,buy,p.weight)
        moment=np.r_[(m.Zd.T@d)/m.N,(m.Zs.T@np.log(np.maximum(.001,c)))/m.N,m.target-micro]
        return moment,np.max(abs(np.log(pred/m.s))),np.max(abs(rx))
