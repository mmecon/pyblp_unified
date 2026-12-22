"""Supply FOC sensitivities and the ten survey ratios at a single solved state."""
from implicit import *
class Pull(ct.Structure):
    _fields_=[(s,ct.c_int) for s in ('n','N','workers')]+[(s,ct.c_void_p) for s in
     'ix order offset blockmark C H w micro B B2 Z Y taste alphas prices Db Dx Dc dd da covs marks demo cats sales rhs ratios'.split()]
arithmetic.gr_pull.argtypes=[ct.POINTER(Pull)]
arithmetic.gr_pull.restype=ct.c_int
class Score(Implicit):
    def __init__(self,m):
        super().__init__(m)
        firms=sum(m.firms,[])
        self.order=np.concatenate(firms).astype('i')
        self.offset=np.r_[0,np.cumsum(list(map(len,firms)))].astype('i')
        self.bmarks=np.r_[0,np.cumsum(list(map(len,m.firms)))].astype('i')
        self.demo=np.ascontiguousarray(m.demo.transpose(1,0,2))
        self.cats=np.ascontiguousarray(m.masks)
        self.sales=np.empty((32,m.N,13))
        self.rhs=np.empty_like(self.sales)
        self.ratios=np.empty((32,10,13))
    def gradient(self,a,verbose=False):
        start=clock()
        p=self.p;m=self.m;n,N,T=self.n,self.N,self.T
        db=(self.B@self.dd).transpose(1,0,2)+self.Zb[:,:,0]+self.db@self.dx+p.micro[:,:,0,None]*self.dy
        ds=(self.p2@self.dd).transpose(1,0,2)+self.Zb[:,:,1]+self.ds@self.dx
        t1=clock()
        arrays=[p.ix,self.order,self.offset,self.bmarks,p.C,p.H,self.w,p.micro,self.B,self.p2,self.Zb,self.dy,
              self.taste,self.alpha,p.price,db,self.dx,self.Dc,self.dd,ds,self.db,m.prices-a.cost,self.demo,
              self.cats,self.sales,self.rhs,self.ratios]
        for j in range(len(arrays)):
            if not arrays[j].flags.c_contiguous:arrays[j]=np.ascontiguousarray(arrays[j])
            assert arrays[j].dtype==('i' if j<4 else 'd')
        arg=Pull(n,N,p.jobs,*[x.ctypes.data for x in arrays])
        ret=arithmetic.gr_pull(ct.byref(arg))
        if ret:raise ArithmeticError('pricing derivative '+str(ret))
        self.error=np.max(abs(self.sales.sum(0)))
        t2=clock()
        dlogc=np.zeros((N,13))
        buy,s,_,_,_,_,alpha,_=p.micro.T
        b=self.rhs.sum(0)
        for t,sl in enumerate(m.parts):
            ww=self.w*alpha[t]
            diag=(ww*buy[t])@p.C[:,sl]
            wt=s[t]*ww
            for ids in m.firms[t]:
                C=p.C[:,ids].T
                k=ids-sl.start
                A=np.diag(diag[k])-(C*wt)@C.T
                dlogc[ids]=cho_solve(cho_factor(A,check_finite=False),b[ids],check_finite=False)
        dlogc[a.cost<.001]=0
        dlogc/=np.maximum(a.cost,.001)[:,None]
        # Share inversion fixes totals in each car category. Include the
        # tiny residual in their derivative for the numerical linear solve.
        denom=np.r_[np.tile(m.s@m.masks,2),self.w@m.demo[:,:,2:].sum(0)]
        numer=self.ratios.sum(0)
        numer[:8]-=np.tile(m.masks.T@self.sales.sum(0),(2,1))*a.micro[:8,None]
        self.G=np.vstack([m.Zd.T@self.dd/m.N,m.Zs.T@dlogc/m.N,-numer/denom[:,None]])
        if verbose:print('price timings',t1-start,t2-t1,clock()-t2,'share derivative error',self.error,flush=True)
        return self.G
