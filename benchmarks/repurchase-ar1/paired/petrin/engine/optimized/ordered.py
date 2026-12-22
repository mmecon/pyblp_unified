"""Price and survey gradients with concurrent per-year products."""
from score import *
def gradient(self,a,verbose=False):
    start=clock()
    p=self.p;m=self.m;n,N,T=self.n,self.N,self.T
    from threaded import driver
    b0,b1=driver.products(self.B,self.p2,self.dd)
    db=b0.transpose(1,0,2)+self.Zb[:,:,0]+self.db@self.dx+p.micro[:,:,0,None]*self.dy
    ds=b1.transpose(1,0,2)+self.Zb[:,:,1]+self.ds@self.dx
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
