"""Trust-region optimization in the space of the 13 nonlinear parameters."""
from fast import *
from scipy.optimize import lsq_linear
class Trust(Accelerated):
    def solve(self,stage,z,prev=None,limit=110):
        start=clock();self.stage=stage
        self.weight(prev)
        raw=stage=='pilot_search'
        self.m.factor=None
        a=self.one(z,prev,eps=3.e-9)
        H=None;ok=False;last=None
        radius=3.; cap=4.
        print(stage,'initial',a.q,'minimum cost',a.cost.min(),flush=True)
        for i in range(limit):
            D=self.derivatives(a)
            J=self.R@D;g=2*(a.r@J)
            k=self.projected(a,D)
            print(stage,i,'Q %.9f K %.5g it %d passes %d radius %.5f time %.2f'%(a.q,k,self.evals,self.total,radius,clock()-self.t0),flush=True)
            if k<.065:
                ok=True;break
            if H is None:
                H=2*J.T@J+np.eye(len(z))*(1. if raw else .20)
            else:
                y=g-last
                p=H@s
                sy=s@y;sp=s@p
                if sp>1.e-14:
                    # Powell damping keeps positive definiteness when a step
                    # crosses a region of negative curvature.
                    if sy<.2*sp:
                        f=.8*sp/(sp-sy)
                        y=f*y+(1.-f)*p;sy=s@y
                    H+=np.outer(y,y)/sy-np.outer(p,p)/sp
                    H=(H+H.T)*.5
            accepted=False
            near=False
            for trial in range(9):
                try:
                    C=np.linalg.cholesky(H+1.e-9*np.eye(len(z))).T
                except np.linalg.LinAlgError:
                    H=2*J.T@J+np.eye(len(z))
                    continue
                inc=lsq_linear(C,-np.linalg.solve(C.T,g),bounds=(np.maximum(-radius,(self.lower-a.z)/self.scale),np.full(len(z),radius)),
                         method='bvls',tol=1.e-12,max_iter=60).x
                expected=-g@inc-.5*inc@H@inc
                if expected<1.e-10:near=True;break
                step=max(abs(inc))
                target=np.maximum(self.lower,a.z+inc*self.scale)
                try:
                    b=self.one(target,a,eps=3.e-9)
                    ratio=(a.q-b.q)/expected
                except (ArithmeticError,ValueError,np.linalg.LinAlgError) as ex:
                    print('trial failed',str(ex)[:100],flush=True);self.rejected+=1;ratio=-10.
                if ratio>.02 and np.isfinite(b.q):
                    s=(b.z-a.z)/self.scale
                    last=g;a=b;accepted=True
                    if ratio<.25:radius=max(.00001,.5*step)
                    elif ratio>.75 and step>.7*radius:radius=min(cap,2*radius)
                    break
                radius=max(.000001,step*max(.12,min(.5,.4/(1.-ratio))))
            if not accepted:ok=k<.15;break
        a=self.one(a.z,a,1.5e-10,True)
        D=self.derivatives(a,True)
        k=self.projected(a,D)
        J=np.c_[D/self.scale,-self.A]
        free=np.r_[a.z>self.lower+1e-7,np.ones(len(a.coef),bool)]
        G=J[:,free];W=self.W;M=W@G
        rank=int(np.linalg.matrix_rank(M))
        bread=np.linalg.pinv(M,rcond=1.e-12)@W
        V=bread@self.cov(a)@bread.T/self.m.N
        se=np.full(len(free),np.nan);se[free]=np.sqrt(np.maximum(0,np.diag(V)))
        sec=clock()-start
        success=bool(ok and k<.2 and rank==sum(free) and a.clips==0 and a.cost.min()>0)
        self.save(stage,**vars(a),G=G,W=W,free=free,rank=rank,cov=V,se=se,success=success,kkt=k,stage_seconds=sec)
        print('endpoint',stage,'converged',success,'Q',a.q,'K',k,'free',sum(free),'rank',rank,'min cost',a.cost.min(),'clipped',a.clips,'seconds',sec,flush=True)
        return a
