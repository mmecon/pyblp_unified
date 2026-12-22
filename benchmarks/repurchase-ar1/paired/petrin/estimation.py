"""Experimental full two-step GMM, independently fitting all original nonlinear parameters."""
from fit_tools import *
from scipy.optimize import lsq_linear
import sys, csv
class GMM:
    def __init__(self,m,out):
        self.m=m
        self.t0=clock();self.folder=out
        self.evals=0;self.total=0;self.rejected=0
        self.A=block_diag(m.Zd.T@m.D,m.Zs.T@m.S)/m.N
        if not m.blp:
            self.A=np.vstack((self.A,np.zeros((10,self.A.shape[1]))))
        if m.blp:
            self.scale=np.r_[np.repeat(3.,15),10.]
            self.lower=np.full(16,-np.inf)
            self.lower[np.cumsum(np.arange(1,6))-1]=0.
            self.lower[-1]=.001
        else:
            self.scale=np.array([.5,.5,.5,.5,.5,.5,1.,3.,5.,.25,.25,.25,.25])
            self.lower=np.full(13,-np.inf)
            self.lower[6:9]=.001
        self.survey=[]
        if not m.blp:
            c=pd.read_csv(DAT/'petrin_covariances.csv',index_col=0)
            k=[f'E[{j} | {v}]' for j in ('age','fs') for v in ('mi','sw','su','pv')]+['E[new | mid]','E[new | high]']
            self.survey=[m.N*c.loc[k,k].to_numpy()]
        self.history=[]
    def weight(self,prev=None):
        m=self.m
        if prev is None:S=block_diag(m.Zd.T@m.Zd/m.N,m.Zs.T@m.Zs/m.N,*self.survey)
        else:
            S=self.cov(prev)
            # Retain the joint clustered demand-supply covariance.
        self.W=solve_triangular(np.linalg.cholesky(S),np.eye(len(S)),lower=True)
        self.B=np.linalg.pinv(self.W@self.A,rcond=1e-12)@self.W
        self.R=np.sqrt(m.N)*(self.W-(self.W@self.A)@self.B)
        assert np.linalg.matrix_rank(self.W@self.A)==self.A.shape[1]
        print('weight',len(S),abs(self.W@S@self.W.T-np.eye(len(S))).max(),flush=True)
    def cov(self,a):
        m=self.m;d=m.D.shape[1]
        score=np.c_[(a.d-m.D@a.coef[:d])[:,None]*m.Zd,(a.logs-m.S@a.coef[d:])[:,None]*m.Zs]
        g=np.zeros((m.clusters.max()+1,score.shape[1]))
        np.add.at(g,m.clusters,score-score.mean(0))
        return block_diag(g.T@g/m.N,*self.survey)
    def one(self,z,prev=None,eps=3e-9,check=False):
        seed=None if prev is None else prev.seed
        if seed is not None and hasattr(self,'slopes'):
            advance=((z-prev.z)/self.scale)@self.slopes
            if np.max(abs(advance[:self.m.N]))<15.:seed=seed+advance
        try:a=evaluate(self.m,z,seed,eps=eps,check=check,limit=110)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError):
            if prev is None or seed is prev.seed:raise
            a=evaluate(self.m,z,prev.seed,eps=eps,check=check,limit=145)
        a.coef=self.B@a.moments
        a.r=self.R@a.moments;a.q=float(a.r@a.r)
        self.evals+=1;self.total+=a.iters
        self.history.append([self.stage,self.evals,a.q,a.iters,a.seconds,a.clips,a.gap,a.path_gap,eps,*z])
        return a
    def derivatives(self,a,central=False):
        z=a.z
        D=np.empty((len(a.moments),len(z)));L=np.empty((len(z),len(a.seed)))
        h=2e-5 if central else 4e-5
        for j in range(len(z)):
            inc=np.zeros_like(z);inc[j]=h*self.scale[j]
            eps=1.5e-10 if central else 3e-9
            p=self.one(z+inc,a,eps)
            if central and z[j]-inc[j]>=self.lower[j]:
                n=self.one(z-inc,a,eps)
                D[:,j]=(p.moments-n.moments)/(2*h)
                L[j]=(p.seed-n.seed)/(2*h)
            else:
                D[:,j]=(p.moments-a.moments)/h
                L[j]=(p.seed-a.seed)/h
        self.slopes=L
        return D
    def projected(self,a,D):
        j=self.R@D
        g=2*a.r@j
        g[(a.z<=self.lower+1e-7)&(g>0)]=0.
        return float(abs(g).max())
    def save(self,name,**data):
        with (self.folder/(name+'.npz')).open('xb') as f:np.savez_compressed(f,**data)
    def solve(self,stage,z,prev=None,limit=110):
        start=clock();self.stage=stage
        self.weight(prev)
        a=self.one(z,prev)
        D=None;damp=1.;age=0;success=False
        print(stage,'initial',a.q,'clips',a.clips,'mincost',a.cost.min(),flush=True)
        for i in range(limit):
            if D is None or age>=12:
                D=self.derivatives(a);age=0;damp=min(damp,1.e3)
            jac=self.R@D
            k=self.projected(a,D)
            print(stage,i,'Q %.9f K %.5g it %d age %d damp %.4g clip %d seconds %.2f'%(a.q,k,self.evals,age,damp,a.clips,clock()-self.t0),flush=True)
            if age==0 and k<.065:success=True;break
            accepted=False
            for trial in range(10):
                delta=lsq_linear(np.vstack((jac,np.sqrt(damp)*np.eye(len(z)))),np.r_[-a.r,np.zeros_like(z)],
                           bounds=(np.maximum(-2,(self.lower-a.z)/self.scale),np.full(len(z),2.)),
                           method='bvls',tol=1e-12,max_iter=100).x
                expected=a.q-np.linalg.norm(a.r+jac@delta)**2
                if expected<5e-10:break
                u=np.maximum(self.lower,a.z+delta*self.scale)
                try:
                    b=self.one(u,a)
                    rho=(a.q-b.q)/expected
                except (ArithmeticError,ValueError,np.linalg.LinAlgError) as ex:
                    print('trial failed',str(ex)[:110],flush=True);rho=-1.;self.rejected+=1
                if rho>.015 and np.isfinite(b.q):
                    step=(b.z-a.z)/self.scale
                    self.slopes+=np.outer(step,b.seed-a.seed-step@self.slopes)/(step@step)
                    D+=np.outer(b.moments-a.moments-D@step,step)/(step@step)
                    age+=1;a=b;accepted=True
                    damp=max(.00001,damp*(.25 if rho>.72 else .8 if rho>.3 else 2))
                    break
                damp*=5
                if age>0 and trial>=1:break
            if not accepted:
                if age==0:
                    success=k<.15;break
                D=None;age=0
        a=self.one(a.z,a,1.5e-10,True)
        D=self.derivatives(a,True)
        k=self.projected(a,D);success=bool(success and k<.2)
        J=np.c_[D/self.scale,-self.A]
        # Covariance on the free subspace. At active bounds do not report
        # an unconstrained standard error for that coefficient.
        free=np.r_[a.z>self.lower+1e-7,np.ones(len(a.coef),bool)]
        G=J[:,free];W=self.W;M=W@G
        rank=int(np.linalg.matrix_rank(M))
        bread=np.linalg.pinv(M,rcond=1.e-12)@W
        V=bread@self.cov(a)@bread.T/self.m.N
        se=np.full(len(free),np.nan);se[free]=np.sqrt(np.maximum(0,np.diag(V)))
        sec=clock()-start
        self.save(stage,**vars(a),G=G,W=W,free=free,rank=rank,cov=V,se=se,success=success,kkt=k,stage_seconds=sec)
        print('endpoint',stage,'converged',success,'Q',a.q,'K',k,'free',sum(free),'rank',rank,'min cost',a.cost.min(),'clipped',a.clips,'seconds',sec,flush=True)
        return a
