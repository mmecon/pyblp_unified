"""Fit two clustered GMM steps with the dynamic survey system. No fitted stages are read."""
from score import *
from os import environ
from types import MethodType
from collections import Counter

class Solver(US):
    def __init__(self):
        super().__init__('petrin')
        self.counter=Counter()
        self.factor=None
    def panel(self,z,exit=0.,jobs=8,normalized=True):
        p=super().panel(z,exit,jobs,normalized)
        if self.factor is not None and np.max(np.abs((z-self.factor.z)/self.factor.scale))<self.radius:
            p.fast=self
            p.solve=MethodType(invert,p)
        return p

def invert(p,shares,delta,x,tol=1.5e-10,limit=500,full_tables=False):
    m=p.fast;r=m.factor;n=p.N
    state=np.r_[delta,x.ravel()]
    us=[];ys=[];best=np.inf
    for it in range(1,min(27,limit)+1):
        d=state[:n];X=state[n:].reshape(x.shape)
        pred,diag,rx=p.step(d,X)
        m.counter['newton']+=1
        g=np.log(shares/np.maximum(pred,1.e-300))
        mx=np.max(abs(g));err=max(mx,np.max(abs(rx)))
        if err<tol:
            # Require the original scaled residual as well.
            dx=g/np.maximum(.05,diag/np.maximum(pred,1.e-300))
            for t,sl in enumerate(m.parts):
                u=p.H[:,sl]@dx[sl]
                w=p.weight*p.micro[:,t,1];dh=p.micro[:,t,7]
                ratio=(u@w)/max(1e-20,diag[sl].sum()-(w*dh).sum())
                dx[sl]+=ratio
                rx[t]+=u+ratio*dh
            err=max(err,np.max(abs(dx)),np.max(abs(rx)))
            if err<tol:
                return dict(delta=d.copy(),path=X.copy(),shares=pred,residual=err,cycles=it)
            rx=(p.micro[:,:,4]+p.micro[:,:,5]).T-X
        if err>max(5*best,1.e-6) or mx>1.5 or (it==9 and err>first*.06):break
        if it==1:first=err
        best=min(best,err)
        v=shares-pred
        v-=((rx*p.weight).reshape(-1)@r.U.reshape(-1,n))
        dd=lu_solve(r.lu,v,trans=1,check_finite=False)
        if np.max(abs(dd))>8:break
        for t,sl in enumerate(m.parts):
            rx[t]+=r.p.H[:,sl]@dd[sl]
        change=np.r_[dd,((r.L@rx.T[:,:,None])[:,:,0].T).ravel()]
        if not np.isfinite(change).all():break
        us=(us+[change])[-9:];ys=(ys+[state+change])[-9:]
        if len(us)==1:state=ys[-1]
        else:
            A=np.asarray(us)
            gram=A@A.T
            gram.flat[::len(us)+1]+=max(1.e-31,1.e-13*np.trace(gram))
            c=np.linalg.solve(gram,np.ones(len(us)))
            state=(c/c.sum())@np.asarray(ys)
    m.counter['fallback']+=1
    if err>1.5: d,X=delta,x
    ans=joint13.Panel.solve(p,shares,d,X,tol=tol,limit=limit-it)
    ans['cycles']+=it
    return ans
class Accelerated(GMM):
    def __init__(self,m,out):
        super().__init__(m,out)
        self.s=Score(m);self.s.scale=self.scale
        m.radius=float(environ.get('NEWTON_RADIUS','1.25'))
        self.tally=[];self.logs=[]
    def derivatives(self,a,central=False):
        start=clock();s=self.s
        self.m.factor=None
        s.update(a,h=2.e-6 if central else 1.e-6,central=central)
        self.slopes=s.slopes.copy()*self.scale[:,None]
        J=s.gradient(a)
        D=J*self.scale
        self.m.factor=s
        self.tally.append((self.stage,self.evals,central,clock()-start,1+(26 if central else 13),s.error,*s.load[-1]))
        self.logs.append(dict(stage=self.stage,calls=self.evals,kkt=self.projected(a,D),q=a.q,z=a.z.tolist()))
        if central and environ.get('ENDPOINT_FD','1')=='1':
            ref=GMM.derivatives(self,a,True)
            gap=np.max(abs(2*a.r@self.R@(ref-D)))
            print('endpoint derivative check',self.stage,gap,self.projected(a,D),self.projected(a,ref),flush=True)
            self.logs[-1]['central_gap']=float(gap)
            return ref
        return D

def run(tag,mode='fresh',cls=Accelerated):
    folder=ROOT/tag;folder.mkdir()
    t0=clock()
    m=Solver();g=cls(m,folder)
    if mode!='fresh':raise ValueError('A fresh dynamic pilot is required')
    a=g.solve('pilot_search',m.z0,limit=110)
    g.save('pilot',**vars(a))
    print('pilot',a.q,a.iters,clock()-t0,flush=True)
    stages=[]
    for k in ('W1','W2'):
        g.m.factor=None
        a=g.solve(k,a.z,a,limit=110)
        stages.append(bool(np.load(folder/(k+'.npz'))['success']))
        with (folder/(k+'_derivatives.json')).open('x') as out:json.dump(g.logs,out,indent=2,allow_nan=False)
    with (folder/'calls.csv').open('x') as out:
        w=csv.writer(out);w.writerow(['stage','call','objective','iterations','seconds','cost_floors','share_error','belief_error','tol',*['z'+str(i) for i in range(len(a.z))]])
        w.writerows(g.history)
    with (folder/'derivatives.csv').open('x') as out:
        w=csv.writer(out);w.writerow(['stage','call','central','seconds','maps','share_derivative','ledger','paths','matrix','lu']);w.writerows(g.tally)
    elapsed=clock()-t0
    data=dict(seconds=elapsed,evals=g.evals,cycles=g.total,derivative_maps=sum(x[4] for x in g.tally),failed_trials=g.rejected,
                       starts=mode,status=stages,counters=dict(m.counter),endpoint_fd=environ.get('ENDPOINT_FD','1'))
    with (folder/'timing.json').open('x') as out:json.dump(data,out,indent=2,allow_nan=False)
    print('total',data,flush=True)
