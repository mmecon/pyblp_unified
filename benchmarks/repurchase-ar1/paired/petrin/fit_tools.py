"""Supply checks and joint moments for dynamic applications of the US data."""
from models import *
from scipy.linalg import block_diag,cho_solve,cho_factor,solve_triangular
from types import SimpleNamespace
import json

def pricing(m,prob,buy,second,alpha,w,check=False):
    cost=m.prices.copy()
    residual=0.
    for t,sl in enumerate(m.parts):
        ww=w*alpha[t]
        sales=(w*buy[t])@prob[:,sl]
        diag=(ww*buy[t])@prob[:,sl]
        wt=second[t]*ww
        for ids in m.firms[t]:
            B=prob[:,ids].T
            k=ids-sl.start
            A=np.diag(diag[k])-(B*wt)@B.T
            mk=cho_solve(cho_factor(A,check_finite=False),sales[k],check_finite=False)
            cost[ids]-=mk
            if check:residual=max(residual,np.max(abs(A@mk-sales[k])))
    return cost,residual

def static_check(m):
    mu,alpha=m.design_at(m.z0)
    prob=np.empty_like(mu)
    buy=np.empty_like(alpha)
    shares=np.empty(m.N)
    for t,sl in enumerate(m.parts):
        v=m.d0[sl]+mu[:,sl]-m.prices[sl]*alpha[t,:,None]
        y=logsumexp(v,1);buy[t]=np.exp(y-np.logaddexp(y,0))
        prob[:,sl]=np.exp(v-y[:,None]);shares[sl]=(m.w*buy[t])@prob[:,sl]
    mi=m.ratios(prob,buy,m.w)
    costs,res=pricing(m,prob,buy,buy*buy,alpha,m.w,True)
    check=dict(share=float(np.max(abs(shares-m.s))),micro=None if m.blp else float(np.max(abs(mi-m.refmicro))),
               cost=float(np.max(abs(np.maximum(costs,.001)-m.refcost))),min_cost=float(costs.min()),foc=float(res))
    return check

def evaluate(m,z,seed=None,eps=1.5e-10,exit=.1,jobs=8,normalized=True,check=False,limit=180):
    t0=clock()
    p=m.panel(z,exit,jobs,normalized)
    if seed is None:d,x=m.init(z,p.weight)
    else:d,x=seed[:m.N],seed[m.N:].reshape(m.T,m.n)
    solved=p.solve(m.s,d,x,tol=eps,limit=limit)
    d,x=solved['delta'],solved['path']
    buy,second,age,rep,iv,wait,alpha,den=p.micro.T
    gap=float(np.max(abs(solved['shares']-m.s)))
    path_gap=float(abs(x-iv-wait).max())
    bellman=float(p.rows[:,5].max())
    if not (solved['residual']<eps and gap<eps and path_gap<eps*25 and bellman<1e-9):
        raise ValueError(('invalid fixed point',gap,path_gap,bellman))
    hold=12*(age@p.weight)/np.maximum(rep@p.weight,1e-40)
    repeat=(rep@p.weight)/(buy@p.weight)
    micro=m.ratios(p.C,buy,p.weight)
    t1=clock()
    cost,foc=pricing(m,p.C,buy,second,alpha,p.weight,check)
    clipped=cost<.001
    logs=np.log(np.maximum(cost,.001))
    moments=np.r_[(m.Zd.T@d)/m.N,(m.Zs.T@logs)/m.N,m.target-micro]
    assert np.isfinite(moments).all()
    return SimpleNamespace(seed=np.r_[d,x.ravel()],d=d,logs=logs,cost=cost,hold=hold,repeat=repeat,micro=micro,
          moments=moments,z=z.copy(),foc=foc,clips=int(clipped.sum()),iters=solved['cycles'],gap=gap,path_gap=path_gap,
          bellman=bellman,fallbacks=p.fallbacks,residual=float(solved['residual']),inversion=t1-t0,seconds=clock()-t0)
