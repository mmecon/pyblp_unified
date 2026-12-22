"""One factorization per firm at each evaluation, shared with the price Jacobian."""
import stable,fit_tools
from fit_tools import np,cho_solve,cho_factor

def pricing(m,prob,buy,second,alpha,w,check=False):
    cost=m.prices.copy()
    residual=0.
    m.price_cache=None
    factors=[]
    for t,sl in enumerate(m.parts):
        ww=w*alpha[t]
        sales=(w*buy[t])@prob[:,sl]
        diag=(ww*buy[t])@prob[:,sl]
        wt=second[t]*ww
        for ids in m.firms[t]:
            B=prob[:,ids].T
            k=ids-sl.start
            A=np.diag(diag[k])-(B*wt)@B.T
            factor=cho_factor(A,check_finite=False)
            factors.append((ids,factor))
            mk=cho_solve(factor,sales[k],check_finite=False)
            cost[ids]-=mk
            if check:residual=max(residual,np.max(abs(A@mk-sales[k])))
    # Both the panel and the cost vector are fresh in every evaluation.
    # An earlier or rejected trial must never supply a factorization.
    m.price_cache=(prob,cost,factors)
    return cost,residual

def backsolve(score,a,b):
    m=score.m;p=score.p
    result=np.zeros((m.N,13))
    cached=getattr(m,'price_cache',None)
    if cached is not None and cached[0] is p.C and cached[1] is a.cost:
        for ids,factor in cached[2]:
            result[ids]=cho_solve(factor,b[ids],check_finite=False)
    else:
        buy,s,_,_,_,_,alpha,_=p.micro.T
        for t,sl in enumerate(m.parts):
            ww=score.w*alpha[t]
            diag=(ww*buy[t])@p.C[:,sl]
            wt=s[t]*ww
            for ids in m.firms[t]:
                C=p.C[:,ids].T
                k=ids-sl.start
                A=np.diag(diag[k])-(C*wt)@C.T
                result[ids]=cho_solve(cho_factor(A,check_finite=False),b[ids],check_finite=False)
    return result
def install():
    from score import Score
    from reuse_price import gradient
    fit_tools.pricing=pricing
    Score.gradient=gradient
