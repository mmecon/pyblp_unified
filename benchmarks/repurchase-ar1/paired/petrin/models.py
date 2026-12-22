"""Fully observed US menus, with explicit identifying assumptions for household paths."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyblp
from scipy.special import logsumexp
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from time import perf_counter as clock
import joint13

HERE=Path(__file__).resolve().parent
static=HERE
DAT=Path(pyblp.__file__).parent/'data'
def panels(a,p,cols):
    return a[cols].to_numpy(dtype=float).reshape(len(p.years),p.n,len(cols))
def mat(x,keys):return x[keys.split()].to_numpy(dtype=float)
class US:
    def __init__(self,name,link='matched'):
        assert name=='petrin'
        self.name=name
        self.link=link
        self.blp=name=='blp'
        self.p=p=pd.read_csv(DAT/(name+'_products.csv'))
        self.a=a=pd.read_csv(DAT/(name+'_agents.csv'))
        self.years,self.sizes=np.unique(p.market_ids,return_counts=True)
        self.T=T=len(self.years)
        self.N=N=len(p)
        self.n=n=len(a)//T
        assert np.array_equal(np.repeat(self.years,self.sizes),p.market_ids)
        assert np.array_equal(np.repeat(self.years,n),a.market_ids)
        self.ix=np.r_[0,np.cumsum(self.sizes)]
        self.parts=[slice(l,h) for l,h in zip(self.ix,self.ix[1:])]
        self.prices=p.prices.to_numpy()
        self.s=p.shares.to_numpy()
        self.tags=p.firm_ids.to_numpy()
        self.clusters=np.unique(p.clustering_ids,return_inverse=True)[1]
        self.hold=[]
        assert T==13 and n==1000
        ref=dict(np.load(static/'squarem6.npz'))
        self.z0=ref['step2_theta'].ravel()
        self.d0=ref['step2_delta'].ravel()
        self.refmicro=ref['step2_micro_values'].ravel()
        self.refcost=np.exp(ref['step2_tilde_costs'].ravel())
        self.w=a.weights.to_numpy()[:n].copy()
        assert np.all(a.weights.to_numpy()==self.w[0])
        self.X=mat(p,'hpwt space air mpd fwd')
        self.masks=mat(p,'mi sw su pv')
        self.D=np.c_[np.ones(N),self.X,self.masks,mat(p,'pgnp trend trend2')]
        self.S=np.c_[np.ones(N),np.log(mat(p,'hpwt wt mpg')),mat(p,'air fwd trend jp eu'),
                      mat(p,'jp eu')*p.trend.to_numpy()[:,None],np.log(p.q.to_numpy())]
        self.Zd=np.c_[p.filter(regex='^demand_instruments').to_numpy(),self.D]
        self.Zs=np.c_[p.filter(regex='^supply_instruments').to_numpy(),self.S]
        self.pilot=np.array([3.23,4.43,.46,.01,2.58,4.42,7.52,31.13,34.49,.57,.28,.31,.42])
        vals=pd.read_csv(DAT/'petrin_values.csv',index_col=0)['value']
        self.target=vals.loc[[f'E[{k} | {v}]' for k in ('age','fs') for v in ('mi','sw','su','pv')]+['E[new | mid]','E[new | high]']].to_numpy()
        self.binding=joint13
        data=panels(a,self,['nodes'+str(j) for j in range(6)]+['income','fs','age','fv','low','mid','high'])
        idx=np.tile(np.arange(n),(T,1))
        rng=np.random.default_rng(2023)
        if link=='matched':
            # Each 1981 draw is an anchor. Minimize total squared distance in
            # ranks of six tastes, income, family size, age and the fv variate.
            ranks=rankdata(data[:,:,:10],axis=1)/n
            for t in range(1,T):
                idx[t]=linear_sum_assignment(cdist(ranks[0],ranks[t],'sqeuclidean'))[1]
        elif link=='random':
            for t in range(1,T):idx[t]=rng.permutation(n)
        else:assert link=='order'
        assert np.all(np.sort(idx,axis=1)==np.arange(n))
        self.order=idx
        data=data[np.arange(T)[:,None],idx]
        self.nodes=data[:,:,:6]
        self.invy=data[:,:,10:13]/data[:,:,6,None]
        self.fs=np.log(data[:,:,7])*data[:,:,9]
        self.demo=data[:,:,[8,7,11,12]]
        self.firms=[]
        for sl in self.parts:
            self.firms.append([np.where(self.tags[sl]==k)[0]+sl.start for k in np.unique(self.tags[sl])])
    def design_at(self,z):
        if self.blp:
            L=np.zeros((5,5));L[np.tril_indices(5)]=z[:15]
            mu=(self.nodes[0]@L.T)@self.D.T
            alpha=self.invy*z[-1]
        else:
            mu=np.empty((self.n,self.N))
            for t,sl in enumerate(self.parts):
                slopes=self.nodes[t]*z[:6]
                mu[:,sl]=slopes[:,0,None]+slopes[:,1:]@self.X[sl].T+self.fs[t,:,None]*(self.masks[sl]@z[9:])[None,:]
            alpha=self.invy@z[6:9]
        return mu,alpha
    def ratios(self,p,buy,w):
        if self.blp:return np.empty(0)
        num=np.zeros(10);den=np.zeros(10)
        for t,sl in enumerate(self.parts):
            d=self.demo[t]
            own=(p[:,sl]@self.masks[sl])*buy[t,:,None]
            num[:8]+=((d[:,:2].T*w)@own).ravel()
            den[:8]+=np.tile(w@own,2)
            num[8:]+=(w*buy[t])@d[:,2:]
            den[8:]+=w@d[:,2:]
        return num/den
    def logit(self,z,d,w):
        mu,a=self.design_at(z)
        buys=np.empty((self.T,self.n));path=np.empty_like(buys)
        prob=np.empty_like(mu)
        shares=np.zeros(self.N)
        for t,sl in enumerate(self.parts):
            v=mu[:,sl]+d[sl]-a[t,:,None]*self.prices[sl]
            y=logsumexp(v,1)
            path[t]=y
            buys[t]=np.exp(y-np.logaddexp(y,0))
            prob[:,sl]=np.exp(v-y[:,None])
            shares[sl]=(w*buys[t])@prob[:,sl]
        return shares,path,self.ratios(prob,buys,w)
    def panel(self,z,exit=0.,jobs=8,normalized=True):
        mu,alpha=self.design_at(z)
        return self.binding.Panel(self.sizes,self.prices,mu,alpha.T,self.w/self.w.sum() if normalized else self.w,exit,jobs)
    def init(self,z,w):
        d=self.d0.copy() if np.array_equal(z,self.z0) else np.concatenate([np.log(self.s[l]/(w.sum()-self.s[l].sum())) for l in self.parts])
        _,x,_=self.logit(z,d,w)
        return d,x+9*np.logaddexp(x,0).mean(0)
