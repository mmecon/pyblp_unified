"""Small scratch buffers, retaining the previously verified derivative formulas."""
import os
import sys
import resource
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ['PANEL_DER']='compact/sense.dylib'
os.environ['SCHUR_LIB']='compact/math.dylib'
import fast
from batch import Trial,Trust,Accelerated,GMM,Score,US,np,clock,run,Solver

class PackedScore(Score):
    def __init__(self,m):
        self.m=m
        self.n,self.N,self.T=n,N,T=m.n,m.N,m.T
        if (n,N,T)!=(1000,2407,13):raise ValueError('This kernel requires the original Petrin panel')
        self.w=m.w/m.w.sum()
        assert np.all(self.w==self.w[0])
        self.taste=np.r_[np.concatenate([m.nodes,m.fs[:,:,None]],axis=-1).transpose(1,0,2).ravel(),
                           np.c_[m.X,m.masks].ravel()]
        assert self.taste.size==n*T*7+N*9
        self.alpha=np.ascontiguousarray(m.invy.transpose(1,0,2))
        self.B=np.empty((T,n,N));self.p2=np.empty_like(self.B)
        self.Zb=np.empty((n,T,2,13));self.Zy=np.empty((n,T,13))
        self.D0=np.empty_like(self.B);self.Dc=np.empty_like(self.B)
        # Input and output have the same ordering. The native worker uses
        # an independent 13 x 2407 scratch space for one household at a time.
        self.U=self.D0
        self.S=np.empty((N,N));self.R=np.empty((N,13));self.load=[]
        firms=sum(m.firms,[])
        self.order=np.concatenate(firms).astype('i')
        self.offset=np.r_[0,np.cumsum(list(map(len,firms)))].astype('i')
        self.bmarks=np.r_[0,np.cumsum(list(map(len,m.firms)))].astype('i')
        self.demo=np.ascontiguousarray(m.demo.transpose(1,0,2))
        self.cats=np.ascontiguousarray(m.masks)
        self.sales=np.empty((32,N,13));self.rhs=np.empty_like(self.sales)
        self.ratios=np.empty((32,10,13))
    def point(self,a):
        self.z=a.z;self.d=a.d;self.x=a.seed[self.N:].reshape(self.T,self.n)
        p=getattr(self.m,'recent',None)
        if p is None or not (np.array_equal(a.z,p.key) and np.array_equal(a.d,p.d)
                              and np.array_equal(self.x,p.path.T)):
            return super().point(a)
        self.p=p
        self.m.counter['reused_terminal_map']+=1
        self.reverse(p)
        return p
class PackedSolver(Solver):
    def panel(self,z,exit=0.,jobs=8,normalized=True):
        p=super().panel(z,exit,jobs,normalized)
        if normalized and exit==.1:
            p.key=z.copy()
            self.recent=p
        return p
