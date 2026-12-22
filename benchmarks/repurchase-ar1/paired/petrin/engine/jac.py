"""Linearize the annual repurchase map, then eliminate the 13-by-13 household blocks."""
from estimation import *
import ctypes as ct
import joint13
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parent
lib=ct.CDLL(str(ROOT/os.environ.get('PANEL_DER','sense2.dylib')))
lib.gr_der.argtypes=[ct.c_void_p];lib.gr_der.restype=ct.c_int
def args_for(p):
    arg=joint13.Args(p.n,p.jobs,p.N,0)
    for k,_ in arg._fields_[4:]:setattr(arg,k,getattr(p,k).ctypes.data)
    return arg
class Derivatives:
    def __init__(self,m):
        self.m=m
        assert m.n==1000 and m.N==2407 and m.T==13
        self.n,self.N,self.T=n,N,T=m.n,m.N,m.T
        self.taste=np.empty((n,N,10))
        for t,sl in enumerate(m.parts):
            self.taste[:,sl,0]=m.nodes[t,:,0,None]
            self.taste[:,sl,1:6]=m.nodes[t,:,None,1:]*m.X[None,sl,:]
            self.taste[:,sl,6:]=m.fs[t,:,None,None]*m.masks[None,sl,:]
        self.alpha=np.ascontiguousarray(m.invy.transpose(1,0,2))
        self.B=np.empty((T,n,N));self.p2=np.empty_like(self.B)
        self.Zb=np.empty((n,T,2,13));self.Zy=np.empty((n,T,13))
        self.w=m.w/m.w.sum()
    def reverse(self,p):
        arg=args_for(p)
        d=(ct.c_void_p*7)(ct.addressof(arg),*[v.ctypes.data for v in (self.B,self.Zb,self.Zy,self.p2,self.taste,self.alpha)])
        ret=lib.gr_der(d)
        if ret:raise ArithmeticError('ledger sweep failed '+str(ret))
    def point(self,a):
        self.z=a.z;self.d=a.d;self.x=a.seed[self.N:].reshape(self.T,self.n)
        self.p=p=self.m.panel(a.z,.1)
        p.step(self.d,self.x)
        self.reverse(p)
        return p
