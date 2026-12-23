"""Small deterministic tests. Full-fit identity is a separate, stricter check in audit.py."""
import contextlib, io, unittest
import numpy as np
from types import SimpleNamespace
from driver import Trust,make_solver
from optimizer import Adaptive,update,clock

class Toy:
    def __init__(self):
        self.m=SimpleNamespace(factor=None,N=10)
        self.lower=np.array([0.,-np.inf])
        self.scale=np.ones(2)
        self.A=np.eye(3)[:,2:]
        self.W=self.R=np.eye(3)
        self.t0=clock()
        self.total=self.evals=self.rejected=0
        self.central=0
    def weight(self,prev): pass
    def one(self,z,prev=None,eps=3.e-9,check=False):
        self.evals+=1
        if self.evals==2:
            raise ArithmeticError('simulated invalid trial')
        assert z[0]>=0.
        r=np.r_[z-[.35,1.5],0.]
        return SimpleNamespace(z=z,r=r,q=r@r,cost=np.ones(1),clips=0,coef=np.zeros(1))
    def derivatives(self,a,central=False):
        if central:self.central+=1
        return np.eye(3)[:,:2]
    def projected(self,a,D):
        return max(abs(2*(a.r@D)))
    def cov(self,a):
        return np.eye(3)
    def save(self,stage,**data):
        self.endpoint=data

class TestAdaptive(unittest.TestCase):
    def test_curvature(self):
        B=np.eye(3)
        s=np.array([1.,2.,3.])
        for y in (s,-s,2*s):
            B=update(B,s,y)
            np.testing.assert_array_equal(B,B.T)
            self.assertGreater(min(np.linalg.eigvalsh(B)),0.)
        np.testing.assert_allclose(B@s,2*s)
    def test_all_stages(self):
        for mode in ('blend','secant','local','scaled','profile','profile2','profile3',
                     'short','metric','intercept','guarded','wide','balanced'):
            for stage in ('pilot_search','W1','W2'):
                g=Toy()
                records=[]
                with contextlib.redirect_stdout(io.StringIO()):
                    result=make_solver(mode,records)(g,stage,np.array([1.,-1.]))
                self.assertEqual(g.rejected,1)
                self.assertEqual(g.central,1)
                self.assertTrue(g.endpoint['success'])
                self.assertLess(g.endpoint['kkt'],.065)
                self.assertEqual(g.endpoint['rank'],3)
                np.testing.assert_array_equal(g.endpoint['se'],np.sqrt(np.full(3,.1)))
                if mode=='guarded' and stage!='W2':
                    self.assertFalse(records)
                else:
                    self.assertFalse(records[0]['accepted'])
                    self.assertTrue(records[-1]['accepted'])
                    self.assertLess(records[1]['radius'],records[0]['radius'])
    def test_intercept_damping(self):
        p=Adaptive('profile',False)
        p.stage('W2')
        p.refresh(np.eye(2),np.ones(2),np.ones(2),None)
        np.testing.assert_allclose(p.hessian(),np.diag([2.,2.2]))
        p.observe(-2.,False)
        self.assertGreater(p.mu,.2)
        self.assertLess(p.mix,.85)
    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            Adaptive('typo',True)
    def test_refinement_handoff(self):
        state={}
        f=make_solver('profile',[],state)
        with contextlib.redirect_stdout(io.StringIO()):
            g=Toy()
            f(g,'W1',np.array([.5,0.]))
            self.assertFalse(state)
            a=f(g,'W2',np.array([.5,0.]))
        np.testing.assert_array_equal(a.z,state['z'])
        np.linalg.cholesky(state['H'])
    def test_derivative_reuse_requires_the_same_state(self):
        class Panel(Toy):
            s=object()
            bump=0.
            def one(self,*args,**kwargs):
                a=super().one(*args,**kwargs)
                a.seed=a.d=a.logs=a.hold=a.repeat=a.micro=a.moments=a.r.copy()
                a.seed=a.seed+self.bump
                return a
        reused=[]
        f=make_solver('short',[],None,reused)
        g=Panel()
        with contextlib.redirect_stdout(io.StringIO()):
            pilot=f(g,'pilot_search',np.array([.5,0.]))
            first=f(g,'W1',pilot.z,pilot)
            g.bump=1.e-14
            f(g,'W2',first.z,first)
        self.assertEqual(reused,['W1'])
        self.assertEqual(g.central,3)
if __name__=='__main__':unittest.main()
