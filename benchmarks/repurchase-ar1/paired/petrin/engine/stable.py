"""Fresh replication with short-lived panels and shared read-only taste draws."""
import json,os,sys,resource,weakref
from reduced import Low,Counted,PackedSolver,fast,run,joint13,ROOT,np
from jac import US

class NewtonPanel(joint13.Panel):
    solve=fast.invert

class LocalSolver(PackedSolver):
    def panel(self,z,exit=0.,jobs=8,normalized=True):
        # A bound method stored on the instance keeps that panel and its large
        # work arrays alive until Python's cycle collector runs. Use a class
        # method binding and a weak back-reference instead.
        newton=(self.factor is not None and
                np.max(np.abs((z-self.factor.z)/self.factor.scale))<self.radius)
        cls=NewtonPanel if newton else joint13.Panel
        prev=getattr(self,'recent',None)
        cacheable=normalized and exit==.1
        if cacheable and prev is not None and np.array_equal(prev.key,z):
            mu,alpha=prev.draws,prev.income
        else:
            mu,alpha_year=self.design_at(z)
            alpha=alpha_year.T
        p=cls(self.sizes,self.prices,mu,alpha,
              self.w/self.w.sum() if normalized else self.w,exit,jobs)
        if newton:p.fast=weakref.proxy(self)
        if cacheable:
            p.key=z.copy()
            self.recent=p
        return p

class Release(Counted):
    def derivatives(self,a,central=False):
        D=super().derivatives(a,central)
        self.m.recent=None
        return D

def fit(tag,mode):
    fast.Score=Low
    fast.Solver=LocalSolver
    run(tag,mode,cls=Release)
    with (ROOT/tag/'resident.json').open('x') as out:
        json.dump(dict(peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       radius=os.environ.get('NEWTON_RADIUS'),trial=os.environ.get('TRIAL_TOL')),out,indent=2)
