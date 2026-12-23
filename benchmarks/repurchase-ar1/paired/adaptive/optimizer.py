"""Opt-in Gauss-Newton search for this benchmark's scaled, profiled GMM problem."""
import numpy as np
from scipy.optimize import lsq_linear
from trust import clock

def update(H, s, y):
    """Positive-definite damped BFGS update in scaled coordinates."""
    p = H @ s
    sy, sp = s @ y, s @ p
    if sp <= 1.e-14:
        return H
    if sy < .2 * sp:
        f = .8 * sp / (sp - sy)
        y = f*y + (1.-f)*p
        sy = s @ y
    H = H + (np.outer(y,y)/sy - np.outer(p,p)/sp)
    return (H+H.T)*.5

class Adaptive:
    def __init__(self, mode, pilot):
        self.mode = mode
        self.ridge = 1. if pilot else .20
        self.mu = self.ridge
        self.cap = 2.05
        self.initial = self.cap
        self.B = None
        self.poor = 0
        self.memory = []
        self.free_intercept=False
        if mode not in ('blend', 'secant', 'local', 'scaled','profile','profile2','profile3',
                        'intercept','short','metric','guarded','wide','balanced'):
            raise ValueError(mode)
        if mode=='secant':
            self.initial, self.cap = 3., 4.

    def stage(self, stage):
        if self.mode not in ('secant','local','blend'):
            if stage=='pilot_search':
                if self.mode=='intercept':
                    self.free_intercept=True
                    self.initial,self.cap=3.,3.
                if self.mode in ('short','wide','balanced'):
                    self.initial,self.cap=1.35,1.35
                if self.mode=='metric':
                    self.initial,self.cap=3.,3.
                    self.ridge=self.mu=3.
            if stage=='W1':
                self.initial, self.cap = 5., 5.
                if self.mode in ('wide','balanced'):
                    self.initial,self.cap=8.,8.
                    if self.mode=='balanced':
                        self.ridge=self.mu=.45
            if stage=='W2':
                self.ridge = self.mu = .04
                self.initial, self.cap = 4., 4.
                if self.mode!='scaled':
                    # Leave the common inside intercept undamped in W2.
                    self.free_intercept=True
                    self.ridge = self.mu = {'profile2':.5,'profile3':.1}.get(self.mode,.2)

    def refresh(self, J, r, g, s):
        A = 2*J.T@J
        eye = np.eye(len(g))
        if self.free_intercept:
            eye[0,0]=0.
        if self.B is None:
            self.B = A + self.ridge*eye
            self.mix = 1.
        else:
            y = g-self.gradient
            self.B = update(self.B, s, y)
            # If GN overpredicts the drop, retain more secant curvature.
            self.mix = np.clip(1.-abs(1.-self.ratio), .15, .95)
            if self.poor >= 2:
                self.mix = 0.
        self.gradient = g
        self.A = A
        self.eye = eye
        if self.mode!='blend':
            # Rebuild the omitted sum of residual Hessians in the current
            # metric. Each delta J is evaluated at accepted points only.
            if s is not None:
                self.memory.append((s,J-self.previous))
                self.memory=self.memory[-10:]
            self.previous=J
            base=A+min(self.mu,self.ridge)*eye
            self.corrected=base
            for displacement, delta_J in self.memory:
                y=A@displacement+2*(r@delta_J)
                self.corrected=update(self.corrected,displacement,y)
            self.mix = .85 if self.poor < 2 else .25

    def hessian(self):
        if self.mode!='blend':
            return self.mix*self.corrected+(1.-self.mix)*self.B+max(0.,self.mu-self.ridge)*self.eye
        return self.mix*(self.A+self.mu*self.eye) + (1.-self.mix)*self.B

    def observe(self, ratio, accepted):
        self.ratio = ratio
        if not accepted or ratio < .25:
            self.mu = min(1.e4, 4*self.mu)
            self.poor += 1
            self.mix *= .25
        elif ratio > .75:
            self.mu = max(self.ridge*.01, self.mu*.4)
            self.poor = 0

def make_solver(mode, records, handoff=None, reuse=None):
    """Use exactly the original endpoint inversion, centered derivatives and inference."""
    from trust import Trust
    import inspect, textwrap
    source = textwrap.dedent(inspect.getsource(Trust.solve))
    def change(a,b):
        nonlocal source
        if source.count(a) != 1:
            raise RuntimeError("Unexpected benchmark solver source: "+a)
        source = source.replace(a,b)
    change("radius=3.; cap=4.", "policy=Adaptive(mode,raw);policy.stage(stage);radius=policy.initial;cap=policy.cap;s=None")
    start = source.index("if H is None:")
    stop = source.index("accepted=False",start)
    change(source[start:stop],"policy.refresh(J,a.r,g,s)\n        ")
    change("for trial in range(9):","for trial in range(9):\n            H=policy.hessian()")
    change("H=2*J.T@J+np.eye(len(z))","policy.B=2*J.T@J+np.eye(len(z));policy.mix=0.")
    change("if ratio>.02 and np.isfinite(b.q):", """take=bool(np.isfinite(ratio) and ratio>.02 and np.isfinite(b.q))
            records.append(dict(stage=stage,iteration=i,trial=trial,q=float(a.q),kkt=float(k),
                                radius=float(radius),step=float(step),mu=float(policy.mu),
                                mix=float(policy.mix),predicted=float(expected),
                                ratio=float(ratio) if np.isfinite(ratio) else None,accepted=take))
            policy.observe(ratio if np.isfinite(ratio) else -10.,take)
            if take:""")
    if handoff is not None:
        change("if k<.065:", """if k<.065 and stage=='W2' and s is not None:
            policy.refresh(J,a.r,g,s)
            handoff['H']=policy.hessian().copy()
            handoff['z']=a.z.copy()
        if k<.065:""")
    if reuse is not None:
        # A reweighting changes R, not the unweighted moment map. Recompute the
        # new first objective and only reuse if its entire economic state agrees.
        change("D=self.derivatives(a)","""if (i==0 and prev is not None and getattr(self,'_last_endpoint',None) is prev
                and all(np.array_equal(getattr(a,f),getattr(prev,f)) for f in
                        ('z','seed','d','cost','logs','hold','repeat','micro','moments'))):
            D=self._last_D
            self.m.factor=self.s
            self.m.recent=None
            reuse.append(stage)
        else:
            D=self.derivatives(a)""")
        change("D=self.derivatives(a,True)","D=self.derivatives(a,True)\n    self._last_endpoint=a; self._last_D=D.copy()")
    scope = dict(Trust.solve.__globals__,Adaptive=Adaptive,mode=mode,records=records,handoff=handoff,reuse=reuse)
    exec(compile(source,'<adaptive-gn>','exec'),scope)
    if mode=='guarded':
        original=Trust.solve
        def guarded(self,stage,z,prev=None,limit=110):
            solver=scope['solve'] if stage=='W2' else original
            return solver(self,stage,z,prev,limit)
        return guarded
    return scope['solve']
