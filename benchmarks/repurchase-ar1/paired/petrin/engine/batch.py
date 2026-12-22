"""Fresh derivative sweeps with a conservative local model and explicit endpoints."""
from trust import *
class Trial(Trust):
    def one(self,z,prev=None,eps=3.e-9,check=False):
        if eps==3.e-9 and self.m.factor is not None and prev is not None:
            move=float(np.linalg.norm((z-prev.z)/self.scale))
            scale=float(environ.get('TRIAL_TOL','0.00005'))
            eps=max(eps,scale*min(1.,move*move))
        return super().one(z,prev,eps,check)
