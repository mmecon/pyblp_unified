"""Reuse scaled curvature only when refinement starts at the same W2 point."""
import inspect
import numpy as np

def install(finish,handoff):
    fn=finish.finish
    src=inspect.getsource(fn)
    old='options=dict(gtol=1.e-4,maxiter=30)'
    if src.count(old)!=1:
        raise RuntimeError('Unexpected refinement source')
    def options(first,J,P):
        opts=dict(gtol=1.e-4,maxiter=30)
        base=2*J.T@J+.05*np.eye(13)
        if 'z' in handoff and np.array_equal(first.z,handoff['z']):
            H=handoff['H']
            if np.isfinite(H).all() and np.linalg.cond(H)<1e8:
                try:
                    C=np.linalg.cholesky(P.T@(.85*H+.15*base)@P)
                    inv=np.linalg.inv(C)
                except np.linalg.LinAlgError:
                    pass
                else:
                    handoff['applied']=True
                    inverse=inv.T@inv
                    opts['hess_inv0']=.5*(inverse+inverse.T)
        return opts
    env=dict(fn.__globals__,options=options)
    exec(compile(src.replace(old,'options=options(first,J,P)'),'<refinement-preconditioner>','exec'),env)
    finish.finish=env['finish']
