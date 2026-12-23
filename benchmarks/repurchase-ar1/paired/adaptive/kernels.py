"""Opt-in dynamic benchmark. Keep the existing objective, endpoint and audit."""
import speed, sys, json, inspect, os
import numpy as np
from pathlib import Path
from time import perf_counter as clock
from collections import defaultdict
from speed import load_kernel

import ctypes as ct

root=Path(__file__).resolve().parent
setup0=speed.setup
records=defaultdict(list)
phase='outside'
def record(label,t):
    records[label].append(clock()-t)
def timing(label,fn):
    def call(*args,**kw):
        start=clock()
        result=fn(*args,**kw)
        record(label,start)
        return result
    return call
def inversion(fn):
    def solve(*args,**kw):
        global phase
        old=phase
        if phase=='outside':phase='joint'
        try:return fn(*args,**kw)
        finally:phase=old
    return solve
def install(kernel,options):
    setup0('tileC',['batch','rev1'])
    panel=speed.joint13.Panel
    init=panel.__init__
    newton=speed.stable.NewtonPanel
    native=load_kernel(root/kernel/'panel.dylib')[1] if kernel!='guarded' else None
    def construct(p,*args,**kw):
        init(p,*args,**kw)
        if native is not None:p.kernel=native
        original=p.kernel
        def step(req):
            t=clock()
            code=original(req)
            record(phase+'_native',t)
            return code
        p.kernel=step
    panel.__init__=construct
    panel.solve=inversion(panel.solve)
    panel.step=timing('step',panel.step)
    batch=speed.batch
    for option in options:
        if option.startswith('light'):
            candidate=ct.CDLL(str(root/option/'panel.dylib')).gr_batch
            candidate.argtypes=batch.argtypes
            candidate.restype=batch.restype
            batch=candidate
    speed.batch=timing('five',batch)
    def vector(v,U):
        t=clock()
        out=v.reshape(-1)@U.reshape(-1,U.shape[-1])
        record('forecast_product',t)
        return out
    old=newton.solve
    src=inspect.getsource(old)
    needle='((rx*p.weight).reshape(-1)@r.U.reshape(-1,n))'
    assert src.count(needle)==1
    env=dict(old.__globals__,column_product=vector)
    exec(compile(src.replace(needle,'column_product(rx*p.weight,r.U)'),'<newton-order-preserving>', 'exec'),env)
    newton.solve=inversion(env[old.__name__])
