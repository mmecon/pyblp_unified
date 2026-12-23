"""Run a fresh fit in a new directory. No saved endpoints are read by this process."""
from pathlib import Path
import sys, os, re, json, time
here=Path(__file__).resolve().parent

import kernels as driver
from kernels import speed
from trust import Trust
from optimizer import make_solver

def run(tag, mode):
    if not __debug__:raise RuntimeError('Assertions required')
    if re.fullmatch('[a-zA-Z0-9_]+',tag) is None:
        raise ValueError(tag)
    dest=here/(tag+'_steps.json')
    if dest.exists() or (here/tag).exists() or (here/(tag+'_final')).exists():
        raise FileExistsError(tag)
    speed.timed.root=speed.stable.ROOT=speed.fast.ROOT=speed.finish.ROOT=here
    driver.install('tileC',['batch','rev1','light3'])
    trace=[]
    handoff=None
    reuse=None
    if mode.endswith('_reuse'):
        reuse=[]
        mode=mode[:-6]
    if mode.endswith('_warm'):
        import handoff as transport
        handoff={}
        transport.install(speed.finish,handoff)
        mode=mode[:-5]
    if mode!='control':
        assert speed.stable.Release.solve is Trust.solve
        Trust.solve=make_solver(mode,trace,handoff,reuse)
    start=os.getloadavg()
    cpu=time.process_time()
    try:
        speed.timed.run(tag)
    finally:
        data=dict(mode=mode,reuse=reuse,warm=handoff is not None,applied=bool(handoff and handoff.get('applied')),
                  load_before=start,load_after=os.getloadavg(),
                  cpu=time.process_time()-cpu,steps=trace,
                  stats={k:[len(l),sum(l)] for k,l in driver.records.items()})
        with dest.open('x') as out:
            json.dump(data,out,indent=2,allow_nan=False)
if __name__=='__main__':
    run(*sys.argv[1:])
