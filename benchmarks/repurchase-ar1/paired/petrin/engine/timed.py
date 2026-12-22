"""Fresh dynamic fit plus strict final refinement in one clock, with no reference inputs."""
import gc,json,os,resource,sys,re
from time import perf_counter
import stable
import finish
from pathlib import Path
root=Path(__file__).resolve().parent

def run(tag):
    if re.fullmatch(r'[a-zA-Z0-9_]+',tag) is None:raise ValueError('invalid tag')
    last=tag+'_final'
    if (root/tag).exists() or (root/last).exists():raise FileExistsError(tag)
    os.environ.update(NEWTON_RADIUS='2.1',TRIAL_TOL='5e-5',ENDPOINT_FD='0')
    t0=perf_counter()
    stable.fit(tag,'fresh')
    gc.collect()
    finish.finish(tag,last)
    elapsed=perf_counter()-t0
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    data=json.loads((root/last/'timing.json').read_text())
    assert elapsed>=data['seconds'] and all(data['status'])
    info=dict(uninterrupted_seconds=elapsed,peak_rss=peak,under_five_minutes=elapsed<300,
              pilot_and_clustered_steps=data['original_seconds'],refinement=data['refinement_seconds'],
              timer_overhead=elapsed-data['seconds'],dynamic_start='static SQUAREM only',
              retained_step_gradients=[float(finish.read(root/last,k).kkt) for k in ('W1','W2')])
    with (root/last/'continuous.json').open('x') as out:json.dump(info,out,indent=2,allow_nan=False)
    print('full timer',info,flush=True)
