"""Strict and scaled comparisons for independent optimizations in the same specification."""
from pathlib import Path
import numpy as np
import csv, json, sys
root=Path(__file__).parent
def compare(base,tag):
    folder=root/tag
    previous=root/base
    assert (folder/'timing.json').exists()
    keys={}
    for phase in ('pilot','W1','W2'):
        with np.load(previous/(phase+'.npz')) as p,np.load(folder/(phase+'.npz')) as q:
            fields=sorted(set(p.files)&set(q.files)-{'stage_seconds','inversion','seconds'})
            bits={s:(p[s].shape==q[s].shape and p[s].dtype==q[s].dtype and p[s].tobytes()==q[s].tobytes()) for s in fields}
            gaps={s:float(np.max(abs(p[s]-q[s]))) for s in fields if not bits[s] and p[s].dtype.kind=='f'}
            keys[phase]=dict(bitwise=bits,gaps=gaps)
            print(phase,'bitwise',sum(bits.values()),len(bits),'gaps',gaps)
    def trace(loc):
        return [[v for k,v in row.items() if k!='seconds'] for row in csv.DictReader(open(loc/'calls.csv'))]
    x,y=trace(previous),trace(folder)
    keys['calls']=dict(baseline=len(x),new=len(y),identical=x==y)
    print('calls',keys['calls'])
    keys['control']=base
    with (folder/('against_'+base+'.json')).open('x') as out:json.dump(keys,out,indent=2,allow_nan=False)
