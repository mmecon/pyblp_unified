"""Fail closed unless every non-timing endpoint, evaluation and gradient matches."""
import csv,sys,json
from pathlib import Path
import numpy as np
from compare_runs import compare
here=Path(__file__).resolve().parent
def run(base,tag):
    a=here/base;b=here/tag
    if not (b/('against_'+base+'.json')).exists():compare(base,tag)
    info={}
    for name in ('pilot_search','pilot','W1','W2'):
        with np.load(a/(name+'.npz')) as x,np.load(b/(name+'.npz')) as y:
            assert set(x.files)==set(y.files)
            compare_keys=sorted(set(x.files)-{'seconds','inversion','stage_seconds'})
            for k in compare_keys:
                i=x[k];j=y[k]
                assert i.dtype==j.dtype and i.shape==j.shape and i.tobytes()==j.tobytes(),(name,k)
            info[name]=len(compare_keys)
    def rows(folder,timing,filename):
        with (folder/filename).open() as f:
            return [{k:v for k,v in row.items() if k not in timing} for row in csv.DictReader(f)]
    for filename,timing in [('calls.csv',{'seconds'}),('derivatives.csv',{'seconds','ledger','paths','matrix','lu'})]:
        x=rows(a,timing,filename);y=rows(b,timing,filename)
        assert x==y,filename
        info[filename]=len(x)
    refined=(a/'refinement.json').is_file()
    files=['refinement.json'] if refined else ['W1_derivatives.json','W2_derivatives.json']
    for filename in files:
        assert (a/filename).read_bytes()==(b/filename).read_bytes(),filename
    t1,t2=[json.loads((d/'timing.json').read_text()) for d in (a,b)]
    seconds=[t1.pop('seconds'),t2.pop('seconds')]
    if refined:
        for key in ('parent','original_seconds','refinement_seconds'):
            t1.pop(key)
            t2.pop(key)
    assert t1==t2
    result=dict(baseline=base,repeat=tag,non_time_fields_or_rows=info,
        seconds=seconds,under_300=[s<300 for s in seconds],bitwise_equal_excluding_timing=True)
    print(result)
    with (b/'repeat.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
