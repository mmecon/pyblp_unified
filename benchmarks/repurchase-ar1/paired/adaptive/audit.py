"""Post-timer checks. A successful search need not have reproduced the reference."""
import sys, os, csv, json
from pathlib import Path
import numpy as np
from driver import speed, here
from fixed_weights import read
sys.path.append(os.environ['PKG'])
from verify_fit import capture,REFERENCE
full=here
ref=full/(sys.argv[1]+'_final')

def labels():
    with (full/'carry02_estimates.csv').open() as f:
        names=[row['name'] for row in csv.DictReader(f) if row['stage']=='W1']
    assert len(names)==38 and names[0]=='inside'
    return names

def compare(m,folder,name,rows):
    a=read(folder,name)
    b=read(ref,name)
    g=speed.stable.Release(m,here)
    g.stage=name
    g.weight(None if name=='pilot_search' else read(ref,'pilot' if name=='W1' else 'W1'))
    np.testing.assert_array_equal(g.W,b.W)
    np.testing.assert_array_equal(g.R@b.moments,b.r)
    r=g.R@a.moments
    pars=np.r_[a.z,a.coef]
    control=np.r_[b.z,b.coef]
    assert len(pars)==len(a.se)==38 and len(a.micro)==10
    assert a.success and a.rank==38 and not a.clips and min(a.cost)>0
    assert np.isfinite(a.se).all() and (a.se>0).all()
    gap=abs(pars-control)/b.se
    relative=abs(a.se-b.se)/b.se
    names=labels()
    for i,label in enumerate(names):
        rows.append([name,label,control[i],pars[i],b.se[i],a.se[i],gap[i],relative[i]])
    return dict(q=float(a.q),ref_q=float(b.q),q_same_weight=float(r@r),
                gap_same_weight=float(r@r-b.q),rank=int(a.rank),kkt=float(a.kkt),
                weights_identical=bool(np.array_equal(a.W,b.W)),min_cost=float(min(a.cost)),
                clips=int(a.clips),max_gap_se=float(max(gap)),largest=names[np.argmax(gap)],
                max_relative_se=float(max(relative)),largest_relative_se=names[np.argmax(relative)],
                inside=[float(pars[0]),float(a.se[0]),float(gap[0])],
                max_abs={k:float(np.max(abs(getattr(a,k)-getattr(b,k)))) for k in
                         ('z','coef','se','cov','micro','moments','d','cost','G','W','hold','repeat')},
                count_exact=[int(np.sum(x==y)) for x,y in ((pars,control),(a.se,b.se),(a.micro,b.micro))])

def audit(m,tag):
    folder=here/(tag+'_final')
    actual=capture(here,tag)
    expected=json.loads(REFERENCE.read_text())
    diff={kind:[k for k in set(actual[kind])|set(expected[kind]) if
                actual[kind].get(k)!=expected[kind].get(k)] for kind in actual}
    timer=json.loads((folder/'continuous.json').read_text())
    stats=json.loads((folder/'timing.json').read_text())
    rows=[]
    stages={name:compare(m,folder,name,rows) for name in ('pilot_search','W1','W2')}
    with (folder/'calls.csv').open() as f: calls=list(csv.DictReader(f))
    with (folder/'derivatives.csv').open() as f: deriv=list(csv.DictReader(f))
    budgets={}
    for name in (*stages,'W2_refinement'):
        c=[x for x in calls if x['stage']==name]
        d=[x for x in deriv if x['stage']==name]
        budgets[name]=dict(calls=len(c),derivatives=len(d),passes=sum(int(t['iterations']) for t in c),
                           seconds=sum(float(t['seconds']) for t in c+d))
    elapsed=timer['uninterrupted_seconds']
    report=dict(seconds=elapsed,exact=actual==expected,under_60_and_exact=elapsed<60 and actual==expected,
                differences={k:sorted(v) for k,v in diff.items()},stages=stages,budgets=budgets,
                stats=stats,reference=ref.name)
    print(tag,elapsed,report['exact'],stats['evals'],stats['cycles'],len(deriv))
    for k,v in stages.items():
        print(k,'K',v['kkt'],'dQ',v['gap_same_weight'],'max SE units',v['max_gap_se'],
              v['largest'],'SE relative',v['max_relative_se'],'micro',v['max_abs']['micro'])
    with (here/(tag+'_audit.json')).open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
    with (here/(tag+'_estimates.csv')).open('x') as out:
        w=csv.writer(out)
        w.writerow(['stage','name','reference','candidate','SE_reference','SE_candidate',
                    'absolute_gap_in_ref_SE','relative_SE_gap'])
        w.writerows(rows)

if __name__=='__main__':
    assert capture(full,sys.argv[1])==json.loads(REFERENCE.read_text())
    speed.setup('tileC',['batch','rev1'])
    speed.fast.Score=speed.stable.Low
    model=speed.stable.LocalSolver()
    for arg in sys.argv[1:]:
        audit(model,arg)
