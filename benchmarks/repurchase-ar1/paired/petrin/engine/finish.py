"""Refine the final clustered step at its own weight. Charge the complete parent fit."""
from stable import fast,LocalSolver,Release,ROOT
from rapid import Native
from scipy.optimize import minimize
from fixed_weights import read
from jac import np,clock,sys,json
import os,shutil,csv

def finish(tag,dest):
    old=ROOT/tag
    folder=ROOT/dest;folder.mkdir()
    start=clock()
    t=json.loads((old/'timing.json').read_text())
    if not (t['starts']=='fresh' and all(t['status'])):raise ValueError('Require a full two-stage parent')
    for k in ['pilot_search','pilot','W1']:
        with (old/(k+'.npz')).open('rb') as f,(folder/(k+'.npz')).open('xb') as out:
            shutil.copyfileobj(f,out)
    assert bool(read(folder,'pilot_search').success)
    previous=read(old,'W1')
    first=read(old,'W2')
    m=LocalSolver()
    fast.Score=Native
    g=Release(m,folder)
    g.weight(previous)
    np.testing.assert_array_equal(g.W,first.W)
    g.stage='W2_refinement'
    print('initial objective',first.q,'gradient',first.kkt,flush=True)
    # Whiten the coordinates with the W2 Gauss-Newton approximation.
    J=g.R@(first.G[:,:13]*g.scale)
    C=np.linalg.cholesky(2*J.T@J+.05*np.eye(13))
    P=np.linalg.inv(C.T)
    cur=first
    def objective(u):
        nonlocal cur
        z=first.z+g.scale*(P@u)
        if np.any(z<=g.lower):raise ValueError('non-interior step')
        a=g.one(z,cur,eps=3.e-11,check=True)
        if a.clips:raise ValueError('clipped costs')
        D=g.derivatives(a)
        grad=2*a.r@g.R@D
        cur=a
        print(len(g.logs),'objective',a.q,'K',max(abs(grad)),'time',clock()-start,flush=True)
        return a.q,grad@P
    opt=minimize(objective,np.zeros(13),method='BFGS',jac=True,options=dict(gtol=1.e-4,maxiter=30))
    z=first.z+g.scale*(P@opt.x)
    a=g.one(z,cur,eps=3.e-11,check=True)
    D=g.derivatives(a,True)
    J=np.c_[D/g.scale,-g.A]
    Q,R=np.linalg.qr(g.W@J)
    bread=np.linalg.solve(R,Q.T)@g.W
    V=bread@g.cov(a)@bread.T/m.N
    se=np.sqrt(np.diag(V))
    rank=int(np.linalg.matrix_rank(g.W@J))
    k=g.projected(a,D)
    success=bool(opt.success and k<.001 and rank==38 and not a.clips and min(a.cost)>0
                 and np.isfinite(se).all() and a.q<=first.q)
    g.save('W2',**vars(a),G=J,W=g.W,se=se,cov=V,kkt=k,rank=rank,free=first.free,
           success=success,stage_seconds=float(first.stage_seconds)+clock()-start)
    for name,rows in [('calls',g.history),('derivatives',g.tally)]:
        with (old/(name+'.csv')).open() as before,(folder/(name+'.csv')).open('x') as out:
            w=csv.writer(out)
            w.writerows(csv.reader(before))
            for row in rows:
                w.writerow([row[0],row[1]+t['evals'],*row[2:]])
    with (folder/'refinement.json').open('x') as out:json.dump(g.logs,out,indent=2,allow_nan=False)
    extra=clock()-start
    timing=dict(starts='continuation of fresh fit',parent=tag,original_seconds=t['seconds'],
        refinement_seconds=extra,seconds=t['seconds']+extra,evals=t['evals']+g.evals,
        cycles=t['cycles']+g.total,derivative_maps=t['derivative_maps']+sum(x[4] for x in g.tally),
        failed_trials=t['failed_trials']+g.rejected,status=[bool(previous.success),success],
        optimizer_message=str(opt.message),gradient=k,inside=float(z[0]),inside_se=float(se[0]),
        objective=a.q,exact_W2_weight=True)
    with (folder/'timing.json').open('x') as out:json.dump(timing,out,indent=2,allow_nan=False)
    print(timing,flush=True)
    if not success:raise SystemExit('Refinement did not meet the tight criterion.')
