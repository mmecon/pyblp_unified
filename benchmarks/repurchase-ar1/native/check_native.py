"""Public synthetic test. No proprietary inputs or fit checkpoints."""
from joint import Panel, T
import numpy as np


def example(workers):
    rng = np.random.default_rng(815)
    n = 224
    sizes = 3 + np.arange(T)%3
    j = sizes.sum()
    time = np.repeat(np.arange(T),sizes)
    panel = Panel(sizes, 3.+rng.uniform(-.2,.2,j), rng.uniform(0.,.4,j), rng.integers(0,2,j),
                  np.exp(.1*rng.normal(size=(n,3))), rng.uniform(.25,.55,(n,T)),
                  np.ones(n)/n, .1,-.4,1.3,.16,workers)
    sales = (.11+.016*np.cos(.76*time)+.005*np.sin(2.4*time))/np.repeat(sizes,sizes)
    delta = np.log(sales)+3.
    x = np.broadcast_to(np.linspace(-.9,.1,T)[:,None],(T,n)).copy()
    return panel,sales,delta,x


def main():
    panel,shares,d,x = example(7)
    a = panel.solve(shares,d,x)
    np.testing.assert_allclose(a['shares'],shares,rtol=0,atol=1e-10)
    pred,_,rx = panel.step(a['delta'],a['path'])
    assert np.max(abs(rx)) < 1e-9
    assert np.max(abs(np.log(pred)-np.log(shares))) < 1.5e-10
    assert panel.rows[:,5].max()<1.e-10
    assert np.all((a['purchase']>=0)&(a['purchase']<=1))
    print('bounded tables',a['cycles'],'cycles, residual',a['residual'],'fallbacks',panel.fallbacks)
    for count,full in [(7,True),(1,False)]:
        other = example(count)[0]
        b = other.solve(shares,d,x,full_tables=full)
        for key in ('shares','delta','path','purchase'):
            assert a[key].tobytes()==b[key].tobytes(), key
        print('workers',count,'full tables',full,'same solution bits')
    c = panel.solve(shares,a['delta']+.005,a['path']-.005)
    np.testing.assert_allclose(a['delta'],c['delta'],rtol=0,atol=1e-8)
    np.testing.assert_allclose(a['path'],c['path'],rtol=0,atol=1e-8)
    print('perturbed start maximum utility difference',np.max(abs(a['delta']-c['delta'])))


if __name__=='__main__':
    main()
