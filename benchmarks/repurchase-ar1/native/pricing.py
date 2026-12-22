"""Optional per-period markups given a solved purchase panel.

Hold the incoming stocks and expected future utilities fixed for a surprise
change in the current price. The price derivative vector is with respect
to the price with which the firm earns revenue, including any price wedge.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def markups(panel, solution, firms, payment_derivative, workers=None):
    """Return markups in product order, without computing extra elasticities.

    Supply a partition of local product indices into firms for each period.
    Recompute the final map so prior calls to panel.step cannot leave old buffers.
    Use a single caller per panel. Workers only read the resulting arrays.
    """
    T = len(panel.ix)-1
    g = np.ascontiguousarray(payment_derivative, dtype=np.float64)
    if g.shape != (panel.N,) or not np.isfinite(g).all() or np.any(g <= 0):
        raise ValueError('the transformed payment must increase with price')
    jobs = panel.jobs if workers is None else workers
    if not isinstance(jobs, int) or not 1 <= jobs <= 32 or len(firms) != T:
        raise ValueError('invalid worker or period count')
    groups = []
    for period, (l, h) in zip(firms, zip(panel.ix, panel.ix[1:])):
        sets = [np.asarray(index) for index in period]
        if not sets or any(f.ndim != 1 or f.size == 0 or f.dtype.kind not in 'iu' for f in sets):
            raise ValueError('each firm needs local integer indices')
        if not np.array_equal(np.sort(np.concatenate(sets)), np.arange(h-l)):
            raise ValueError('firms must partition the products within a period')
        groups.append(sets)
    predicted, _, _ = panel.step(solution['delta'], solution['path'])
    np.testing.assert_allclose(predicted, solution['shares'], atol=1e-10, rtol=0)

    def period(t):
        l, h = panel.ix[t:t+2]
        C = panel.C[:,l:h].T
        p = panel.micro[:,t,0]
        second = panel.micro[:,t,1]
        alpha = panel.micro[:,t,6]
        w = panel.weight
        W = w*alpha
        sales = C@(p*w)
        diag = C@(p*W)
        wt = second*W
        x = np.empty(h-l)
        for f in groups[t]:
            B = C[f]
            K = np.diag(diag[f])-(B*wt)@B.T
            x[f] = cho_solve(cho_factor(K), sales[f]/g[l:h][f])
        return x

    if jobs == 1:
        return np.concatenate([period(t) for t in range(T)])
    with ThreadPoolExecutor(max_workers=min(jobs, T)) as pool:
        return np.concatenate(list(pool.map(period, range(T))))
