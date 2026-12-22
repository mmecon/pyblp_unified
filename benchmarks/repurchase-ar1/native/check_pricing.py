"""Compare ordered per-firm pricing to dense annual systems on the existing panel."""
import numpy as np
from check_native import example
from pricing import markups


def main():
    panel, shares, d, x = example(7)
    sol = panel.solve(shares, d, x)
    markets = list(zip(panel.ix, panel.ix[1:]))
    firms = [[np.arange(i, h-l, 2) for i in range(2)] for l, h in markets]
    derivative = np.linspace(.6, 1.4, panel.N)
    a = markups(panel, sol, firms, derivative, 1)
    b = markups(panel, sol, firms, derivative, 5)
    np.testing.assert_array_equal(a, b)
    max_gap = 0.
    for t, (l,h) in enumerate(markets):
        m = panel.micro[:,t]
        C = panel.C[:,l:h].T
        d0 = panel.weight*m[:,6]
        D = np.diag(C@(m[:,0]*d0)) - np.einsum('ij,kj,j->ik', C, C, m[:,1]*d0)
        fid = np.arange(h-l)%2
        D *= fid[:,None] == fid[None,:]
        target = np.linalg.solve(derivative[l:h,None]*D, sol['shares'][l:h])
        np.testing.assert_allclose(target, b[l:h], rtol=0., atol=1e-10)
        max_gap = max(max_gap, np.max(abs(target-b[l:h])))
    try:
        markups(panel, sol, [firms[0][:1], *firms[1:]], derivative)
    except ValueError:
        pass
    else:
        raise AssertionError('missing products must fail')
    print('Serial and parallel markups agree. Largest dense gap', max_gap)


if __name__ == '__main__':
    main()
