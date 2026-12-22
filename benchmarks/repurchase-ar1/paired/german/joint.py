"""Optional Apple Silicon joint solver for twelve periods of repeat purchases.

Inputs describe one panel. This model has a fixed discount of .90 and a
household exit probability. It is separate from the small no-exit fixture.
"""
import ctypes as ct
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from pyblp.markets.dynamic_panel import fit_ar1, build_grids

T = 12
ST = SimpleNamespace(grid_points=25,grid_sds=4.,grid_extension=1.,discount_factor=.9)
NODES, WT = np.polynomial.hermite_e.hermegauss(15)
WT = WT / WT.sum()


class Args(ct.Structure):
    _fields_ = [(k,ct.c_int) for k in ('n','jobs','N','flags')] + [
        (k,ct.c_void_p) for k in 'ix z d path nodes wt draws income price range sport weight stats rows C H micro result'.split()]


def array(v, shape):
    a = np.ascontiguousarray(v, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f'expected shape {shape} and finite entries')
    return a


class Panel:
    """Precompute the fixed data for a single parameter vector.

    price is a transformed one-time payment. The three tastes are already
    transformed inside, Sport, and range coefficients for each type. Income
    is in log units. Parameters control price sensitivity, waiting and exit.
    """

    def __init__(self, sizes, price, vehicle_range, sport, tastes, log_income, weights,
                 price_intercept, price_slope, outside_slope, exit_rate, workers=7):
        sizes = array(sizes,(T,))
        if np.any((sizes<1)|(sizes>1024)|(sizes!=np.floor(sizes))):
            raise ValueError('each period needs 1 to 1024 products')
        n = self.n = len(weights)
        N = self.N = int(sizes.sum())
        if not n or n>2**30 or n*N>2**31-1 or not 1<=workers<=32 or not isinstance(workers,int):
            raise ValueError('invalid type, product or worker count')
        self.ix = np.array([0,*np.cumsum(sizes)],dtype=np.int32)
        self.jobs = workers
        self.price = array(price,(N,))
        self.range = array(vehicle_range,(N,))
        self.sport = array(sport,(N,))
        self.draws = array(tastes,(n,3))
        self.income = array(log_income,(n,T))
        self.weight = array(weights,(n,))
        if np.any(self.weight<0) or abs(self.weight.sum()-1)>1e-12 or not 0<=exit_rate<1:
            raise ValueError('invalid integration weights or exit probability')
        self.z = np.zeros(11)
        self.z[[0,2,5,10]] = array([price_intercept,price_slope,outside_slope,exit_rate],(4,))
        if np.max(abs(price_intercept+price_slope*self.income))>680:
            raise ValueError('unstable price sensitivity')
        self.nodes, self.wt = NODES, WT
        self.stats = np.empty(((n+31)//32,2,N))
        self.rows = np.empty((n,6))
        self.C = np.empty((n,N))
        self.H = np.empty_like(self.C)
        self.micro = np.empty((n,T,8))
        self.result = np.empty(n)
        self.fallbacks = 0
        self.kernel = ct.CDLL(str(Path(__file__).with_name('panel.dylib'))).gr_step
        self.kernel.argtypes = [ct.POINTER(Args)]
        self.kernel.restype = ct.c_int

    def step(self,delta,x,full_tables=False):
        self.d = array(delta,(self.N,))
        x = array(x,(T,self.n))
        if max(abs(x).max(),abs(self.d).max())>1e8:
            raise ValueError('invalid state')
        self.path = np.ascontiguousarray(x.T)
        a,r,sd = fit_ar1(x,.95)
        low,step = build_grids(x,a,r,sd,ST)
        self.rows[:,:5] = np.column_stack((a,r,sd,low,step))
        if (step<=0).any() or not np.isfinite(self.rows[:,:5]).all():
            raise ValueError('invalid grid')
        args = Args(self.n,self.jobs,self.N,int(full_tables))
        for key,_ in Args._fields_[4:]:
            field = getattr(self,key)
            setattr(args,key,field.ctypes.data)
        ret = self.kernel(ct.byref(args))
        if ret:
            raise ArithmeticError(f'native map failed with status {ret}')
        self.fallbacks += int(args.flags and not full_tables)
        prediction, diagonal = self.stats.sum(0)
        residual = (self.micro[:,:,4]+self.micro[:,:,5]).T-x
        if not (np.isfinite(prediction).all() and np.isfinite(residual).all()):
            raise ArithmeticError('nonfinite output')
        return prediction, diagonal, residual

    def solve(self,shares,delta,x,tol=1.5e-10,limit=500,full_tables=False):
        if not np.isfinite(tol) or tol<=0 or not isinstance(limit,int) or limit<1:
            raise ValueError("invalid stopping rule")
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import nullcontext
        large = self.jobs>1 and self.n*self.N>=1_000_000
        with (ThreadPoolExecutor(max_workers=min(5,self.jobs)) if large else nullcontext()) as pool:
            return self._solve(shares,delta,x,tol,limit,full_tables,pool)

    def _solve(self,shares,delta,x,tol,limit,full_tables,pool):
        shares = array(shares,(self.N,))
        if (shares<=0).any() or any(shares[l:h].sum()>=1 for l,h in zip(self.ix,self.ix[1:])):
            raise ValueError('shares must be positive with an outside option')
        state = np.r_[array(delta,(self.N,)),array(x,(T,self.n)).ravel()]
        previous = np.inf
        us, ys = [], []
        for iteration in range(1,limit+1):
            d = state[:self.N]
            x = state[self.N:].reshape(T,self.n)
            pred,diag,rx = self.step(d,x,full_tables)
            gap = np.log(shares)-np.log(np.maximum(pred,1e-300))
            dx = gap/np.maximum(.05,diag/np.maximum(pred,1e-300))
            if np.max(abs(gap))<2:
                bounds = list(zip(self.ix,self.ix[1:]))
                def multiply(pair):
                    l,h = pair
                    return self.H[:,l:h] @ dx[l:h]
                products = list((pool.map if pool else map)(multiply,bounds))
                for t,((l,h),u) in enumerate(zip(bounds,products)):
                    w = self.weight*self.micro[:,t,1]
                    dh = self.micro[:,t,7]
                    ratio = (u@w)/max(1e-20,diag[l:h].sum()-(w*dh).sum())
                    dx[l:h] += ratio
                    rx[t] += u+ratio*dh
            dx = np.clip(dx,-10,10)
            error = max(np.max(abs(v)) for v in (gap,dx,rx))
            if error<tol:
                return dict(delta=d.copy(),path=x.copy(),shares=pred,
                            purchase=self.micro[:,:,0].copy(),residual=error,cycles=iteration)
            change = np.r_[dx,(rx+rx.mean(0)*(self.result-1.)).ravel()]
            norm = np.linalg.norm(change)
            if not np.isfinite(norm):
                raise ArithmeticError('nonfinite correction')
            if norm>3*previous:
                us, ys = [], []
            previous = norm
            us = (us + [change])[-12:]
            ys = (ys + [state+change])[-12:]
            if len(us)==1:
                state = ys[-1]
            else:
                r = np.asarray(us)
                gram = r @ r.T
                gram.flat[::len(us)+1] += max(1e-30,np.trace(gram)*1e-13)
                c = np.linalg.solve(gram,np.ones(len(us)))
                state = (c/c.sum()) @ np.asarray(ys)
        raise ArithmeticError('joint solve did not converge')
