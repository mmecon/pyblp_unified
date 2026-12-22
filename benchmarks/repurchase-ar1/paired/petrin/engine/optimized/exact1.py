"""Use independent workers for whole product blocks, with fixed arithmetic order."""
import paired,threaded
from stable import joint13

def pool_solve(self,shares,delta,x,tol=1.5e-10,limit=500,full_tables=False):
    if not 0<tol<float('inf') or not isinstance(limit,int) or limit<1:
        raise ValueError('invalid stopping rule')
    return self._solve(shares,delta,x,tol,limit,full_tables,threaded.driver.pool)

def install():
    paired.install()
    threaded.install()
    joint13.Panel.solve=pool_solve
