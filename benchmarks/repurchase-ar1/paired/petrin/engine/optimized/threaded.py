"""Limit concurrent BLAS to LU. Keep all other reductions in reference order."""
import os,ctypes,atexit
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import ThreadpoolController
import stable,implicit,finish
from score import Score
from scipy.linalg import lu_factor
from time import perf_counter as clock
from contextlib import contextmanager

# Import this module only after stable to load the packed kernels.
class Parallel:
    def __init__(self):
        self.nt=int(os.environ.get('PETRIN_LU_THREADS','5'))
        self.workers=int(os.environ.get('PETRIN_GEMM_THREADS','5'))
        self.control=ThreadpoolController()
        self.single=self.control.limit(limits=1)
        self.omp=[ctypes.CDLL(row['filepath']) for row in self.control.info() if row['internal_api']=='openmp']
        self.pool=ThreadPoolExecutor(max_workers=self.workers,initializer=self.worker_init)
    def worker_init(self):
        for lib in self.omp:
            lib.omp_set_num_threads(1)
    def lu(self,A,overwrite_a,check_finite):
        with self.control.limit(limits=self.nt):
            return lu_factor(A,overwrite_a=True,check_finite=False)
    def blocks(self,a,d):
        # Each market's 1000 by 2407 product is independent. Assign whole
        # matrices, without splitting any dot product or reducing across tasks.
        out=np.empty((a.shape[0],a.shape[1],d.shape[-1]))
        def one(j):
            np.matmul(a[j],d,out=out[j])
        for _ in self.pool.map(one,range(len(a))):pass
        return out
    def products(self,a,b,d):
        return self.blocks(a,d),self.blocks(b,d)
    def close(self):
        self.pool.shutdown()
        self.single.restore_original_limits()
def install():
    global driver
    driver=Parallel()
    atexit.register(driver.close)
    implicit.lu_factor=driver.lu
    from ordered import gradient
    Score.gradient=gradient
