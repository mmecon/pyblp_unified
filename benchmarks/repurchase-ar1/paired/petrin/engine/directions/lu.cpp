#include <Accelerate/Accelerate.h>
// Factor the Fortran view of S.T. Keep this storage for every trial solve.
// SciPy returns zero-based pivots. LAPACK itself uses indices starting at one.
extern "C" int factor13(int n,double *matrix,int *ipiv){
    int info=0;
    dgetrf_(&n,&n,matrix,&n,ipiv,&info);
    if(info==0)for(int j=0;j<n;j++)ipiv[j]--;
    return info;
}
