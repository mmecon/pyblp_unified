#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <atomic>
using namespace std;
namespace small {
struct Projection {
 int n,N,jobs;
 const int *ix;
 const double *Q,*d,*current,*C,*buy,*bgrad;
 double *Dc,*D0;
};
struct Work{ Projection &a;atomic<int> pos{0}; };
static void run(void *raw,size_t){
    Work &w=*static_cast<Work*>(raw);
    auto &a=w.a;
    int N=a.N,n=a.n;
    for(;;){
        int i=w.pos.fetch_add(1,memory_order_relaxed);
        if(i>=n)return;
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,13,N,5,1.,
          a.Q+i*65,5,a.d+i*N,n*N,0.,a.Dc+i*N,n*N);
        for(int t=0;t<13;t++){
           int l=a.ix[t],h=a.ix[t+1];
           auto c=a.C+i*N;
           double b=a.buy[(i*13+t)*8];
           for(int s=0;s<13;s++){
              auto g=a.Dc+(s*n+i)*N;
              auto y=a.D0+(s*n+i)*N;
              if(t==s){
                 for(int j=l;j<h;j++)g[j]+=a.current[i*N+j];
              }
              double v=a.bgrad[(i*13+t)*13+s];
              for(int j=l;j<h;j++)y[j]=b*g[j]+v*c[j];
           }
        }
    }
}
extern "C" void project5(Projection *p){
    Work w{*p};
    dispatch_apply_f(p->jobs,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&w,run);
}
}
