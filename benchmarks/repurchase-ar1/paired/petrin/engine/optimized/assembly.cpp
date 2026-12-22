#include "../compact/basis.hpp"
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <atomic>
#include <algorithm>
#include <vector>
using namespace std;
namespace overlap {
constexpr int T=13,D=13;
struct Job{
 int n,N,workers;
 const int *ix;
 const double *C,*H,*w,*micro,*L,*B,*D0,*Y,*Z,*taste,*alphas,*prices;
 double *U,*S,*R;
};
struct Work{Job &a; atomic<int> pos{0};};
static void project(void *args,size_t){
 auto &work=*static_cast<Work*>(args);
 auto &a=work.a;
 int n=a.n,N=a.N;
 vector<double> tmp(T*N);
 for(;;){
   int i=work.pos.fetch_add(1,memory_order_relaxed);if(i>=n)break;
   cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,T,N,T,1.,a.L+i*T*T,T,a.D0+i*N,n*N,0.,tmp.data(),N);
   for(int t=0;t<T;t++)copy_n(tmp.data()+t*N,N,a.U+(t*n+i)*N);
 }
}
struct Split { Job &a; double *diag; };
static void assemble_term(void *ctx,size_t column){
 auto &part=*static_cast<Split*>(ctx);
 auto &a=part.a;
 int n=a.n,N=a.N;
 const double wi=a.w[0];
 if(column==0){
   // Products of the product-space Jacobian. Every term is accumulated
   // in the original chronological order. No other worker writes to S.
   fill_n(a.S,N*N,0.);
   for(int t=0;t<T;t++){
     int l=a.ix[t],h=a.ix[t+1],J=h-l;
     cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,J,N,n,wi,a.C+l,N,a.B+t*n*N,N,1.,a.S+l*N,N);
     cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,N,J,n,wi,a.U+t*n*N,N,a.H+l,N,1.,a.S+l,N);
   }
 }else{
   // R uses C, H and U read-only and writes a disjoint buffer. Defer
   // the diagonal correction until S finishes. No other market touches it.
   fill_n(a.R,N*D,0.);
   auto tmp=part.diag;
   fill_n(tmp,N,0.);
   for(int t=0;t<T;t++){
     int l=a.ix[t],h=a.ix[t+1],J=h-l;
     cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,N,D,n,wi,a.U+t*n*N,N,a.Y+t*D,T*D,1.,a.R,D);
     cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,J,D,n,wi,a.C+l,N,a.Z+t*2*D,T*2*D,1.,a.R+l*D,D);
     for(int i=0;i<n;++i){
       auto z=a.alphas+(i*T+t)*3;
       auto c=a.C+i*N,hd=a.H+i*N;
       double b=wi*a.micro[(i*T+t)*8];
       for(int j=l;j<h;j++){
         auto result=a.R+j*D;double y[10];basis::row(a.taste,n,N,i,t,j,y);
         double q=b*hd[j],p=-b*c[j]*a.prices[j];
         tmp[j]+=q;
         for(int d=0;d<6;d++)result[d]+=q*y[d];
         for(int d=0;d<3;d++)result[d+6]+=p*z[d];
         for(int d=6;d<10;d++)result[d+3]+=q*y[d];
       }
     }
   }
 }
}
extern "C" void overlap_assemble(Job *ptr){
 auto &a=*ptr;
 Work work{a};
 auto q=dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0);
 dispatch_apply_f(a.workers,q,&work,project);
 vector<double> tmp(a.N);
 Split two{a,tmp.data()};
 dispatch_apply_f(2,q,&two,assemble_term);
 for(int j=0;j<a.N;j++)a.S[j*a.N+j]+=tmp[j];
}
}
