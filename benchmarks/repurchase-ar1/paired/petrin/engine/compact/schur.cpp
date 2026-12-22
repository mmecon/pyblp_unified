#include "basis.hpp"
#include <Accelerate/Accelerate.h>
#include <vector>
#include <dispatch/dispatch.h>
#include <atomic>
#include <cmath>
#include <algorithm>
using namespace std;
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
 // U_{s,i,j} = sum_r D_{r,i,j} L_{i,r,s}. A row in U is a response of all products.
 for(;;){
   int i=work.pos.fetch_add(1,memory_order_relaxed);if(i>=n)break;
   cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,T,N,T,1.,a.L+i*T*T,T,a.D0+i*N,n*N,0.,tmp.data(),N);
   for(int t=0;t<T;t++)copy_n(tmp.data()+t*N,N,a.U+(t*n+i)*N);
 }
}
extern "C" void assemble(Job *ptr){
 auto &a=*ptr;int n=a.n,N=a.N;
 Work work{a};
 dispatch_apply_f(a.workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&work,project);
 double tmp[N];
 fill_n(a.S,N*N,0.);fill_n(a.R,N*D,0.);
 for(int t=0;t<T;t++){
   int l=a.ix[t],h=a.ix[t+1],J=h-l;
   // These samples have equal integration weights.
   double wi=a.w[0];
   cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,J,N,n,wi,a.C+l,N,a.B+t*n*N,N,1.,a.S+l*N,N);
   cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,N,J,n,wi,a.U+t*n*N,N,a.H+l,N,1.,a.S+l,N);
   cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,N,D,n,wi,a.U+t*n*N,N,a.Y+t*D,T*D,1.,a.R,D);
   cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,J,D,n,wi,a.C+l,N,a.Z+t*2*D,T*2*D,1.,a.R+l*D,D);
   fill(tmp+l,tmp+h,0.);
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
   for(int j=l;j<h;j++)a.S[j*N+j]+=tmp[j];
 }
}

// Differentiate all price markups once, using the common ownership blocks.
struct Pull {
  int n,N,workers;
  const int *ix,*order,*offset,*blockmark;
  const double *C,*H,*w,*micro,*B,*B2,*Z,*Y,*taste,*alphas,*prices;
  const double *Db,*Dx,*Dc,*dd,*da,*covs,*marks,*demo,*cats;
  double *sales,*rhs,*ratios;
};
namespace {
struct Sweep{
 Pull &p;atomic<int> pos{0};
};
void do_pull(void *raw,size_t){
 auto &work=*static_cast<Sweep*>(raw);auto &a=work.p;
 const int n=a.n,N=a.N;
 // Each worker accumulates in a separate product-by-parameter buffer. Block
 // ownership is independent of task order.
 constexpr int NB=32;
 double v[13],step[13],wc[13],du[13];
 double change[330][13];
 for(;;){
   int block=work.pos.fetch_add(1,memory_order_relaxed);if(block>=NB)return;
   double *sa=a.sales+block*N*D,*rhs=a.rhs+block*N*D,*ratio=a.ratios+block*10*D;
   fill_n(sa,N*D,0.);fill_n(rhs,N*D,0.);fill_n(ratio,10*D,0.);
   for(int i=n*block/NB;i<n*(block+1)/NB;i++){
     const double *y=a.taste;
     auto c=a.C+i*N,h=a.H+i*N;
     double w=a.w[i];
     for(int t=0;t<T;t++){
       int nt=i*T+t,l=a.ix[t],r=a.ix[t+1];
       auto mt=a.micro+nt*8,al=a.alphas+nt*3;
       double b=mt[0],s=mt[1],alpha=mt[6];
       auto dy=a.Y+nt*D,db=a.Db+nt*D,ds=a.da+nt*D;
       double *cc=change[0];
       cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,r-l,D,T,1.,a.Dc+i*N+l,n*N,a.Dx+i*T*D,D,0.,cc,D);
       for(int j=l;j<r;j++){
          auto f=change[j-l];
          double x[10];basis::row(y,n,N,i,t,j,x);auto d=a.dd+j*D;double H=h[j],C=c[j];
          for(int k=0;k<D;k++)f[k]+=H*d[k]-C*dy[k];
          for(int k=0;k<6;k++)f[k]+=H*x[k];
          for(int k=0;k<3;k++)f[k+6]-=C*(a.prices[j]*al[k]);
          for(int k=6;k<10;k++)f[k+3]+=H*x[k];
       }
       auto demo=a.demo+nt*4;
       for(int k=0;k<13;k++){
           wc[k]=w*(alpha*ds[k]+((k>=6&&k<9)?al[k-6]*s:0.));
           ratio[8*D+k]+=w*db[k]*demo[2];
           ratio[9*D+k]+=w*db[k]*demo[3];
       }
       for(int firm=a.blockmark[t];firm<a.blockmark[t+1];firm++){
         double mc=0.;
         fill_n(v,D,0.);
         for(int jj=a.offset[firm];jj<a.offset[firm+1];jj++){
           int j=a.order[jj];
           auto f=change[j-l];double mk=a.marks[j];
           mc+=mk*c[j];
           for(int k=0;k<D;k++)v[k]+=mk*f[k];
         }
         for(int k=0;k<D;k++)du[k]=wc[k]*mc+w*alpha*s*v[k];
         for(int jj=a.offset[firm];jj<a.offset[firm+1];jj++){
           int j=a.order[jj];
           auto f=change[j-l];double mk=a.marks[j],C=c[j];
           double *g=sa+j*D,*d=rhs+j*D;
           for(int k=0;k<D;k++){
             step[k]=w*(b*f[k]+db[k]*C);
             g[k]+=step[k];
             double x=alpha*step[k]+((k>=6&&k<9)?w*al[k-6]*C*b:0.);
             d[k]+=x*mk-C*du[k]-w*alpha*s*f[k]*mc-step[k];
           }
           for(int kind=0;kind<4;kind++)if(a.cats[j*4+kind]){
             for(int k=0;k<D;k++){
               ratio[kind*D+k]+=demo[0]*step[k];
               ratio[(kind+4)*D+k]+=demo[1]*step[k];
             }
           }
         }
       }
     }
   }
 }
}
}
extern "C" int gr_pull(Pull *j){
 for(int l=0;l<T;l++)if(j->ix[l+1]-j->ix[l]>330)return 92;
 Sweep w{*j};
 dispatch_apply_f(j->workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&w,do_pull);
 return 0;
}
