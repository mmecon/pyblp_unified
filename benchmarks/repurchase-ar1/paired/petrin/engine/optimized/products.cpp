#include "assembly.cpp"
namespace overlap {
// Isolate the two contributions to each product-price pair. Raw dot
// products are independent of both integration weights and other markets.
struct Products {Job &a;double *diag,*second;atomic<int> next{0};};
static void terms(void *p,size_t worker){
  auto &work=*static_cast<Products*>(p);
  auto &a=work.a;
  if(worker==0){
    Split other{a,work.diag};assemble_term(&other,1);
  }
  int n=a.n,N=a.N;
  for(;;){
    int job=work.next.fetch_add(1,memory_order_relaxed);
    if(job>=2*T)return;
    int t=job/2,l=a.ix[t],M=a.ix[t+1]-l;
    if(!(job%2))
       cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,M,N,n,1.,a.C+l,N,a.B+t*n*N,N,0.,a.S+l*N,N);
    else
       cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,N,M,n,1.,a.U+t*n*N,N,a.H+l,N,0.,work.second+l,N);
  }
}
extern "C" void compute_raw(Job *ptr,double *diag,double *second){
  auto &a=*ptr;
  Products work{a,diag,second};
  dispatch_apply_f(a.workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&work,terms);
}
extern "C" void combine(Job *ptr,double *diag,double *second,double *result,int mode){
  #pragma clang fp reassociate(off) contract(off)
  auto &a=*ptr;
  int N=a.N;
  double wi=a.w[0];
  for(int s=0;s<T;s++)for(int t=0;t<T;t++){
    int left=a.ix[t],right=a.ix[t+1];
    bool initial=s<=t;
    bool use_fma=(mode&(initial?1:2))!=0;
    for(int j=a.ix[s];j<a.ix[s+1];j++){
       auto *r=result+j*N;
       const auto *x=(initial?a.S:second)+j*N;
       const auto *y=(initial?second:a.S)+j*N;
       if(use_fma){
          for(int k=left;k<right;k++)r[k]=__builtin_fma(wi,y[k],wi*x[k]);
       }else{
          for(int k=left;k<right;k++){
             auto l=wi*x[k],u=wi*y[k];
             __asm__("" : "+w"(l),"+w"(u));
             r[k]=l+u;
          }
       }
    }
  }
  for(int j=0;j<N;j++) result[j*N+j]+=diag[j];
}
}
