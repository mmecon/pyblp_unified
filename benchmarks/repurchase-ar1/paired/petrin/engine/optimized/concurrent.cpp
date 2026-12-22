#include "products.cpp"
namespace overlap {
// The old chronological loop adds C'B at year s, U'H at year t and a
// diagonal contribution at the end of the market. At a tie, C'B is first.
// The Accelerate kernel rounds the first multiplication, then uses a fused
// multiply-add for the second contribution. Restore that order explicitly.
static void ordered(void *raw,size_t s){
  #pragma clang fp reassociate(off) contract(off)
  auto &work=*static_cast<Products*>(raw);
  auto &a=work.a;
  const int N=a.N;
  const double w=a.w[0];
  const int l=a.ix[s],h=a.ix[s+1];
  for(int j=l;j<h;j++){
     double* __restrict x=a.S+j*N;
     const double* __restrict y=work.second+j*N;
     for(int k=0;k<l;k++)x[k]=__builtin_fma(w,x[k],w*y[k]);
     for(int k=l;k<N;k++)x[k]=__builtin_fma(w,y[k],w*x[k]);
     x[j]+=work.diag[j];
  }
}
extern "C" void concurrent(Job *ptr,double *extra,int need_projection){
  auto &a=*ptr;
  auto queue=dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0);
  if(need_projection){
    Work project_work{a};
    dispatch_apply_f(a.workers,queue,&project_work,project);
  }
  vector<double> diag(a.N);
  Products work{a,diag.data(),extra};
  dispatch_apply_f(a.workers,queue,&work,terms);
  dispatch_apply_f(T,queue,&work,ordered);
}
}
