#include "assembly.cpp"
namespace overlap {
// Finite differences use separate roundings, exactly as with NumPy ufuncs.
struct Change {
  int n,N,workers,minus;
  const int *ix;
  const double *p,*q,*mp,*mq,*eps;
  double *dc,*D;
};
struct Pool{Change &a; atomic<int> pos{0};};
static void compute(void *ptr,size_t){
  auto &work=*static_cast<Pool*>(ptr);
  auto &a=work.a;
  for(;;){
    int i=work.pos.fetch_add(1,memory_order_relaxed);
    if(i>=a.n)return;
    const auto p=a.p+i*a.N,q=a.q+i*a.N;
    auto dc=a.dc+i*a.N;
    double e=a.eps[i],inv=1./e;
    if(!a.D){
        for(int j=0;j<a.N;j++)dc[j]=(q[j]-p[j])/e;
        continue;
    }
    auto D0=a.D+i*a.N;
    for(int t=0;t<13;t++){
       double b=a.mp[(i*13+t)*8],v=a.mq[(i*13+t)*8];
       int l=a.ix[t],h=a.ix[t+1];
       if(a.minus){
         for(int j=l;j<h;j++){
            dc[j]=(dc[j]-(q[j]-p[j])/e)*.5;
            D0[j]=(D0[j]-(q[j]*v-p[j]*b)*inv)*.5;
         }
       }else{
         for(int j=l;j<h;j++){
            dc[j]=(q[j]-p[j])/e;
            D0[j]=(q[j]*v-p[j]*b)*inv;
         }
       }
    }
  }
}
extern "C" void differences(Change *ptr){
  Pool work{*ptr};
  dispatch_apply_f(ptr->workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&work,compute);
}
}
