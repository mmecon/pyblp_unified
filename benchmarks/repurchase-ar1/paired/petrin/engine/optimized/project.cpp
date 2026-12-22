#include "assembly.cpp"
namespace overlap {
// Consume the household's temporary shares while they are still local.
// No addition is moved across the time index of a dot product.
struct Project{
 int n,N,jobs;
 const int *ix;
 const double *Q,*d,*current,*C,*buy,*bgrad;
 double *Dc,*U;
 const double *L;
};
struct Pack{Project &a; atomic<int> pos{0};};
static void one(void *ptr,size_t){
    auto &w=*static_cast<Pack*>(ptr);
    auto &a=w.a;
    int N=a.N,n=a.n;
    vector<double> tmp(T*N);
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
              auto y=tmp.data()+s*N;
              if(t==s){
                 for(int j=l;j<h;j++)g[j]+=a.current[i*N+j];
              }
              double v=a.bgrad[(i*13+t)*13+s];
              for(int j=l;j<h;j++)y[j]=b*g[j]+v*c[j];
           }
        }
        cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,T,N,T,1.,a.L+i*T*T,T,tmp.data(),N,0.,a.U+i*N,n*N);
    }
}
extern "C" void fused_project(Project *p){
    Pack w{*p};
    dispatch_apply_f(p->jobs,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&w,one);
}
extern "C" void remaining(Job *ptr){
 auto &a=*ptr;
 vector<double> tmp(a.N);
 Split two{a,tmp.data()};
 dispatch_apply_f(2,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&two,assemble_term);
 for(int j=0;j<a.N;j++)a.S[j*a.N+j]+=tmp[j];
}
}
