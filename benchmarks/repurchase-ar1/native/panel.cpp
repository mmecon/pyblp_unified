// German full-menu AR(1) benchmark. Keep the project's Bellman equations and interpolation.
#include "bellman.hpp"
#include <dispatch/dispatch.h>
#include <Accelerate/Accelerate.h>
#include <array>
#include <limits>
#include <atomic>

namespace gr {
constexpr int T=12, S=25, NQ=15, L=520, JMAX=1024;
struct Data {
 int n, jobs, N, flags;
 const int *ix;
 const double *z,*d,*path,*nodes,*wt,*draws,*income,*price,*range,*sport,*weight;
 double *stats,*rows,*C,*H,*micro,*result;
};
static inline void transition(double *r, double f, double sd, double low, double step,
                              const double *nodes, const double *wt){
 int idx[NQ];double w[4][NQ];
 for(int j=0;j<NQ;j++){
    double pos=((f+sd*nodes[j])-low)/step;
    int a=(int)floor(max(0.,min((double)(S-2),pos)));
    double t=pos-a;
    double v=((2-t)*t-1)*t*.5,x=((3*t-5)*t*t+2)*.5;
    double y=((4-3*t)*t+1)*t*.5,z=(t-1)*t*t*.5;
    if(t>1){v=z=0.;x=1-t;y=t;}
    if(t<0){v=y=z=0.;x=1.;}
    idx[j]=max(0,min(S-4,a-1));
    if(a==0){w[0][j]=x;w[1][j]=y+v;w[2][j]=z;w[3][j]=0;}
    else if(a==S-2){w[0][j]=0;w[1][j]=v;w[2][j]=x-z;w[3][j]=y+2*z;}
    else {w[0][j]=v;w[1][j]=x;w[2][j]=y;w[3][j]=z;}
 }
 fill_n(r,S,0.);
 for(int k=0;k<4;k++)for(int j=0;j<NQ;j++)r[idx[j]+k]+=wt[j]*w[k][j];
}
struct Curve {
 const Type &type;
 // A small search table accelerates repeated binary searches across a given household.
 int index[2][256];
 double inv[2];
 explicit Curve(const Type &t):type(t) {
    for(int s=0;s<2;s++){
      auto &d=type.dir[s];int i=0;
      inv[s]=255/d.x.back();
      for(int k=0;k<256;k++){
        while(i+1<(int)d.inv.size() && d.x[i+1]*inv[s]<k)i++;
        index[s][k]=i;
      }
    }
 }

 template<int B>
 inline void menu(const double *v,int t,double *res,double *grad) const{
   const Poly *poly[B]; double pos[B],step[B],A[B],D[B];bool outside[B];
   for(int j=0;j<B;j++){
      int s=v[j]>=0;auto &d=type.dir[s];double a=fabs(v[j]);
      outside[j]=a>=d.x.back();
      if(outside[j]){poly[j]=&d.poly[t];pos[j]=step[j]=0;continue;}
      int l=index[s][int(a*inv[s])];
      while(l>0 && d.x[l]>a)--l;
      while(l+1<(int)d.inv.size() && d.x[l+1]<=a)++l;
      step[j]=d.inv[l];pos[j]=(a-d.x[l])*abs(step[j]);
      poly[j]=&d.poly[l*T+t];
   }
   #pragma clang loop unroll(full)
   for(int j=0;j<B;j++){A[j]=poly[j]->c[2*K-1];D[j]=0;}
   #pragma clang loop unroll(full)
   for(int k=2*K-2;k>=0;k--){
    #pragma clang loop unroll(full)
    for(int j=0;j<B;j++){
      double t=k>=K?pos[j]-1:pos[j];
      D[j]=D[j]*t+A[j];A[j]=A[j]*t+poly[j]->c[k];
    }
   }
   for(int j=0;j<B;j++){
      res[j]=A[j];grad[j]=D[j]*step[j];
      if(outside[j])res[j]=type.at(v[j],t,grad[j]);
   }
 }
  template<bool deriv>
 inline double at(double v,int t,double &g) const {
    int s=v>=0;auto &d=type.dir[s];double a=fabs(v);
    if(a>=d.x.back())return type.at(v,t,g);
    int l=index[s][int(a*inv[s])];
    while(l>0 && d.x[l]>a)--l;
    while(l+1<(int)d.inv.size() && d.x[l+1]<=a)++l;
    double step=d.inv[l],u=(a-d.x[l])*abs(step);
    double val=d.poly[l*T+t].at(u,g);
    if(deriv)g*=step;
    return val;
 }
};
struct Ledger {
 double m[L]={},ma[L]={},grid[L],base,step,pre=0,pa=0,age=0,out=0,empty=1,first=0;
 int lo=L,hi=0;
 void init(double x,double h,double k,double left,double right,double mean,const Type& type){
   double p=sm(x),u=sm(x-h);
   for(int yr=0;yr<18;yr++){
     double buy=(1-pre)*p+pre*u;
     double hold=pre*(1-u)+buy,ag=(pa+pre)*(1-u)+buy;
     age=age*(1-p)+k*ag;empty*=1-p;out=out*(1-p)+k*hold;
     pre=(1-k)*hold;pa=(1-k)*ag;
   }
   step=max(.25,(right-left+82.)/(L-1));
   base=(right+left-(L-1)*step)*.5;
   first=mean;double g;
   for(int j=0;j<12;j++){
     double gap=type.at(first,0,g)-h;
     if(abs(gap)<1.e-10)break;
     first-=gap/max(g,.05);
     if(j==11 && abs(gap)>1.e-6)throw 8;
   }
 }
 void deposit(double v,double mass){
   double y=(v-base)*(.25/step);
   if(y<.755||y>(L-4)*.25)throw 4;
   if(mass<1e-23)return;
   y*=4;
   int a=(int)floor(y)-3;
   if(a<0||a>=L-7){int b=a<0?0:L-1;m[b]+=mass;lo=min(lo,b);hi=max(hi,b+1);return;}
   double x=y-(a+3),d[8];d[0]=1;
   for(int j=0;j<7;j++)d[j+1]=d[j]*(x+3-j);
   constexpr double w[8]={-1./5040,1./720,-1./240,1./144,-1./144,1./240,-1./720,1./5040};
   for(int j=7;j>=0;j--){m[a+j]+=mass*w[j]*d[j];mass*=x+3-j;}
   lo=min(lo,a);hi=max(hi,a+8);
 }
};
static void household(const Data &a,int i,double* stats){
 auto z=a.z;const int N=a.N;
 const double *x=a.path+i*T;
 double grid[S],P[S*S],O[T*S],wait[T];
 const double beta=.9,k=z[10],b=beta*(1-k);
 auto m=a.micro+i*T*8;
 auto par=a.rows+i*6;
 const double c=par[0],r=par[1],sd=par[2],low=par[3],step=par[4];
 for(int j=0;j<S;j++){
    grid[j]=low+j*step;
    transition(P+j*S,c+r*grid[j],sd,low,step,a.nodes,a.wt);
 }
 for(int j=0;j<T;j++)transition(O+j*S,c+r*x[j],sd,low,step,a.nodes,a.wt);
 const auto *v=a.draws+3*i;
 double taste=v[0],sport=v[1],range=v[2],weight=a.weight[i];
 Type type;
 if(!(a.flags&1)){
    // Include all observed acquisition utilities and the full eight-bin deposit stencil.
    // The pre-sample inversion is also checked dynamically in Type::at.
    double lo=1e300,hi=-1e300,pad=0;
    for(int t=0;t<T;t++){
       const double base=taste-z[5]*a.income[i*T+t];
       for(int l=a.ix[t];l<a.ix[t+1];l++){
          double val=base+a.range[l]*range+a.sport[l]*sport+a.d[l];
          lo=min(lo,val);hi=max(hi,val);
       }
       if(!t)pad=6*max(.25,(hi-lo+82.)/(L-1));
    }
    type.radius[0]=max(0.,pad-lo);
    type.radius[1]=max(0.,pad+hi);
 }

 type.init(S,T,grid,P,O,beta,b,1.05,wait);
 par[5]=type.err;
 Curve curve(type);
 Ledger book;
 double util[JMAX],G[JMAX],V[JMAX],ev[JMAX],H[JMAX],u[L],q[L];
 double meanBuy=0,meanDh=0;
 for(int t=0;t<T;t++){
    int j0=a.ix[t],j1=a.ix[t+1],J=j1-j0;
    const double income=a.income[i*T+t],alpha=exp(z[0]+z[2]*income);
    double mx=-1e300,mu=0.;
    const double base=taste-z[5]*income;
    for(int j=0;j<J;j++){
      int l=j+j0;
      V[j]=base+a.range[l]*range+a.sport[l]*sport+a.d[l];
    }
    int z0=0;
    for(;z0+4<=J;z0+=4)curve.menu<4>(V+z0,t,H+z0,G+z0);
    for(;z0<J;z0++)H[z0]=curve.at<true>(V[z0],t,G[z0]);
    for(int j=0;j<J;j++){
      int l=j+j0;
      util[j]=H[j]-alpha*a.price[l];
      mx=max(mx,util[j]);mu+=H[j];
    }
    mu/=J;
    for(int j=0;j<J;j++)util[j]-=mx;
    vvexp(ev,util,&J);
    double tot=0.;
    for(int j=0;j<J;j++)tot+=ev[j];
    double y=mx+log(tot),dummy;
    if(!isfinite(y))throw 6;
    if(!t){
      double vmin=V[0],vmax=V[0],mean=0.;
      for(int j=0;j<J;j++){vmin=min(vmin,V[j]);vmax=max(vmax,V[j]);mean+=V[j];}
      book.init(y,mu,k,vmin,vmax,mean/J,type);
    }
    double old=t?type.at(book.first,t,dummy):mu;
    double none=sm(y),pt=sm(y-old);
    double buy=(book.empty+book.out)*none+book.pre*pt;
    double second=(book.empty+book.out)*none*none+book.pre*pt*pt;
    double age=book.age*none+book.pa*pt,rep=book.out*none+book.pre*pt;
    int ll=book.lo,rr=book.hi;
    if(rr>ll){
      for(int j=ll;j<rr;j++)u[j]=curve.at<false>(book.base+book.step*j,t,dummy)-y;
      int len=rr-ll;
      vvexp(q+ll,u+ll,&len);
      for(int j=ll;j<rr;j++){
        double prob=1./(1.+q[j]),mass=book.m[j]*prob;
        buy+=mass;rep+=mass;second+=prob*mass;age+=prob*book.ma[j];
        book.m[j]-=mass;book.ma[j]*=1.-prob;
      }
    }
    double *mt=m+8*t;
    mt[0]=buy;mt[1]=second;mt[2]=age;mt[3]=rep;mt[4]=y;mt[5]=wait[t];mt[6]=alpha;
    book.pre*=1-pt;book.pa=book.pa*(1-pt)+book.pre;
    double w=weight*buy,den=0,inv=1./tot;
    auto cdh=a.H+i*N;auto probs=a.C+i*N;
    for(int j=0;j<J;j++){
      int l=j+j0;double prob=ev[j]*inv,ds=prob*G[j];
      probs[l]=prob;cdh[l]=ds;den+=ds;
      stats[l]+=prob*w;
      stats[N+l]+=ds*w;
      book.deposit(V[j],prob*buy);
    }
    mt[7]=den;meanBuy+=none;meanDh+=den;
    double sum=0.,sa=0.;
    for(int j=book.lo;j<book.hi;j++){
      sum+=book.m[j];book.ma[j]+=book.m[j];sa+=book.ma[j];
      book.m[j]*=1-k;book.ma[j]*=1-k;
    }
    book.age=book.age*(1-none)+k*(sa+book.pa);book.out=book.out*(1-none)+k*(sum+book.pre);
    book.empty*=1-none;book.pre*=1-k;book.pa*=1-k;
 }
 a.result[i]=(1.+9.*meanBuy/T)/(1.+b/(1-b)*meanBuy/T)/max(.05,meanDh/T);
}
struct Run{const Data &a; atomic<int> pos{0},err{0};};
constexpr int BLOCK=32;
static void worker(void* raw,size_t){
    auto &r=*static_cast<Run*>(raw);
    auto &a=r.a;
    try{
       for(;;){
         int start=r.pos.fetch_add(BLOCK);if(start>=a.n)break;
         double *stats=a.stats+2*a.N*(start/BLOCK);
         fill_n(stats,2*a.N,0.);
         for(int i=start;i<min(start+BLOCK,a.n);i++)household(a,i,stats);
       }
    }catch(int code){r.err=code;}catch(...){r.err=11;}
}
extern "C" int gr_step(Data* a){
    if(!a||a->n<=0||a->jobs<1||a->ix[T]!=a->N||a->ix[0]!=0)return 9;
    for(int t=0;t<T;t++)if(a->ix[t+1]<=a->ix[t]||a->ix[t+1]-a->ix[t]>JMAX)return 10;
    Run run{*a};
    dispatch_apply_f(a->jobs,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&run,worker);
    // A Newton trial for the initial holding may exceed the interval predicted above.
    // Rebuild every output from scratch if it does, never extrapolate from a truncated table.
    if(run.err==12 && !(a->flags&1)){
       a->flags|=1;
       return gr_step(a);
    }
    return run.err;
}
}
