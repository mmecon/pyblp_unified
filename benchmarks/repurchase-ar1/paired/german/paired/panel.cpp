// Twelve-period AR(1) panel. Evaluate independent types and reduce in a fixed order.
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
 struct Cell{ double left,right,step;const Poly *pol; };
 Poly tail[T]={},neg[T]={};
 Cell table[2][512]; int index[2][512];
 double inv[2],hi[2];
 explicit Curve(const Type &t):type(t) {
    for(int s=0;s<2;s++){
      auto &d=type.dir[s];int i=0;
      hi[s]=d.x.back();inv[s]=511/d.x.back();
      if(!s && !type.cut[s])for(int j=0;j<T;j++){
         double slope;
         neg[j].c[0]=type.at(-hi[s],j,slope);
         neg[j].c[1]=-slope;
      }
      if(s && !type.cut[s])for(int j=0;j<T;j++){
         double slope;
         tail[j].c[0]=type.at(hi[s],j,slope);
         tail[j].c[1]=slope;
      }
      for(int k=0;k<512;k++){
        while(i+1<(int)d.inv.size() && d.x[i+1]*inv[s]<k)i++;
        index[s][k]=i;
        if(s)table[s][k]={d.x[i],d.x[i+1],d.inv[i],&d.poly[i*T]};
        if(k==511 && s && !type.cut[s])table[s][k]={hi[s],1.e300,1.,tail};
      }
    }
 }

 template<int B>
 inline void menu(const double *v,int t,double *res,double *grad) const{
   const Poly *poly[B]; double pos[B],step[B];
   #pragma clang loop unroll(full)
   for(int j=0;j<B;j++){
      int key=int(max(0.,min(511.,v[j]*inv[1])));
      auto &c=table[1][key];
      if(__builtin_expect((v[j]>=c.left)&(v[j]<c.right),1)){
         step[j]=c.step;pos[j]=(v[j]-c.left)*c.step;
         poly[j]=c.pol+t;
      }else{
         int s=v[j]>=0;auto &d=type.dir[s];double a=fabs(v[j]);
         if(a>=hi[s]){
           if(type.cut[s])throw 12;
           poly[j]=&tail[t];pos[j]=a-hi[s];step[j]=1.;
           if(!s){poly[j]=&neg[t];step[j]=-1.;}
           continue;
         }
         int l=index[s][int(a*inv[s])];
         while(l>0 && d.x[l]>a)--l;
         while(l+1<(int)d.inv.size() && d.x[l+1]<=a)++l;
         step[j]=d.inv[l];pos[j]=(a-d.x[l])*abs(step[j]);
         poly[j]=&d.poly[l*T+t];
      }
   }
   static_assert(B%2==0);
   float64x2_t y[B/2],dy[B/2],u[B/2],um[B/2],carry[B/2];
   #pragma clang loop unroll(full)
   for(int j=0;j<B;j+=2){
     const auto a=vld1q_f64(poly[j]->c+12),b=vld1q_f64(poly[j+1]->c+12);
     y[j/2]=vzip2q_f64(a,b);
     carry[j/2]=vzip1q_f64(a,b);
     dy[j/2]=vdupq_n_f64(0.);
     u[j/2]=vld1q_f64(pos+j);um[j/2]=vsubq_f64(u[j/2],vdupq_n_f64(1.));
   }
   #pragma clang loop unroll(full)
   for(int k=12;k>=0;k--){
     #pragma clang loop unroll(full)
     for(int j=0;j<B;j+=2){
       const int h=j/2;
       auto r=(k>=K?um[h]:u[h]);auto c=carry[h];
       if(k&1){
         auto a=vld1q_f64(poly[j]->c+k-1),b=vld1q_f64(poly[j+1]->c+k-1);
         c=vzip2q_f64(a,b);carry[h]=vzip1q_f64(a,b);
       }
       dy[h]=vfmaq_f64(y[h],dy[h],r);
       y[h]=vfmaq_f64(c,y[h],r);
     }
   }
   #pragma clang loop unroll(full)
   for(int j=0;j<B;j+=2){
       vst1q_f64(res+j,y[j/2]);vst1q_f64(grad+j,vmulq_f64(dy[j/2],vld1q_f64(step+j)));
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
 // Interpolate two acquisitions together. Preserve product order even
 // when the two eight-bin stencils overlap.
 template<bool simple> __attribute__((always_inline)) inline void pair(const double *v,const double *prob,double buy){
    const auto mass=vmulq_n_f64(vld1q_f64(prob),buy);
    auto q=simple?vsubq_f64(vld1q_f64(v),vdupq_n_f64(base)):vdivq_f64(vmulq_n_f64(vsubq_f64(vld1q_f64(v),vdupq_n_f64(base)),.25),vdupq_n_f64(step));
    if(vminvq_f64(mass)<1e-23||(!simple&&(vminvq_f64(q)<.755||vmaxvq_f64(q)>=(L-4)*.25))){
      deposit(v[0],mass[0]);deposit(v[1],mass[1]);return;
    }
    auto y=vmulq_n_f64(q,4.);
    auto cell=vcvtq_s64_f64(y);
    auto x=vsubq_f64(y,vcvtq_f64_s64(cell));
    int a=(int)cell[0]-3,b=(int)cell[1]-3;
    constexpr double w[8]={-1./5040,1./720,-1./240,1./144,-1./144,1./240,-1./720,1./5040};
    float64x2_t d[8],suffix[8],al[8],ar[8];
    d[0]=vdupq_n_f64(1.);suffix[7]=mass;
    #pragma clang loop unroll(full)
    for(int j=0;j<7;j++){
      d[j+1]=vmulq_f64(d[j],vaddq_f64(x,vdupq_n_f64(3.-j)));
      suffix[6-j]=vmulq_f64(suffix[7-j],vaddq_f64(x,vdupq_n_f64(j-4.)));
    }
    // Keep the first suffix rounded before applying the first weight. These
    // groupings replicate scalar deposition on the reference Apple Clang build.
    __asm__("" : "+w"(suffix[0]));
    #pragma clang loop unroll(full)
    for(int j=0;j<8;j++){
       if(j==0||j==2||j==3){al[j]=suffix[j];ar[j]=vmulq_n_f64(d[j],w[j]);}
       else{al[j]=vmulq_n_f64(suffix[j],w[j]);ar[j]=d[j];}
    }
    #pragma clang loop unroll(full)
    for(int j=0;j<8;j+=2){
       vst1q_f64(m+a+j,vfmaq_f64(vld1q_f64(m+a+j),vzip1q_f64(al[j],al[j+1]),vzip1q_f64(ar[j],ar[j+1])));
    }
    #pragma clang loop unroll(full)
    for(int j=0;j<8;j+=2){
       vst1q_f64(m+b+j,vfmaq_f64(vld1q_f64(m+b+j),vzip2q_f64(al[j],al[j+1]),vzip2q_f64(ar[j],ar[j+1])));
    }
    lo=min(lo,min(a,b));hi=max(hi,max(a,b)+8);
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
static void household(const Data &a,int i,double* __restrict stats){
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
 // One buffer per dispatch thread. Clear all numerical state, retaining
 // allocation capacity alone. The retry after status 12 takes the full grid.
 static thread_local Type type;
 for(int k=0;k<2;k++){
     type.radius[k]=1.e300;type.cut[k]=false;
     auto &d=type.dir[k];d.poly.clear();d.x.clear();d.inv.clear();
 }
 type.err=0.;
 double lower=-1e300,upper=1e300;
 double acquired[T*JMAX];
 if(!(a.flags&1)){
    // Include all observed acquisition utilities and the full eight-bin deposit stencil.
    // The pre-sample inversion is also checked dynamically in Type::at.
    double lo=1e300,hi=-1e300,pad=0;
    for(int t=0;t<T;t++){
       const double base=taste-z[5]*a.income[i*T+t];
       int l=a.ix[t],last=a.ix[t+1];
       float64x2_t low[4],high[4];
       for(int k=0;k<4;k++){low[k]=vdupq_n_f64(lo);high[k]=vdupq_n_f64(hi);}
       for(;l+8<=last;l+=8){
         #pragma clang loop unroll(full)
         for(int k=0;k<4;k++){
            const int j=l+2*k;
            auto val=vfmaq_n_f64(vdupq_n_f64(base),vld1q_f64(a.range+j),range);
            val=vfmaq_n_f64(val,vld1q_f64(a.sport+j),sport);
            val=vaddq_f64(val,vld1q_f64(a.d+j));
            vst1q_f64(acquired+j,val);
            low[k]=vminq_f64(low[k],val);high[k]=vmaxq_f64(high[k],val);
         }
       }
       lo=vminvq_f64(vminq_f64(vminq_f64(low[0],low[1]),vminq_f64(low[2],low[3])));
       hi=vmaxvq_f64(vmaxq_f64(vmaxq_f64(high[0],high[1]),vmaxq_f64(high[2],high[3])));
       for(;l<last;l++){
          double val=base+a.range[l]*range+a.sport[l]*sport+a.d[l];
          acquired[l]=val;lo=min(lo,val);hi=max(hi,val);
       }
       if(!t)pad=6*max(.25,(hi-lo+82.)/(L-1));
    }
    lower=lo;upper=hi;
    type.radius[0]=max(0.,pad-lo);
    type.radius[1]=max(0.,pad+hi);
 }

 type.init(S,T,grid,P,O,beta,b,1.05,wait);
 par[5]=type.err;
 Curve curve(type);
 Ledger book;
 double util[JMAX],G[JMAX],ev[JMAX],H[JMAX],u[L],q[L];
 double meanBuy=0,meanDh=0;
 for(int t=0;t<T;t++){
    int j0=a.ix[t],j1=a.ix[t+1],J=j1-j0;
    const double income=a.income[i*T+t],alpha=exp(z[0]+z[2]*income);
    double mx=-1e300,mu=0.;
    const double base=taste-z[5]*income;
    auto V=acquired+j0;
    if(a.flags&1)for(int j=0;j<J;j++){
      int l=j+j0;
      V[j]=base+a.range[l]*range+a.sport[l]*sport+a.d[l];
    }
    int z0=0;
    for(;z0+6<=J;z0+=6)curve.menu<6>(V+z0,t,H+z0,G+z0);
    for(;z0<J;z0++)H[z0]=curve.at<true>(V[z0],t,G[z0]);
    // A mean intercept is needed only for initial holdings.
    if(!t){
      #pragma clang loop vectorize(disable) interleave(disable)
      for(int j=0;j<J;j++)mu+=H[j];
    }
    float64x2_t best[4];
    for(int k=0;k<4;k++)best[k]=vdupq_n_f64(mx);
    int h=0;
    for(;h+8<=J;h+=8){
      #pragma clang loop unroll(full)
      for(int k=0;k<4;k++){
        int j=h+2*k;
        auto y=vfmsq_n_f64(vld1q_f64(H+j),vld1q_f64(a.price+j0+j),alpha);
        vst1q_f64(util+j,y);best[k]=vmaxq_f64(best[k],y);
      }
    }
    mx=vmaxvq_f64(vmaxq_f64(vmaxq_f64(best[0],best[1]),vmaxq_f64(best[2],best[3])));
    for(;h<J;h++){
      util[h]=H[h]-alpha*a.price[j0+h];
      mx=max(mx,util[h]);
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
      int j=ll;
      // The occupied grid is ordered. Walk polynomial intervals once per year.
      while(j<rr){
         double v=book.base+book.step*j;
         auto &d=type.dir[v>=0]; double av=fabs(v);
         if(av>=d.x.back()){u[j++]=type.at(v,t,dummy)-y;continue;}
         int l=curve.index[v>=0][int(av*curve.inv[v>=0])];
         while(l>0&&d.x[l]>av)--l;
         while(l+1<(int)d.inv.size()&&d.x[l+1]<=av)++l;
         auto &r=d.poly[l*T+t];
         double ix=d.inv[l],left=d.x[l];
         double right=v>=0?d.x[l+1]:-left;
         do{
           double p=(fabs(v)-left)*abs(ix);
           double a=r.c[2*K-1];
           for(int h=2*K-2;h>=0;h--)a=__builtin_fma(a,(h>=K?p-1:p),r.c[h]);
           u[j++]=a-y;
           v=book.base+book.step*j;
         }while(j<rr&&v<right);
      }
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
    double w=weight*buy,den=0;
    double* __restrict cdh=a.H+i*N;double* __restrict probs=a.C+i*N;
    if(stats){
      double* __restrict counts=stats+j0;
      double* __restrict slopes=stats+N+j0;
      for(int j=0;j<J;j++){
        double prob=ev[j]/tot,ds=prob*G[j];
        probs[j0+j]=prob;cdh[j0+j]=ds;
        counts[j]=__builtin_fma(prob,w,counts[j]);
        slopes[j]=__builtin_fma(ds,w,slopes[j]);
      }
    }else{
      for(int j=0;j<J;j++){
        double prob=ev[j]/tot;
        probs[j0+j]=prob;cdh[j0+j]=prob*G[j];
      }
    }
    if(t+1<T){
      int j=0;
      if(book.step==.25 && lower-book.base>=.755 && upper-book.base<(L-4)*.25){
          #pragma clang loop vectorize(disable) interleave(disable)
          for(;j+2<=J;j+=2){
            den+=cdh[j0+j];den+=cdh[j0+j+1];
            book.pair<true>(V+j,probs+j0+j,buy);
          }
      }else{
          #pragma clang loop vectorize(disable) interleave(disable)
          for(;j+2<=J;j+=2){
            den+=cdh[j0+j];den+=cdh[j0+j+1];
            book.pair<false>(V+j,probs+j0+j,buy);
          }
      }
      if(j<J){den+=cdh[j0+j];book.deposit(V[j],probs[j0+j]*buy);}
    }else{
      #pragma clang loop vectorize(disable) interleave(disable)
      for(int j=0;j<J;j++){
        den+=cdh[j0+j];
        const double cell=(V[j]-book.base)*(.25/book.step);
        if(cell<.755||cell>(L-4)*.25)throw 4;
      }
    }
    mt[7]=den;meanBuy+=none;meanDh+=den;
    // Final-period choices are already recorded. No subsequent market can
    // consume this stock, but the support checks above still apply.
    if(t+1==T)continue;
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
constexpr int BLOCK=32, PART=2, TAIL=17;
struct Run{
  const Data &a; atomic<int> pos{0},err{0};
  struct alignas(64) Counter{atomic<int> done{0};} ready[TAIL]{};
};
static void reduceBlock(const Data &a,int start,int stop,double *stats){
  for(int i=start;i<stop;i++){
    auto p=a.C+i*a.N,h=a.H+i*a.N;
    for(int t=0;t<T;t++){
      double w=a.weight[i]*a.micro[(i*T+t)*8];
      for(int l=a.ix[t];l<a.ix[t+1];l++){
       stats[l]=__builtin_fma(p[l],w,stats[l]);
       stats[a.N+l]=__builtin_fma(h[l],w,stats[a.N+l]);
      }
    }
  }
}
static void worker(void* raw,size_t){
    auto &r=*static_cast<Run*>(raw);
    auto &a=r.a;
    try{
       const int full=max(0,(a.n+BLOCK-1)/BLOCK-TAIL);
       for(;;){
         int tag=r.pos.fetch_add(1,memory_order_relaxed);
         if(tag<full){
           int start=tag*BLOCK;
           auto stats=a.stats+2*a.N*tag;fill_n(stats,2*a.N,0.);
           for(int i=start;i<start+BLOCK;i++)household(a,i,stats);
         }else{
           int start=full*BLOCK+(tag-full)*PART;
           if(start>=a.n)break;
           int stop=min(a.n,start+PART),id=start/BLOCK;
           int base=id*BLOCK,end=min(a.n,base+BLOCK);
           for(int i=start;i<stop;i++)household(a,i,nullptr);
           // Release each completed slice and acquire all replies before the
           // final worker replays the original accumulation in type order.
           if(r.ready[id-full].done.fetch_add(stop-start,memory_order_acq_rel)+stop-start==end-base){
             auto stats=a.stats+2*a.N*id;fill_n(stats,2*a.N,0.);
             reduceBlock(a,base,end,stats);
           }
         }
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
