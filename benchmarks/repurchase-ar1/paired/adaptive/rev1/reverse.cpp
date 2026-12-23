// Derivatives of the repurchase ledger conditional on the inclusive-value path.
// This TU shares the value function and interpolation rules with the reference.
#include "panel13.cpp"
#include "../../compact/basis.hpp"
namespace gr {
constexpr int NPAR=13;
struct Der {
 const Data *a;
 double *B,*Zb,*Zy,*p2;
 const double *taste,*alphas,*eps;
 double *localF,*localC,*localB;
};
// At a fixed acquisition value, return the mass distribution over the holding
// grid and its derivative with respect to that value.
struct Deposit {
 int start;
 double w[8],dw[8];
 void init(double v,double base,double h){
   double q=(v-base)/h;
   start=(int)floor(q)-3;
   if(start<0||start+7>=L)throw 93;
   constexpr double c[8]={-1./5040,1./720,-1./240,1./144,-1./144,1./240,-1./720,1./5040};
   double d[9],dd[9],s=1.,ds=0.;
   d[0]=1.;dd[0]=0.;
   double x=q-start;
   for(int j=0;j<8;++j){d[j+1]=d[j]*(x-j);dd[j+1]=dd[j]*(x-j)+d[j];}
   for(int j=7;j>=0;--j){
     w[j]=d[j]*s*c[j];dw[j]=(d[j]*ds+dd[j]*s)*c[j]/h;
     ds=ds*(x-j)+s;s*=x-j;
   }
 }
};
struct Capture {
 double q[L+1]={},p[L+1]={},prob0,buy,second,old_slope;
 double w[L]={}, dpbase[L+1]={};
};
// Each output year supplies its own terminal payoff. Differentiate backwards
// through the decision to keep or replace and the purchase distribution.
static void backwards(const Der &job,int i){
 const Data &a=*job.a;const int N=a.N;
 const double *x=a.path+i*T,*m=a.micro+i*T*8,*pr=a.C+i*N,*H=a.H+i*N;
 double grid[S],P[S*S],O[T*S],wait[T];
 const double beta=.9,k=a.z[10],f=1.-k,b=beta*f;
 auto par=a.rows+i*6;
 const double c=par[0],r=par[1],sd=par[2],low=par[3],step=par[4];
 for(int j=0;j<S;j++){grid[j]=low+j*step;transition(P+j*S,c+r*grid[j],sd,low,step,a.nodes,a.wt);}
 for(int j=0;j<T;j++)transition(O+j*S,c+r*x[j],sd,low,step,a.nodes,a.wt);
 static thread_local Type type, add;
 for (Type* ptr : {&type,&add}) {
   ptr->err=0.;
   for (int side=0;side<2;side++){
     auto &d=ptr->dir[side];d.poly.clear();d.x.clear();d.inv.clear();
     ptr->cut[side]=false;
   }
 }
 if(N>2600)throw 90;
 double ac[2600],der0[JMAX];
 int lo=0,hi=0;
 for(int j=0;j<N;j++){
   ac[j]=a.d[j]+a.draws[i*N+j]; if(ac[j]<ac[lo])lo=j;if(ac[j]>ac[hi])hi=j;
 }
 double pad=6*max(.25,(ac[hi]-ac[lo]+82.)/(L-1));
 type.radius[0]=max(0.,pad-ac[lo]);type.radius[1]=max(0.,pad+ac[hi]);

 // At fixed fitted parameters, the transition to the next grid
 // changes only for the current year. One perturbation recovers all
 // 13 diagonal responses, including the waiting values.
 const double eps=job.eps[i];
 double op[T*S],wp[T],dy[T]={},dm=0.,dh0=0.;
 for(int t=0;t<T;t++)transition(op+t*S,c+r*(x[t]+eps),sd,low,step,a.nodes,a.wt);

 for(int k=0;k<2;k++)add.radius[k]=type.radius[k];
 type.paired=&add;type.shifted_O=op;type.shifted_wait=wp;
 type.init(S,T,grid,P,O,beta,b,1.05,wait);
 const int J0=a.ix[1];
 auto dc=job.localC+i*N;
 for(int t=0;t<T;t++){
   int l=a.ix[t],h=a.ix[t+1];
   for(int j=l;j<h;j++){
     double tmp;
     dc[j]=(add.at(ac[j],t,tmp)-type.at(ac[j],t,tmp))/eps;
     if(!t)dm+=dc[j]/J0;
     dy[t]+=pr[j]*dc[j];
   }
   for(int j=l;j<h;j++)dc[j]=pr[j]*(dc[j]-dy[t]);
   job.localF[i*T+t]=dy[t]+(wp[t]-wait[t])/eps;
 }
 double mu=0.,avg=0.;
 for(int j=0;j<J0;j++){mu+=type.at(ac[j],0,der0[j]);avg+=ac[j];}
 mu/=J0;avg/=J0;
 Ledger book;book.init(m[4],mu,k,ac[lo],ac[hi],avg,type);
 double initSlope;type.at(book.first,0,initSlope);
 double pp=sm(m[4]),pre=0.,dpre=0.;
 for(int yr=0;yr<18;yr++){dpre=f*((1-pp)*dpre+(1-pre)*pp*(1-pp));pre=f*(pre+(1-pre)*pp);}
 static thread_local vector<Capture> h(T); memset(h.data(),0,sizeof(Capture)*T);
 static thread_local vector<Deposit> dep; dep.resize(N);
 double dq[L]={};
 double shift[T][L]={};
 static thread_local vector<double> dh(T*(L+1)); fill(dh.begin(),dh.end(),0.);
 double outside[T];
 int first=L,last=0; int left[T],right[T];
 for(int t=0;t<T;t++){
   auto &v=h[t];int l=a.ix[t],u=a.ix[t+1];
   v.buy=m[8*t];v.second=m[8*t+1];v.prob0=sm(m[8*t+4]);
   double value=type.at(book.first,t,v.old_slope),dummy;
   dh[t*(L+1)+L]=(add.at(book.first,t,dummy)-value)/eps;
   v.p[L]=sm(m[8*t+4]-(t?value:mu));v.q[L]=pre;
   pre*=f*(1-v.p[L]);
   v.old_slope=t?v.old_slope/initSlope:1.;
   for(int j=l;j<u;j++){
     auto &d=dep[j]; d.init(ac[j],book.base,book.step);
     first=min(first,d.start);last=max(last,d.start+8);
     for(int b=0;b<8;b++)v.w[d.start+b]+=pr[j]*d.w[b];
   }
   left[t]=first;right[t]=last;
   for(int j=first;j<last;j++){
     double g,val=type.at(book.base+j*book.step,t,g);
     shift[t][j]=g;
     dh[t*(L+1)+j]=(add.at(book.base+j*book.step,t,dummy)-val)/eps;
     v.p[j]=sm(m[8*t+4]-val);
     v.q[j]=dq[j];
     dq[j]=f*(dq[j]*(1.-v.p[j])+v.buy*v.w[j]);
   }
 }
 // The holding grid endpoints depend on the extrema of current utility. The
 // changes in the interpolation weights and node locations both enter below.
 dh0=dh[L];
 for(int k=0;k<T;k++){
   double sum=1.;
   for(int j=first;j<last;j++)sum-=h[k].q[j];
   outside[k]=sum-h[k].q[L];
   for (int z=first;z<=last;z++){
     int j=(z==last?L:z);
     auto &v=h[k]; v.dpbase[j]=v.q[j]*v.p[j]*(1.-v.p[j]);
   }
 }
 auto &ix=a.ix;
 static thread_local vector<double> slopes; slopes.resize(N*10);
 for(int t=0;t<T;t++)for(int j=ix[t];j<ix[t+1];j++)
   basis::row(job.taste,a.n,N,i,t,j,slopes.data()+j*10);
 for(int t=0;t<T;t++){
  // Lane 0 propagates the purchase probability, lane 1 its second moment.
  // Both consume the same holdings and the same deposition stencil.
  using Vec=float64x2_t;
  Vec adj[L+1]={},ds0={},ds1={},dmu={};
  auto res=job.B+(t*a.n+i)*N;
  auto sq=job.p2+(t*a.n+i)*N;
  fill(res+ix[t+1],res+N,0.);
  fill(sq+ix[t+1],sq+N,0.);
  Vec effects[T]={},direct[T]={};
  for(int s=t;s>=0;--s){
    auto &v=h[s]; const bool end=s==t;
    Vec aw={};
    // The original vector loop rounds products for eight consecutive
    // bins before accumulating them in order. Only the tail uses FMA.
    const int limit=first+((last-first)/8)*8;
    const int lo_s=left[s],hi_s=right[s];
    for(int j=lo_s;j<min(hi_s,limit);j++){
      auto x=adj[j]*v.w[j];
      __asm__("" : "+w"(x));
      aw+=x;
    }
    for(int j=max(limit,lo_s);j<hi_s;j++)aw=vfmaq_n_f64(aw,adj[j],v.w[j]);
    const Vec coeff=end?Vec{1.,1.}:f*aw;
    Vec gy={},dy0={};
    for(int j=lo_s;j<=hi_s;j++){
      int z=j==hi_s?L:j;
      double p=v.p[z],mass=v.q[z];
      Vec term=coeff-f*adj[z];
      if(end)term[1]=2*p;
      Vec dp=v.dpbase[z]*term;
      gy+=dp;
      dy0-=dp*dh[s*(L+1)+z];
      if(z==L)dmu-=dp*v.old_slope;
      else{ds0-=dp*shift[s][z];ds1-=dp*shift[s][z]*double(z);}
    }
    double p=v.prob0;
    Vec tail=coeff;
    if(end)tail[1]=2*p;
    gy+=(outside[s]*p*(1.-p))*tail;
    dy0+=gy*dy[s];
    if(end)gy[0]-=v.buy;
    Vec effect={};
    for(int j=ix[s];j<ix[s+1];j++){
      Vec sum=gy,dist={};
      if(!end){
        auto &u=dep[j];Vec w={},dw={};
        #pragma clang loop unroll(full)
        for(int l=0;l<8;++l){
          auto a=adj[u.start+l];w+=a*u.w[l];dw+=a*u.dw[l];
        }
        sum+=(f*v.buy)*(w-aw);
        dy0+=(f*v.buy)*w*dc[j];
        dist=(f*v.buy*pr[j])*dw;
        ds0-=dist;ds1-=dist*(ac[j]-book.base)/book.step;
      }
      auto q=sum*H[j]+dist;res[j]=q[0];sq[j]=q[1];
      effect-=sum*pr[j]*a.price[j];
    }
    effects[s]=effect;direct[s]=dy0;
    for(int j=lo_s;j<=hi_s;j++){
      int z=j==hi_s?L:j;
      Vec u=vfmaq_n_f64(f*adj[z]*(1.-v.p[z]),coeff,v.p[z]-p);
      if(end)u[1]=__builtin_fma(v.p[z],v.p[z],-p*p);
      adj[z]=u;
    }
  }
  for(int j=0;j<J0;j++){
    Vec q=dpre*adj[L]*H[j]+dmu*der0[j]/double(J0);
    res[j]+=q[0];sq[j]+=q[1];
    effects[0]-=dpre*adj[L]*pr[j]*a.price[j];
  }
  direct[0]+=dpre*adj[L]*dy[0]+dmu*(dm-dh0);
  for(int s=0;s<T;s++){
     job.localB[((i*2)*T+t)*T+s]=direct[s][0];
     job.localB[((i*2+1)*T+t)*T+s]=direct[s][1];
  }
  Vec lower=book.step>.25?ds0-ds1/double(L-1):ds0*.5;
  Vec upper=book.step>.25?ds1/double(L-1):ds0*.5;
  res[lo]+=lower[0];sq[lo]+=lower[1];res[hi]+=upper[0];sq[hi]+=upper[1];
  Vec resultrow[NPAR]={};
  for(int s=0;s<T;s++)for(int q=0;q<3;q++)resultrow[q+6]+=effects[s]*job.alphas[(i*T+s)*3+q];
  auto sum_row=[&](int j){
    const double *y=slopes.data()+j*10;
    auto r=Vec{res[j],sq[j]};
    for(int q=0;q<6;q++)resultrow[q]+=r*y[q];
    for(int q=6;q<10;q++)resultrow[q+3]+=r*y[q];
  };
  int stop=ix[t+1];
  for(int j=0;j<stop;j++)sum_row(j);
  if(min(lo,hi)>=stop)sum_row(min(lo,hi));
  if(max(lo,hi)>=stop&&lo!=hi)sum_row(max(lo,hi));
  for(int q=0;q<NPAR;q++){
     job.Zb[(i*T+t)*2*NPAR+q]=resultrow[q][0];
     job.Zb[((i*T+t)*2+1)*NPAR+q]=resultrow[q][1];
  }
  auto R=job.Zy+(i*T+t)*NPAR;
  fill_n(R,NPAR,0.);double da=0.;
  for(int j=ix[t];j<ix[t+1];j++){
    auto y=slopes.data()+j*10;
    for(int q=0;q<6;q++)R[q]+=H[j]*y[q];
    for(int q=6;q<10;q++)R[q+3]+=H[j]*y[q];
    da-=pr[j]*a.price[j];
  }
  for(int q=0;q<3;q++)R[q+6]=da*job.alphas[(i*T+t)*3+q];
 }
}
struct Work {const Der &j;atomic<int> pos{0},err{0};};
static void iterate(void *arg,size_t){
 auto &w=*static_cast<Work*>(arg);
 try{for(;;){int i=w.pos.fetch_add(1,memory_order_relaxed);if(i>=w.j.a->n)break;backwards(w.j,i);}}
 catch(int e){w.err=e;}catch(...){w.err=100;}
}
extern "C" int gr_der(Der *j){
 Work w{*j};
 dispatch_apply_f(j->a->jobs,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&w,iterate);
 return w.err;
}
}
