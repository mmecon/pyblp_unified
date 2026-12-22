#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>
#include <stdexcept>
using namespace std;
constexpr int MAXS=64, K=7;
inline double sp(double x){return max(0.,x)+log1p(exp(-fabs(x)));}
inline double sm(double x){return 1/(1+exp(-max(-680.,min(680.,x))));}
inline double dot(const double*a,const double*b,int n){
 double y=0.;for(int i=0;i<n;++i)y+=a[i]*b[i];return y;
}
struct Lin{
 double A[MAXS][MAXS];int n;
 // I - b P diag(p). The Bellman maps tested here are contractions.
 void form(int n_,const double*P,const double *p,double b){
  n=n_;
  for(int i=0;i<n;i++){for(int k=0;k<n;k++)A[i][k]=-b*P[i*n+k]*p[k];A[i][i]+=1.;}
  for(int i=0;i<n;i++){
   double ri=1./A[i][i]; A[i][i]=ri;
   for(int l=i+1;l<n;l++){
    double c=A[l][i]*ri;A[l][i]=c;
    for(int k=i+1;k<n;k++)A[l][k]-=c*A[i][k];
   }
  }
 }
 void solve(double*u){
  for(int j=0;j<n;j++)u[j]-=dot(A[j],u,j);
  for(int j=n-1;j>=0;j--)u[j]=(u[j]-dot(A[j]+j+1,u+j+1,n-1-j))*A[j][j];
 }
};
struct Poly{
 double c[2*K];
 inline void set(const double*left,const double*right,double step){
   double d=1;
   for(int k=0;k<K;k++){c[k]=left[k]*d;c[K+k]=right[k]*d;d*=step;}
   // Solve the Hermite problem on [0,1] in Newton form, repeated endpoint nodes.
   for(int k=0;k<K;k++){c[K]-=c[k];for(int j=1;j<K;j++)c[K+j]-=c[K+j-1];}
 }
 inline double at(double t,double &g) const{
   double a=c[2*K-1],s=0;
   for(int j=2*K-2;j>=K;j--){s=s*(t-1)+a;a=a*(t-1)+c[j];}
   for(int j=K-1;j>=0;j--){s=s*t+a;a=a*t+c[j];}
   g=s;return a;
 }
};
struct Side{
 vector<double>x,inv;vector<Poly>poly;
};
struct Type {
 double radius[2]={1e300,1e300};
 bool cut[2]={false,false};
 int T,S;double b;Side dir[2];
 vector<double> J,H0,Vo,tails,vg;
 double err=0.;
 // Solve W0 = beta P log(exp(X)+exp(W0)) and return inclusive values relative to waiting.
 void init(int s,int t,const double*x,const double*P,const double*O,double beta,double bb,double scale,double *wait){
  S=s;T=t;b=bb;Lin A;
  Vo.resize(S);H0.resize(S);J.resize(S);
  double V[MAXS],prob[MAXS],u[MAXS];
  fill_n(Vo.data(),S,0.);
  if(beta!=0.) {
   bool ok=false;
   for(int it=0;it<26;it++){
    for(int j=0;j<S;j++){V[j]=Vo[j]+sp(x[j]-Vo[j]);prob[j]=sm(Vo[j]-x[j]);}
    double mx=0.;
    for(int j=0;j<S;j++){u[j]=beta*dot(P+j*S,V,S)-Vo[j];mx=max(mx,abs(u[j]));}
    if(mx<5e-12+2e-15*fabs(Vo[0])){ok=true;err=max(err,mx);break;}
    A.form(S,P,prob,beta);A.solve(u);
    for(int j=0;j<S;j++)Vo[j]+=u[j];
   }
   if(!ok||!isfinite(Vo[0]))throw 1;
   for(int l=0;l<T;l++)wait[l]=beta*dot(O+l*S,V,S);
  }else fill_n(wait,T,0.);
  for(int j=0;j<S;j++){J[j]=x[j]-Vo[j];H0[j]=sp(-J[j]);}
  for(int side=0;side<2;side++)build(side,P,O,scale,A);
 }
 void build(int side,const double*P,const double*O,double scale,Lin&A){
   const double sign=side?1.:-1.;
   double h[K][MAXS]={},z[K][MAXS],d[K][MAXS],p[MAXS],tmp[MAXS];
   Side &L=dir[side]; L.x.reserve(64);L.inv.reserve(64);L.poly.reserve(40*T);
   vector<double>last(T*K),now(T*K);
   double v=0.,step=0.;
   for(int index=0;index<=800;index++){
    bool solved=false;
    for(int it=0;it<22;it++){
     for(int j=0;j<S;j++){
      double y=h[0][j]-J[j];p[j]=sm(y);d[0][j]=sp(y)-H0[j];
     }
     double mx=0;
     for(int j=0;j<S;j++){
      tmp[j]=(1-b)*v+b*dot(P+j*S,d[0],S)-h[0][j];mx=max(mx,abs(tmp[j]));
     }
     A.form(S,P,p,b);
     if(mx<2.e-12+2e-15*fabs(v)){
      err=max(mx,err);solved=true;break;
     }
     A.solve(tmp);
     for(int j=0;j<S;j++)h[0][j]+=tmp[j];
    }
    if(!solved||!isfinite(h[0][0]))throw 2;
    // Taylor coefficients of D=sp(H-J)-sp(-J), z=sigmoid(H-J), H=(1-b)v+bP D.
    for(int j=0;j<S;j++)z[0][j]=p[j];
    for(int l=1;l<K;l++){
     for(int j=0;j<S;j++){
      double a=0.; for(int k=1;k<l;k++)a+=k*h[k][j]*z[l-k][j];
      d[l][j]=a/l;
     }
     for(int j=0;j<S;j++)h[l][j]=(l==1?1.-b:0.)+b*dot(P+S*j,d[l],S);
     A.solve(h[l]);
     for(int j=0;j<S;j++)d[l][j]+=p[j]*h[l][j];
     // z'= (1-z)*D'
     for(int j=0;j<S;j++){
      double a=0.;for(int k=1;k<l;k++)a+=k*d[k][j]*z[l-k][j];
      z[l][j]=d[l][j]*(1-p[j])-a/l;
     }
    }
    for(int l=0;l<T;l++){
     for(int k=0;k<K;k++)now[l*K+k]=(k==0?v:k==1?1.:0.)*(1-b)+b*dot(O+l*S,d[k],S);
    }
    L.x.push_back(fabs(v));
    if(index){
     L.inv.push_back(1./step);
     for(int l=0;l<T;l++){
      Poly r;r.set(last.data()+l*K,now.data()+l*K,step);L.poly.push_back(r);
     }
    }
    swap(now,last);
    double margin=1e30,speed=1.e-10;
    for(int j=0;j<S;j++){
     double diff=h[0][j]-J[j];margin=min(margin,sign*diff);
     speed=max(speed,(max(h[1][j],.48)*(1.0/sqrt(1.+.085*diff*diff))));
    }
    // Linear asymptotes apply when every conditional state is deep in one tail.
    if(index && margin>29.)return;
    if(index && fabs(v)>radius[side]){cut[side]=true;return;}
    if(index==800)throw 3;
    step=sign*scale/max(speed,1.e-9);
    step=sign*min(fabs(step),min(36.+.4*abs(v), 1.65+.25*max(0.,-margin)));
    if(margin>0)step=sign*scale/speed;
    // avoid jumping over a sharp transition from the negative side
    if(!side)step=-min(fabs(step),1.85+max(0.,margin)*.65);
    if(side && margin<0)step=min(step,1.9+max(0.,-margin)*.38);
    for(int j=0;j<S;j++){
     double pred=h[K-1][j];
     for(int k=K-2;k>=0;k--)pred=pred*step+h[k][j];
     h[0][j]=pred;
    }
    v+=step;
   }
 }
 inline double at(double v,int t,double &g) const{
   auto &L=dir[v>=0]; double a=fabs(v);
   if(a>=L.x.back()){
     if(cut[v>=0])throw 12;
     auto &r=L.poly[(L.inv.size()-1)*T+t];
     g=v>=0?1.:1.-b;
     double u;return r.at(1.,u)+g*(v-copysign(L.x.back(),v));
   }
   int l=0,r=(int)L.inv.size();
   while(r-l>1){int m=(l+r)/2;if(L.x[m]>a)r=m;else l=m;}
   double step=L.inv[l],u=(a-L.x[l])*abs(step);
   double val=L.poly[l*T+t].at(u,g);g*=step;return val;
 }
};
