#include <array>
#include <arm_neon.h>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>
#include <stdexcept>
using namespace std;
constexpr int MAXS=26, K=7;
inline double sp(double x){return max(0.,x)+log1p(exp(-fabs(x)));}
inline double sm(double x){return 1/(1+exp(-max(-680.,min(680.,x))));}
inline double dot(const double*a,const double*b,int n){
 double y=0.;for(int i=0;i<n;++i)y+=a[i]*b[i];return y;
}
// Match the existing eight-lane reduction, then append scalar tails in order.
template<int N> __attribute__((always_inline)) inline double inner(const double *a,const double *b){
 #pragma clang fp reassociate(off) contract(off)
 constexpr int end=(N/8)*8;
 double sum=0.;
 if constexpr(end>0){
   float64x2_t u[4];
   #pragma clang loop unroll(full)
   for(int j=0;j<4;j++)u[j]=vmulq_f64(vld1q_f64(a+2*j),vld1q_f64(b+2*j));
   #pragma clang loop unroll(full)
   for(int i=8;i<end;i+=8){
    #pragma clang loop unroll(full)
    for(int j=0;j<4;j++)u[j]=vfmaq_f64(u[j],vld1q_f64(a+i+2*j),vld1q_f64(b+i+2*j));
   }
   // Stop -ffp-contract=fast folding a multiply into a neighboring accumulator.
   __asm__("" : "+w"(u[0]), "+w"(u[1]), "+w"(u[2]), "+w"(u[3]));
   float64x2_t left=vaddq_f64(u[0],u[1]),right=vaddq_f64(u[2],u[3]);
   __asm__("" : "+w"(left), "+w"(right));
   sum=vaddvq_f64(vaddq_f64(left,right));
 }
 #pragma clang loop unroll(full)
 for(int i=end;i<N;i++)sum=__builtin_fma(a[i],b[i],sum);
 if constexpr(N==1) __asm__("" : "+w"(sum));
 return sum;
}
struct Lin{
 alignas(64) double A[25][26];int n;
 // I - b P diag(p). The Bellman maps tested here are contractions.
 void form(int n_,const double* __restrict P,const double * __restrict p,double b){
  if(n_!=25)throw 22;
  n=25;
  if(b!=-1.){
    for(int i=0;i<25;i++){
      for(int k=0;k<25;k++)A[i][k]=(-b*P[i*25+k])*p[k];
      A[i][i]+=1.;A[i][25]=0.;
    }
  }else for(int i=0;i<25;i++){
   for(int k=0;k<25;k++)A[i][k]=P[i*25+k]*p[k];
   A[i][i]+=1.;
   for(int k=25;k<26;k++)A[i][k]=0.;
  }
  factor<0>();  factor<4>();  factor<8>();  factor<12>();  factor<16>();  factor<20>();
  A[24][24]=1./A[24][24];
 }
 // Finish a panel of pivots and stream the trailing rows once. Each
 // entry receives the same sequence of fused updates as scalar elimination.
 template<int I> inline void factor(){
  constexpr int B=4;
  #pragma clang loop unroll(full)
  for(int m=0;m<B;m++){
    const int i=I+m;
    double ri=1./A[i][i]; A[i][i]=ri;
    #pragma clang loop unroll(full)
    for(int l=i+1;l<I+B;l++){
      double c=A[l][i]*ri;A[l][i]=c;
      #pragma clang loop unroll(full)
      for(int k=i+1;k<25;k+=2){
        vst1q_f64(A[l]+k,vfmsq_n_f64(vld1q_f64(A[l]+k),vld1q_f64(A[i]+k),c));
      }
    }
  }
  #pragma clang loop unroll(disable)
  for(int l=I+B;l<24;l+=2){
    float64x2_t c[B],ab[B];
    #pragma clang loop unroll(full)
    for(int j=0;j<B;j+=2){
      auto u=vld1q_f64(A[l]+I+j),v=vld1q_f64(A[l+1]+I+j);
      ab[j]=vzip1q_f64(u,v);ab[j+1]=vzip2q_f64(u,v);
    }
    #pragma clang loop unroll(full)
    for(int j=0;j<B;j++){
      auto x=ab[j];
      #pragma clang loop unroll(full)
      for(int m=0;m<j;m++)x=vfmsq_n_f64(x,c[m],A[I+m][I+j]);
      c[j]=vmulq_n_f64(x,A[I+j][I+j]);
    }
    #pragma clang loop unroll(full)
    for(int j=0;j<B;j+=2){
      vst1q_f64(A[l]+I+j,vzip1q_f64(c[j],c[j+1]));
      vst1q_f64(A[l+1]+I+j,vzip2q_f64(c[j],c[j+1]));
    }
    #pragma clang loop unroll(full)
    for(int k=I+B;k<25;k+=2){
      auto u=vld1q_f64(A[l]+k),v=vld1q_f64(A[l+1]+k);
      #pragma clang loop unroll(full)
      for(int j=0;j<B;j++){
         auto row=vld1q_f64(A[I+j]+k);
         u=vfmsq_laneq_f64(u,row,c[j],0);
         v=vfmsq_laneq_f64(v,row,c[j],1);
      }
      vst1q_f64(A[l]+k,u);vst1q_f64(A[l+1]+k,v);
    }
  }
  for(int l=24;l<25;l++){
    double q[B];
    #pragma clang loop unroll(full)
    for(int j=0;j<B;j++){
      double x=A[l][I+j];
      #pragma clang loop unroll(full)
      for(int m=0;m<j;m++)x=__builtin_fma(-q[m],A[I+m][I+j],x);
      A[l][I+j]=q[j]=x*A[I+j][I+j];
    }
    #pragma clang loop unroll(full)
    for(int k=I+B;k<25;k+=2){
      auto v=vld1q_f64(A[l]+k);
      #pragma clang loop unroll(full)
      for(int j=0;j<B;j++)v=vfmsq_n_f64(v,vld1q_f64(A[I+j]+k),q[j]);
      vst1q_f64(A[l]+k,v);
    }
  }
 }
  __attribute__((noinline)) void solve(double* __restrict u) const{
   #pragma clang fp reassociate(off) contract(off)
   if(n!=25)throw 22;
   double f0=u[0];
   double prodf1=__builtin_fma(A[1][0],f0,0.);__asm__("" : "+w"(prodf1));
   double f1=(u[1]-prodf1);
   double f2=(u[2]-__builtin_fma(A[2][1],f1,__builtin_fma(A[2][0],f0,0.)));
   double f3=(u[3]-__builtin_fma(A[3][2],f2,__builtin_fma(A[3][1],f1,__builtin_fma(A[3][0],f0,0.))));
   double f4=(u[4]-__builtin_fma(A[4][3],f3,__builtin_fma(A[4][2],f2,__builtin_fma(A[4][1],f1,__builtin_fma(A[4][0],f0,0.)))));
   double f5=(u[5]-__builtin_fma(A[5][4],f4,__builtin_fma(A[5][3],f3,__builtin_fma(A[5][2],f2,__builtin_fma(A[5][1],f1,__builtin_fma(A[5][0],f0,0.))))));
   double f6=(u[6]-__builtin_fma(A[6][5],f5,__builtin_fma(A[6][4],f4,__builtin_fma(A[6][3],f3,__builtin_fma(A[6][2],f2,__builtin_fma(A[6][1],f1,__builtin_fma(A[6][0],f0,0.)))))));
   double f7=(u[7]-__builtin_fma(A[7][6],f6,__builtin_fma(A[7][5],f5,__builtin_fma(A[7][4],f4,__builtin_fma(A[7][3],f3,__builtin_fma(A[7][2],f2,__builtin_fma(A[7][1],f1,__builtin_fma(A[7][0],f0,0.))))))));
   float64x2_t f8v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[8]+0));
   float64x2_t f8v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[8]+2));
   float64x2_t f8v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[8]+4));
   float64x2_t f8v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[8]+6));
   __asm__("" : "+w"(f8v0),"+w"(f8v1),"+w"(f8v2),"+w"(f8v3));
   auto dotf8=vaddq_f64(vaddq_f64(f8v0,f8v1),vaddq_f64(f8v2,f8v3));
   double f8=(u[8]-vaddvq_f64(dotf8));
   float64x2_t f9v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[9]+0));
   float64x2_t f9v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[9]+2));
   float64x2_t f9v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[9]+4));
   float64x2_t f9v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[9]+6));
   __asm__("" : "+w"(f9v0),"+w"(f9v1),"+w"(f9v2),"+w"(f9v3));
   auto dotf9=vaddq_f64(vaddq_f64(f9v0,f9v1),vaddq_f64(f9v2,f9v3));
   double f9=(u[9]-__builtin_fma(A[9][8],f8,vaddvq_f64(dotf9)));
   float64x2_t f10v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[10]+0));
   float64x2_t f10v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[10]+2));
   float64x2_t f10v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[10]+4));
   float64x2_t f10v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[10]+6));
   __asm__("" : "+w"(f10v0),"+w"(f10v1),"+w"(f10v2),"+w"(f10v3));
   auto dotf10=vaddq_f64(vaddq_f64(f10v0,f10v1),vaddq_f64(f10v2,f10v3));
   double f10=(u[10]-__builtin_fma(A[10][9],f9,__builtin_fma(A[10][8],f8,vaddvq_f64(dotf10))));
   float64x2_t f11v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[11]+0));
   float64x2_t f11v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[11]+2));
   float64x2_t f11v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[11]+4));
   float64x2_t f11v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[11]+6));
   __asm__("" : "+w"(f11v0),"+w"(f11v1),"+w"(f11v2),"+w"(f11v3));
   auto dotf11=vaddq_f64(vaddq_f64(f11v0,f11v1),vaddq_f64(f11v2,f11v3));
   double f11=(u[11]-__builtin_fma(A[11][10],f10,__builtin_fma(A[11][9],f9,__builtin_fma(A[11][8],f8,vaddvq_f64(dotf11)))));
   float64x2_t f12v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[12]+0));
   float64x2_t f12v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[12]+2));
   float64x2_t f12v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[12]+4));
   float64x2_t f12v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[12]+6));
   __asm__("" : "+w"(f12v0),"+w"(f12v1),"+w"(f12v2),"+w"(f12v3));
   auto dotf12=vaddq_f64(vaddq_f64(f12v0,f12v1),vaddq_f64(f12v2,f12v3));
   double f12=(u[12]-__builtin_fma(A[12][11],f11,__builtin_fma(A[12][10],f10,__builtin_fma(A[12][9],f9,__builtin_fma(A[12][8],f8,vaddvq_f64(dotf12))))));
   float64x2_t f13v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[13]+0));
   float64x2_t f13v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[13]+2));
   float64x2_t f13v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[13]+4));
   float64x2_t f13v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[13]+6));
   __asm__("" : "+w"(f13v0),"+w"(f13v1),"+w"(f13v2),"+w"(f13v3));
   auto dotf13=vaddq_f64(vaddq_f64(f13v0,f13v1),vaddq_f64(f13v2,f13v3));
   double f13=(u[13]-__builtin_fma(A[13][12],f12,__builtin_fma(A[13][11],f11,__builtin_fma(A[13][10],f10,__builtin_fma(A[13][9],f9,__builtin_fma(A[13][8],f8,vaddvq_f64(dotf13)))))));
   float64x2_t f14v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[14]+0));
   float64x2_t f14v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[14]+2));
   float64x2_t f14v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[14]+4));
   float64x2_t f14v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[14]+6));
   __asm__("" : "+w"(f14v0),"+w"(f14v1),"+w"(f14v2),"+w"(f14v3));
   auto dotf14=vaddq_f64(vaddq_f64(f14v0,f14v1),vaddq_f64(f14v2,f14v3));
   double f14=(u[14]-__builtin_fma(A[14][13],f13,__builtin_fma(A[14][12],f12,__builtin_fma(A[14][11],f11,__builtin_fma(A[14][10],f10,__builtin_fma(A[14][9],f9,__builtin_fma(A[14][8],f8,vaddvq_f64(dotf14))))))));
   float64x2_t f15v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[15]+0));
   float64x2_t f15v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[15]+2));
   float64x2_t f15v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[15]+4));
   float64x2_t f15v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[15]+6));
   __asm__("" : "+w"(f15v0),"+w"(f15v1),"+w"(f15v2),"+w"(f15v3));
   auto dotf15=vaddq_f64(vaddq_f64(f15v0,f15v1),vaddq_f64(f15v2,f15v3));
   double f15=(u[15]-__builtin_fma(A[15][14],f14,__builtin_fma(A[15][13],f13,__builtin_fma(A[15][12],f12,__builtin_fma(A[15][11],f11,__builtin_fma(A[15][10],f10,__builtin_fma(A[15][9],f9,__builtin_fma(A[15][8],f8,vaddvq_f64(dotf15)))))))));
   float64x2_t f16v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[16]+0));
   float64x2_t f16v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[16]+2));
   float64x2_t f16v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[16]+4));
   float64x2_t f16v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[16]+6));
   f16v0=vfmaq_f64(f16v0,(float64x2_t){f8,f9},vld1q_f64(A[16]+8));
   f16v1=vfmaq_f64(f16v1,(float64x2_t){f10,f11},vld1q_f64(A[16]+10));
   f16v2=vfmaq_f64(f16v2,(float64x2_t){f12,f13},vld1q_f64(A[16]+12));
   f16v3=vfmaq_f64(f16v3,(float64x2_t){f14,f15},vld1q_f64(A[16]+14));
   __asm__("" : "+w"(f16v0),"+w"(f16v1),"+w"(f16v2),"+w"(f16v3));
   auto dotf16=vaddq_f64(vaddq_f64(f16v0,f16v1),vaddq_f64(f16v2,f16v3));
   double f16=(u[16]-vaddvq_f64(dotf16));
   float64x2_t f17v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[17]+0));
   float64x2_t f17v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[17]+2));
   float64x2_t f17v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[17]+4));
   float64x2_t f17v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[17]+6));
   f17v0=vfmaq_f64(f17v0,(float64x2_t){f8,f9},vld1q_f64(A[17]+8));
   f17v1=vfmaq_f64(f17v1,(float64x2_t){f10,f11},vld1q_f64(A[17]+10));
   f17v2=vfmaq_f64(f17v2,(float64x2_t){f12,f13},vld1q_f64(A[17]+12));
   f17v3=vfmaq_f64(f17v3,(float64x2_t){f14,f15},vld1q_f64(A[17]+14));
   __asm__("" : "+w"(f17v0),"+w"(f17v1),"+w"(f17v2),"+w"(f17v3));
   auto dotf17=vaddq_f64(vaddq_f64(f17v0,f17v1),vaddq_f64(f17v2,f17v3));
   double f17=(u[17]-__builtin_fma(A[17][16],f16,vaddvq_f64(dotf17)));
   float64x2_t f18v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[18]+0));
   float64x2_t f18v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[18]+2));
   float64x2_t f18v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[18]+4));
   float64x2_t f18v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[18]+6));
   f18v0=vfmaq_f64(f18v0,(float64x2_t){f8,f9},vld1q_f64(A[18]+8));
   f18v1=vfmaq_f64(f18v1,(float64x2_t){f10,f11},vld1q_f64(A[18]+10));
   f18v2=vfmaq_f64(f18v2,(float64x2_t){f12,f13},vld1q_f64(A[18]+12));
   f18v3=vfmaq_f64(f18v3,(float64x2_t){f14,f15},vld1q_f64(A[18]+14));
   __asm__("" : "+w"(f18v0),"+w"(f18v1),"+w"(f18v2),"+w"(f18v3));
   auto dotf18=vaddq_f64(vaddq_f64(f18v0,f18v1),vaddq_f64(f18v2,f18v3));
   double f18=(u[18]-__builtin_fma(A[18][17],f17,__builtin_fma(A[18][16],f16,vaddvq_f64(dotf18))));
   float64x2_t f19v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[19]+0));
   float64x2_t f19v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[19]+2));
   float64x2_t f19v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[19]+4));
   float64x2_t f19v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[19]+6));
   f19v0=vfmaq_f64(f19v0,(float64x2_t){f8,f9},vld1q_f64(A[19]+8));
   f19v1=vfmaq_f64(f19v1,(float64x2_t){f10,f11},vld1q_f64(A[19]+10));
   f19v2=vfmaq_f64(f19v2,(float64x2_t){f12,f13},vld1q_f64(A[19]+12));
   f19v3=vfmaq_f64(f19v3,(float64x2_t){f14,f15},vld1q_f64(A[19]+14));
   __asm__("" : "+w"(f19v0),"+w"(f19v1),"+w"(f19v2),"+w"(f19v3));
   auto dotf19=vaddq_f64(vaddq_f64(f19v0,f19v1),vaddq_f64(f19v2,f19v3));
   double f19=(u[19]-__builtin_fma(A[19][18],f18,__builtin_fma(A[19][17],f17,__builtin_fma(A[19][16],f16,vaddvq_f64(dotf19)))));
   float64x2_t f20v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[20]+0));
   float64x2_t f20v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[20]+2));
   float64x2_t f20v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[20]+4));
   float64x2_t f20v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[20]+6));
   f20v0=vfmaq_f64(f20v0,(float64x2_t){f8,f9},vld1q_f64(A[20]+8));
   f20v1=vfmaq_f64(f20v1,(float64x2_t){f10,f11},vld1q_f64(A[20]+10));
   f20v2=vfmaq_f64(f20v2,(float64x2_t){f12,f13},vld1q_f64(A[20]+12));
   f20v3=vfmaq_f64(f20v3,(float64x2_t){f14,f15},vld1q_f64(A[20]+14));
   __asm__("" : "+w"(f20v0),"+w"(f20v1),"+w"(f20v2),"+w"(f20v3));
   auto dotf20=vaddq_f64(vaddq_f64(f20v0,f20v1),vaddq_f64(f20v2,f20v3));
   double f20=(u[20]-__builtin_fma(A[20][19],f19,__builtin_fma(A[20][18],f18,__builtin_fma(A[20][17],f17,__builtin_fma(A[20][16],f16,vaddvq_f64(dotf20))))));
   float64x2_t f21v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[21]+0));
   float64x2_t f21v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[21]+2));
   float64x2_t f21v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[21]+4));
   float64x2_t f21v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[21]+6));
   f21v0=vfmaq_f64(f21v0,(float64x2_t){f8,f9},vld1q_f64(A[21]+8));
   f21v1=vfmaq_f64(f21v1,(float64x2_t){f10,f11},vld1q_f64(A[21]+10));
   f21v2=vfmaq_f64(f21v2,(float64x2_t){f12,f13},vld1q_f64(A[21]+12));
   f21v3=vfmaq_f64(f21v3,(float64x2_t){f14,f15},vld1q_f64(A[21]+14));
   __asm__("" : "+w"(f21v0),"+w"(f21v1),"+w"(f21v2),"+w"(f21v3));
   auto dotf21=vaddq_f64(vaddq_f64(f21v0,f21v1),vaddq_f64(f21v2,f21v3));
   double f21=(u[21]-__builtin_fma(A[21][20],f20,__builtin_fma(A[21][19],f19,__builtin_fma(A[21][18],f18,__builtin_fma(A[21][17],f17,__builtin_fma(A[21][16],f16,vaddvq_f64(dotf21)))))));
   float64x2_t f22v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[22]+0));
   float64x2_t f22v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[22]+2));
   float64x2_t f22v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[22]+4));
   float64x2_t f22v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[22]+6));
   f22v0=vfmaq_f64(f22v0,(float64x2_t){f8,f9},vld1q_f64(A[22]+8));
   f22v1=vfmaq_f64(f22v1,(float64x2_t){f10,f11},vld1q_f64(A[22]+10));
   f22v2=vfmaq_f64(f22v2,(float64x2_t){f12,f13},vld1q_f64(A[22]+12));
   f22v3=vfmaq_f64(f22v3,(float64x2_t){f14,f15},vld1q_f64(A[22]+14));
   __asm__("" : "+w"(f22v0),"+w"(f22v1),"+w"(f22v2),"+w"(f22v3));
   auto dotf22=vaddq_f64(vaddq_f64(f22v0,f22v1),vaddq_f64(f22v2,f22v3));
   double f22=(u[22]-__builtin_fma(A[22][21],f21,__builtin_fma(A[22][20],f20,__builtin_fma(A[22][19],f19,__builtin_fma(A[22][18],f18,__builtin_fma(A[22][17],f17,__builtin_fma(A[22][16],f16,vaddvq_f64(dotf22))))))));
   float64x2_t f23v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[23]+0));
   float64x2_t f23v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[23]+2));
   float64x2_t f23v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[23]+4));
   float64x2_t f23v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[23]+6));
   f23v0=vfmaq_f64(f23v0,(float64x2_t){f8,f9},vld1q_f64(A[23]+8));
   f23v1=vfmaq_f64(f23v1,(float64x2_t){f10,f11},vld1q_f64(A[23]+10));
   f23v2=vfmaq_f64(f23v2,(float64x2_t){f12,f13},vld1q_f64(A[23]+12));
   f23v3=vfmaq_f64(f23v3,(float64x2_t){f14,f15},vld1q_f64(A[23]+14));
   __asm__("" : "+w"(f23v0),"+w"(f23v1),"+w"(f23v2),"+w"(f23v3));
   auto dotf23=vaddq_f64(vaddq_f64(f23v0,f23v1),vaddq_f64(f23v2,f23v3));
   double f23=(u[23]-__builtin_fma(A[23][22],f22,__builtin_fma(A[23][21],f21,__builtin_fma(A[23][20],f20,__builtin_fma(A[23][19],f19,__builtin_fma(A[23][18],f18,__builtin_fma(A[23][17],f17,__builtin_fma(A[23][16],f16,vaddvq_f64(dotf23)))))))));
   float64x2_t f24v0=vmulq_f64((float64x2_t){f0,f1},vld1q_f64(A[24]+0));
   float64x2_t f24v1=vmulq_f64((float64x2_t){f2,f3},vld1q_f64(A[24]+2));
   float64x2_t f24v2=vmulq_f64((float64x2_t){f4,f5},vld1q_f64(A[24]+4));
   float64x2_t f24v3=vmulq_f64((float64x2_t){f6,f7},vld1q_f64(A[24]+6));
   f24v0=vfmaq_f64(f24v0,(float64x2_t){f8,f9},vld1q_f64(A[24]+8));
   f24v1=vfmaq_f64(f24v1,(float64x2_t){f10,f11},vld1q_f64(A[24]+10));
   f24v2=vfmaq_f64(f24v2,(float64x2_t){f12,f13},vld1q_f64(A[24]+12));
   f24v3=vfmaq_f64(f24v3,(float64x2_t){f14,f15},vld1q_f64(A[24]+14));
   f24v0=vfmaq_f64(f24v0,(float64x2_t){f16,f17},vld1q_f64(A[24]+16));
   f24v1=vfmaq_f64(f24v1,(float64x2_t){f18,f19},vld1q_f64(A[24]+18));
   f24v2=vfmaq_f64(f24v2,(float64x2_t){f20,f21},vld1q_f64(A[24]+20));
   f24v3=vfmaq_f64(f24v3,(float64x2_t){f22,f23},vld1q_f64(A[24]+22));
   __asm__("" : "+w"(f24v0),"+w"(f24v1),"+w"(f24v2),"+w"(f24v3));
   auto dotf24=vaddq_f64(vaddq_f64(f24v0,f24v1),vaddq_f64(f24v2,f24v3));
   double f24=(u[24]-vaddvq_f64(dotf24));
   u[0]=f0;
   u[1]=f1;
   u[2]=f2;
   u[3]=f3;
   u[4]=f4;
   u[5]=f5;
   u[6]=f6;
   u[7]=f7;
   u[8]=f8;
   u[9]=f9;
   u[10]=f10;
   u[11]=f11;
   u[12]=f12;
   u[13]=f13;
   u[14]=f14;
   u[15]=f15;
   u[16]=f16;
   u[17]=f17;
   u[18]=f18;
   u[19]=f19;
   u[20]=f20;
   u[21]=f21;
   u[22]=f22;
   u[23]=f23;
   u[24]=f24;
   double r24=(u[24]-0.)*A[24][24];
   u[24]=r24;
   double prodr23=__builtin_fma(A[23][24],r24,0.);__asm__("" : "+w"(prodr23));
   double r23=(u[23]-prodr23)*A[23][23];
   u[23]=r23;
   double r22=(u[22]-__builtin_fma(A[22][24],r24,__builtin_fma(A[22][23],r23,0.)))*A[22][22];
   u[22]=r22;
   double r21=(u[21]-__builtin_fma(A[21][24],r24,__builtin_fma(A[21][23],r23,__builtin_fma(A[21][22],r22,0.))))*A[21][21];
   u[21]=r21;
   double r20=(u[20]-__builtin_fma(A[20][24],r24,__builtin_fma(A[20][23],r23,__builtin_fma(A[20][22],r22,__builtin_fma(A[20][21],r21,0.)))))*A[20][20];
   u[20]=r20;
   double r19=(u[19]-__builtin_fma(A[19][24],r24,__builtin_fma(A[19][23],r23,__builtin_fma(A[19][22],r22,__builtin_fma(A[19][21],r21,__builtin_fma(A[19][20],r20,0.))))))*A[19][19];
   u[19]=r19;
   double r18=(u[18]-__builtin_fma(A[18][24],r24,__builtin_fma(A[18][23],r23,__builtin_fma(A[18][22],r22,__builtin_fma(A[18][21],r21,__builtin_fma(A[18][20],r20,__builtin_fma(A[18][19],r19,0.)))))))*A[18][18];
   u[18]=r18;
   double r17=(u[17]-__builtin_fma(A[17][24],r24,__builtin_fma(A[17][23],r23,__builtin_fma(A[17][22],r22,__builtin_fma(A[17][21],r21,__builtin_fma(A[17][20],r20,__builtin_fma(A[17][19],r19,__builtin_fma(A[17][18],r18,0.))))))))*A[17][17];
   u[17]=r17;
   float64x2_t r16v0=vmulq_f64((float64x2_t){r17,r18},vld1q_f64(A[16]+17));
   float64x2_t r16v1=vmulq_f64((float64x2_t){r19,r20},vld1q_f64(A[16]+19));
   float64x2_t r16v2=vmulq_f64((float64x2_t){r21,r22},vld1q_f64(A[16]+21));
   float64x2_t r16v3=vmulq_f64((float64x2_t){r23,r24},vld1q_f64(A[16]+23));
   __asm__("" : "+w"(r16v0),"+w"(r16v1),"+w"(r16v2),"+w"(r16v3));
   auto dotr16=vaddq_f64(vaddq_f64(r16v0,r16v1),vaddq_f64(r16v2,r16v3));
   double r16=(u[16]-vaddvq_f64(dotr16))*A[16][16];
   u[16]=r16;
   float64x2_t r15v0=vmulq_f64((float64x2_t){r16,r17},vld1q_f64(A[15]+16));
   float64x2_t r15v1=vmulq_f64((float64x2_t){r18,r19},vld1q_f64(A[15]+18));
   float64x2_t r15v2=vmulq_f64((float64x2_t){r20,r21},vld1q_f64(A[15]+20));
   float64x2_t r15v3=vmulq_f64((float64x2_t){r22,r23},vld1q_f64(A[15]+22));
   __asm__("" : "+w"(r15v0),"+w"(r15v1),"+w"(r15v2),"+w"(r15v3));
   auto dotr15=vaddq_f64(vaddq_f64(r15v0,r15v1),vaddq_f64(r15v2,r15v3));
   double r15=(u[15]-__builtin_fma(A[15][24],r24,vaddvq_f64(dotr15)))*A[15][15];
   u[15]=r15;
   float64x2_t r14v0=vmulq_f64((float64x2_t){r15,r16},vld1q_f64(A[14]+15));
   float64x2_t r14v1=vmulq_f64((float64x2_t){r17,r18},vld1q_f64(A[14]+17));
   float64x2_t r14v2=vmulq_f64((float64x2_t){r19,r20},vld1q_f64(A[14]+19));
   float64x2_t r14v3=vmulq_f64((float64x2_t){r21,r22},vld1q_f64(A[14]+21));
   __asm__("" : "+w"(r14v0),"+w"(r14v1),"+w"(r14v2),"+w"(r14v3));
   auto dotr14=vaddq_f64(vaddq_f64(r14v0,r14v1),vaddq_f64(r14v2,r14v3));
   double r14=(u[14]-__builtin_fma(A[14][24],r24,__builtin_fma(A[14][23],r23,vaddvq_f64(dotr14))))*A[14][14];
   u[14]=r14;
   float64x2_t r13v0=vmulq_f64((float64x2_t){r14,r15},vld1q_f64(A[13]+14));
   float64x2_t r13v1=vmulq_f64((float64x2_t){r16,r17},vld1q_f64(A[13]+16));
   float64x2_t r13v2=vmulq_f64((float64x2_t){r18,r19},vld1q_f64(A[13]+18));
   float64x2_t r13v3=vmulq_f64((float64x2_t){r20,r21},vld1q_f64(A[13]+20));
   __asm__("" : "+w"(r13v0),"+w"(r13v1),"+w"(r13v2),"+w"(r13v3));
   auto dotr13=vaddq_f64(vaddq_f64(r13v0,r13v1),vaddq_f64(r13v2,r13v3));
   double r13=(u[13]-__builtin_fma(A[13][24],r24,__builtin_fma(A[13][23],r23,__builtin_fma(A[13][22],r22,vaddvq_f64(dotr13)))))*A[13][13];
   u[13]=r13;
   float64x2_t r12v0=vmulq_f64((float64x2_t){r13,r14},vld1q_f64(A[12]+13));
   float64x2_t r12v1=vmulq_f64((float64x2_t){r15,r16},vld1q_f64(A[12]+15));
   float64x2_t r12v2=vmulq_f64((float64x2_t){r17,r18},vld1q_f64(A[12]+17));
   float64x2_t r12v3=vmulq_f64((float64x2_t){r19,r20},vld1q_f64(A[12]+19));
   __asm__("" : "+w"(r12v0),"+w"(r12v1),"+w"(r12v2),"+w"(r12v3));
   auto dotr12=vaddq_f64(vaddq_f64(r12v0,r12v1),vaddq_f64(r12v2,r12v3));
   double r12=(u[12]-__builtin_fma(A[12][24],r24,__builtin_fma(A[12][23],r23,__builtin_fma(A[12][22],r22,__builtin_fma(A[12][21],r21,vaddvq_f64(dotr12))))))*A[12][12];
   u[12]=r12;
   float64x2_t r11v0=vmulq_f64((float64x2_t){r12,r13},vld1q_f64(A[11]+12));
   float64x2_t r11v1=vmulq_f64((float64x2_t){r14,r15},vld1q_f64(A[11]+14));
   float64x2_t r11v2=vmulq_f64((float64x2_t){r16,r17},vld1q_f64(A[11]+16));
   float64x2_t r11v3=vmulq_f64((float64x2_t){r18,r19},vld1q_f64(A[11]+18));
   __asm__("" : "+w"(r11v0),"+w"(r11v1),"+w"(r11v2),"+w"(r11v3));
   auto dotr11=vaddq_f64(vaddq_f64(r11v0,r11v1),vaddq_f64(r11v2,r11v3));
   double r11=(u[11]-__builtin_fma(A[11][24],r24,__builtin_fma(A[11][23],r23,__builtin_fma(A[11][22],r22,__builtin_fma(A[11][21],r21,__builtin_fma(A[11][20],r20,vaddvq_f64(dotr11)))))))*A[11][11];
   u[11]=r11;
   float64x2_t r10v0=vmulq_f64((float64x2_t){r11,r12},vld1q_f64(A[10]+11));
   float64x2_t r10v1=vmulq_f64((float64x2_t){r13,r14},vld1q_f64(A[10]+13));
   float64x2_t r10v2=vmulq_f64((float64x2_t){r15,r16},vld1q_f64(A[10]+15));
   float64x2_t r10v3=vmulq_f64((float64x2_t){r17,r18},vld1q_f64(A[10]+17));
   __asm__("" : "+w"(r10v0),"+w"(r10v1),"+w"(r10v2),"+w"(r10v3));
   auto dotr10=vaddq_f64(vaddq_f64(r10v0,r10v1),vaddq_f64(r10v2,r10v3));
   double r10=(u[10]-__builtin_fma(A[10][24],r24,__builtin_fma(A[10][23],r23,__builtin_fma(A[10][22],r22,__builtin_fma(A[10][21],r21,__builtin_fma(A[10][20],r20,__builtin_fma(A[10][19],r19,vaddvq_f64(dotr10))))))))*A[10][10];
   u[10]=r10;
   float64x2_t r9v0=vmulq_f64((float64x2_t){r10,r11},vld1q_f64(A[9]+10));
   float64x2_t r9v1=vmulq_f64((float64x2_t){r12,r13},vld1q_f64(A[9]+12));
   float64x2_t r9v2=vmulq_f64((float64x2_t){r14,r15},vld1q_f64(A[9]+14));
   float64x2_t r9v3=vmulq_f64((float64x2_t){r16,r17},vld1q_f64(A[9]+16));
   __asm__("" : "+w"(r9v0),"+w"(r9v1),"+w"(r9v2),"+w"(r9v3));
   auto dotr9=vaddq_f64(vaddq_f64(r9v0,r9v1),vaddq_f64(r9v2,r9v3));
   double r9=(u[9]-__builtin_fma(A[9][24],r24,__builtin_fma(A[9][23],r23,__builtin_fma(A[9][22],r22,__builtin_fma(A[9][21],r21,__builtin_fma(A[9][20],r20,__builtin_fma(A[9][19],r19,__builtin_fma(A[9][18],r18,vaddvq_f64(dotr9)))))))))*A[9][9];
   u[9]=r9;
   float64x2_t r8v0=vmulq_f64((float64x2_t){r9,r10},vld1q_f64(A[8]+9));
   float64x2_t r8v1=vmulq_f64((float64x2_t){r11,r12},vld1q_f64(A[8]+11));
   float64x2_t r8v2=vmulq_f64((float64x2_t){r13,r14},vld1q_f64(A[8]+13));
   float64x2_t r8v3=vmulq_f64((float64x2_t){r15,r16},vld1q_f64(A[8]+15));
   r8v0=vfmaq_f64(r8v0,(float64x2_t){r17,r18},vld1q_f64(A[8]+17));
   r8v1=vfmaq_f64(r8v1,(float64x2_t){r19,r20},vld1q_f64(A[8]+19));
   r8v2=vfmaq_f64(r8v2,(float64x2_t){r21,r22},vld1q_f64(A[8]+21));
   r8v3=vfmaq_f64(r8v3,(float64x2_t){r23,r24},vld1q_f64(A[8]+23));
   __asm__("" : "+w"(r8v0),"+w"(r8v1),"+w"(r8v2),"+w"(r8v3));
   auto dotr8=vaddq_f64(vaddq_f64(r8v0,r8v1),vaddq_f64(r8v2,r8v3));
   double r8=(u[8]-vaddvq_f64(dotr8))*A[8][8];
   u[8]=r8;
   float64x2_t r7v0=vmulq_f64((float64x2_t){r8,r9},vld1q_f64(A[7]+8));
   float64x2_t r7v1=vmulq_f64((float64x2_t){r10,r11},vld1q_f64(A[7]+10));
   float64x2_t r7v2=vmulq_f64((float64x2_t){r12,r13},vld1q_f64(A[7]+12));
   float64x2_t r7v3=vmulq_f64((float64x2_t){r14,r15},vld1q_f64(A[7]+14));
   r7v0=vfmaq_f64(r7v0,(float64x2_t){r16,r17},vld1q_f64(A[7]+16));
   r7v1=vfmaq_f64(r7v1,(float64x2_t){r18,r19},vld1q_f64(A[7]+18));
   r7v2=vfmaq_f64(r7v2,(float64x2_t){r20,r21},vld1q_f64(A[7]+20));
   r7v3=vfmaq_f64(r7v3,(float64x2_t){r22,r23},vld1q_f64(A[7]+22));
   __asm__("" : "+w"(r7v0),"+w"(r7v1),"+w"(r7v2),"+w"(r7v3));
   auto dotr7=vaddq_f64(vaddq_f64(r7v0,r7v1),vaddq_f64(r7v2,r7v3));
   double r7=(u[7]-__builtin_fma(A[7][24],r24,vaddvq_f64(dotr7)))*A[7][7];
   u[7]=r7;
   float64x2_t r6v0=vmulq_f64((float64x2_t){r7,r8},vld1q_f64(A[6]+7));
   float64x2_t r6v1=vmulq_f64((float64x2_t){r9,r10},vld1q_f64(A[6]+9));
   float64x2_t r6v2=vmulq_f64((float64x2_t){r11,r12},vld1q_f64(A[6]+11));
   float64x2_t r6v3=vmulq_f64((float64x2_t){r13,r14},vld1q_f64(A[6]+13));
   r6v0=vfmaq_f64(r6v0,(float64x2_t){r15,r16},vld1q_f64(A[6]+15));
   r6v1=vfmaq_f64(r6v1,(float64x2_t){r17,r18},vld1q_f64(A[6]+17));
   r6v2=vfmaq_f64(r6v2,(float64x2_t){r19,r20},vld1q_f64(A[6]+19));
   r6v3=vfmaq_f64(r6v3,(float64x2_t){r21,r22},vld1q_f64(A[6]+21));
   __asm__("" : "+w"(r6v0),"+w"(r6v1),"+w"(r6v2),"+w"(r6v3));
   auto dotr6=vaddq_f64(vaddq_f64(r6v0,r6v1),vaddq_f64(r6v2,r6v3));
   double r6=(u[6]-__builtin_fma(A[6][24],r24,__builtin_fma(A[6][23],r23,vaddvq_f64(dotr6))))*A[6][6];
   u[6]=r6;
   float64x2_t r5v0=vmulq_f64((float64x2_t){r6,r7},vld1q_f64(A[5]+6));
   float64x2_t r5v1=vmulq_f64((float64x2_t){r8,r9},vld1q_f64(A[5]+8));
   float64x2_t r5v2=vmulq_f64((float64x2_t){r10,r11},vld1q_f64(A[5]+10));
   float64x2_t r5v3=vmulq_f64((float64x2_t){r12,r13},vld1q_f64(A[5]+12));
   r5v0=vfmaq_f64(r5v0,(float64x2_t){r14,r15},vld1q_f64(A[5]+14));
   r5v1=vfmaq_f64(r5v1,(float64x2_t){r16,r17},vld1q_f64(A[5]+16));
   r5v2=vfmaq_f64(r5v2,(float64x2_t){r18,r19},vld1q_f64(A[5]+18));
   r5v3=vfmaq_f64(r5v3,(float64x2_t){r20,r21},vld1q_f64(A[5]+20));
   __asm__("" : "+w"(r5v0),"+w"(r5v1),"+w"(r5v2),"+w"(r5v3));
   auto dotr5=vaddq_f64(vaddq_f64(r5v0,r5v1),vaddq_f64(r5v2,r5v3));
   double r5=(u[5]-__builtin_fma(A[5][24],r24,__builtin_fma(A[5][23],r23,__builtin_fma(A[5][22],r22,vaddvq_f64(dotr5)))))*A[5][5];
   u[5]=r5;
   float64x2_t r4v0=vmulq_f64((float64x2_t){r5,r6},vld1q_f64(A[4]+5));
   float64x2_t r4v1=vmulq_f64((float64x2_t){r7,r8},vld1q_f64(A[4]+7));
   float64x2_t r4v2=vmulq_f64((float64x2_t){r9,r10},vld1q_f64(A[4]+9));
   float64x2_t r4v3=vmulq_f64((float64x2_t){r11,r12},vld1q_f64(A[4]+11));
   r4v0=vfmaq_f64(r4v0,(float64x2_t){r13,r14},vld1q_f64(A[4]+13));
   r4v1=vfmaq_f64(r4v1,(float64x2_t){r15,r16},vld1q_f64(A[4]+15));
   r4v2=vfmaq_f64(r4v2,(float64x2_t){r17,r18},vld1q_f64(A[4]+17));
   r4v3=vfmaq_f64(r4v3,(float64x2_t){r19,r20},vld1q_f64(A[4]+19));
   __asm__("" : "+w"(r4v0),"+w"(r4v1),"+w"(r4v2),"+w"(r4v3));
   auto dotr4=vaddq_f64(vaddq_f64(r4v0,r4v1),vaddq_f64(r4v2,r4v3));
   double r4=(u[4]-__builtin_fma(A[4][24],r24,__builtin_fma(A[4][23],r23,__builtin_fma(A[4][22],r22,__builtin_fma(A[4][21],r21,vaddvq_f64(dotr4))))))*A[4][4];
   u[4]=r4;
   float64x2_t r3v0=vmulq_f64((float64x2_t){r4,r5},vld1q_f64(A[3]+4));
   float64x2_t r3v1=vmulq_f64((float64x2_t){r6,r7},vld1q_f64(A[3]+6));
   float64x2_t r3v2=vmulq_f64((float64x2_t){r8,r9},vld1q_f64(A[3]+8));
   float64x2_t r3v3=vmulq_f64((float64x2_t){r10,r11},vld1q_f64(A[3]+10));
   r3v0=vfmaq_f64(r3v0,(float64x2_t){r12,r13},vld1q_f64(A[3]+12));
   r3v1=vfmaq_f64(r3v1,(float64x2_t){r14,r15},vld1q_f64(A[3]+14));
   r3v2=vfmaq_f64(r3v2,(float64x2_t){r16,r17},vld1q_f64(A[3]+16));
   r3v3=vfmaq_f64(r3v3,(float64x2_t){r18,r19},vld1q_f64(A[3]+18));
   __asm__("" : "+w"(r3v0),"+w"(r3v1),"+w"(r3v2),"+w"(r3v3));
   auto dotr3=vaddq_f64(vaddq_f64(r3v0,r3v1),vaddq_f64(r3v2,r3v3));
   double r3=(u[3]-__builtin_fma(A[3][24],r24,__builtin_fma(A[3][23],r23,__builtin_fma(A[3][22],r22,__builtin_fma(A[3][21],r21,__builtin_fma(A[3][20],r20,vaddvq_f64(dotr3)))))))*A[3][3];
   u[3]=r3;
   float64x2_t r2v0=vmulq_f64((float64x2_t){r3,r4},vld1q_f64(A[2]+3));
   float64x2_t r2v1=vmulq_f64((float64x2_t){r5,r6},vld1q_f64(A[2]+5));
   float64x2_t r2v2=vmulq_f64((float64x2_t){r7,r8},vld1q_f64(A[2]+7));
   float64x2_t r2v3=vmulq_f64((float64x2_t){r9,r10},vld1q_f64(A[2]+9));
   r2v0=vfmaq_f64(r2v0,(float64x2_t){r11,r12},vld1q_f64(A[2]+11));
   r2v1=vfmaq_f64(r2v1,(float64x2_t){r13,r14},vld1q_f64(A[2]+13));
   r2v2=vfmaq_f64(r2v2,(float64x2_t){r15,r16},vld1q_f64(A[2]+15));
   r2v3=vfmaq_f64(r2v3,(float64x2_t){r17,r18},vld1q_f64(A[2]+17));
   __asm__("" : "+w"(r2v0),"+w"(r2v1),"+w"(r2v2),"+w"(r2v3));
   auto dotr2=vaddq_f64(vaddq_f64(r2v0,r2v1),vaddq_f64(r2v2,r2v3));
   double r2=(u[2]-__builtin_fma(A[2][24],r24,__builtin_fma(A[2][23],r23,__builtin_fma(A[2][22],r22,__builtin_fma(A[2][21],r21,__builtin_fma(A[2][20],r20,__builtin_fma(A[2][19],r19,vaddvq_f64(dotr2))))))))*A[2][2];
   u[2]=r2;
   float64x2_t r1v0=vmulq_f64((float64x2_t){r2,r3},vld1q_f64(A[1]+2));
   float64x2_t r1v1=vmulq_f64((float64x2_t){r4,r5},vld1q_f64(A[1]+4));
   float64x2_t r1v2=vmulq_f64((float64x2_t){r6,r7},vld1q_f64(A[1]+6));
   float64x2_t r1v3=vmulq_f64((float64x2_t){r8,r9},vld1q_f64(A[1]+8));
   r1v0=vfmaq_f64(r1v0,(float64x2_t){r10,r11},vld1q_f64(A[1]+10));
   r1v1=vfmaq_f64(r1v1,(float64x2_t){r12,r13},vld1q_f64(A[1]+12));
   r1v2=vfmaq_f64(r1v2,(float64x2_t){r14,r15},vld1q_f64(A[1]+14));
   r1v3=vfmaq_f64(r1v3,(float64x2_t){r16,r17},vld1q_f64(A[1]+16));
   __asm__("" : "+w"(r1v0),"+w"(r1v1),"+w"(r1v2),"+w"(r1v3));
   auto dotr1=vaddq_f64(vaddq_f64(r1v0,r1v1),vaddq_f64(r1v2,r1v3));
   double r1=(u[1]-__builtin_fma(A[1][24],r24,__builtin_fma(A[1][23],r23,__builtin_fma(A[1][22],r22,__builtin_fma(A[1][21],r21,__builtin_fma(A[1][20],r20,__builtin_fma(A[1][19],r19,__builtin_fma(A[1][18],r18,vaddvq_f64(dotr1)))))))))*A[1][1];
   u[1]=r1;
   float64x2_t r0v0=vmulq_f64((float64x2_t){r1,r2},vld1q_f64(A[0]+1));
   float64x2_t r0v1=vmulq_f64((float64x2_t){r3,r4},vld1q_f64(A[0]+3));
   float64x2_t r0v2=vmulq_f64((float64x2_t){r5,r6},vld1q_f64(A[0]+5));
   float64x2_t r0v3=vmulq_f64((float64x2_t){r7,r8},vld1q_f64(A[0]+7));
   r0v0=vfmaq_f64(r0v0,(float64x2_t){r9,r10},vld1q_f64(A[0]+9));
   r0v1=vfmaq_f64(r0v1,(float64x2_t){r11,r12},vld1q_f64(A[0]+11));
   r0v2=vfmaq_f64(r0v2,(float64x2_t){r13,r14},vld1q_f64(A[0]+13));
   r0v3=vfmaq_f64(r0v3,(float64x2_t){r15,r16},vld1q_f64(A[0]+15));
   r0v0=vfmaq_f64(r0v0,(float64x2_t){r17,r18},vld1q_f64(A[0]+17));
   r0v1=vfmaq_f64(r0v1,(float64x2_t){r19,r20},vld1q_f64(A[0]+19));
   r0v2=vfmaq_f64(r0v2,(float64x2_t){r21,r22},vld1q_f64(A[0]+21));
   r0v3=vfmaq_f64(r0v3,(float64x2_t){r23,r24},vld1q_f64(A[0]+23));
   __asm__("" : "+w"(r0v0),"+w"(r0v1),"+w"(r0v2),"+w"(r0v3));
   auto dotr0=vaddq_f64(vaddq_f64(r0v0,r0v1),vaddq_f64(r0v2,r0v3));
   double r0=(u[0]-vaddvq_f64(dotr0))*A[0][0];
   u[0]=r0;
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
 // A perturbation to the current path at fixed fitted parameters changes O,
 // the projection of grid values onto the observed years. It never changes
 // the grid policy, the fitted transition P or any Bellman knot.
 Type *paired=nullptr;
 const double *shifted_O=nullptr;
 double *shifted_wait=nullptr;
 double paired_first[13*K];
 double radius[2]={1e300,1e300};
 bool cut[2]={false,false};
 int T,S;double b;Side dir[2];
 vector<double> J,H0,Vo,tails,vg;
 double err=0.;
 // Solve W0 = beta P log(exp(X)+exp(W0)) and return inclusive values relative to waiting.
 void init(int s,int t,const double*x,const double*P,const double*O,double beta,double bb,double scale,double *wait){
  if(s!=25||t!=13)throw 22;
  S=s;T=t;b=bb;Lin A;
  if(paired){ paired->S=s;paired->T=t;paired->b=b; }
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
   if(paired)for(int l=0;l<T;l++)shifted_wait[l]=beta*dot(shifted_O+l*S,V,S);
  }else fill_n(wait,T,0.);
  for(int j=0;j<S;j++){J[j]=x[j]-Vo[j];H0[j]=sp(-J[j]);}
  // Both half-lines begin at zero, with the same Bellman solution and jets.
  double origin[K][25],first[13*K];
  double bp[25*25];
  for(int l=0;l<25*25;l++)bp[l]=-b*P[l];
  for(int side=0;side<2;side++){
    build(side,P,O,scale,A,origin,first,bp);
    if(paired){
      paired->dir[side].x=dir[side].x;
      paired->dir[side].inv=dir[side].inv;
      paired->cut[side]=cut[side];
    }
  }
 }
 void build(int side,const double*P,const double*O,double scale,Lin&A,double (&origin)[K][25],double *first,const double *bp){
   const double sign=side?1.:-1.;
   constexpr int S=25, T=13;
   double h[K][MAXS]={},z[K][MAXS],d[K][MAXS],p[MAXS],tmp[MAXS];
   Side &L=dir[side]; L.x.reserve(64);L.inv.reserve(64);L.poly.reserve(20*T);
   double ab[2][13*K];double *last=ab[0],*now=ab[1];
   double twin[2][13*K];double *previous=twin[0],*other=twin[1];
   if(paired)paired->dir[side].poly.reserve(20*T);
   double v=0.,step=0.;
   for(int index=0;index<=800;index++){
    if(index==0 && side){
      for(int k=0;k<K;k++)copy_n(origin[k],25,h[k]);
      copy_n(first,13*K,now);
    }else{
    bool solved=false;
    if(index==0){
      for(int j=0;j<S;j++){p[j]=sm(-J[j]);d[0][j]=0.;}
      A.form(S,bp,p,-1.);solved=true;
    }else for(int it=0;it<22;it++){
     for(int j=0;j<S;j++){
      double y=h[0][j]-J[j];
      double ex=exp(-fabs(y));
      p[j]=(y>=0 && y<=680.)?1./(1.+ex):sm(y);
      d[0][j]=(max(0.,y)+log1p(ex))-H0[j];
     }
     double mx=0;
     for(int j=0;j<S;j++){
      tmp[j]=__builtin_fma(b,inner<25>(P+j*S,d[0])-v,v-h[0][j]);mx=max(mx,abs(tmp[j]));
     }
     A.form(S,bp,p,-1.);
     if(mx<2.e-12+2e-15*fabs(v)){
      err=max(mx,err);solved=true;break;
     }
     A.solve(tmp);
     for(int j=0;j<S;j++)h[0][j]+=tmp[j];
    }
    if(!solved||!isfinite(h[0][0]))throw 2;
    // Taylor coefficients of D=sp(H-J)-sp(-J), z=sigmoid(H-J), H=(1-b)v+bP D.
    for(int j=0;j<S;j++)z[0][j]=p[j];
    #pragma clang loop unroll(full)
    for(int l=1;l<K;l++){
     if(l==1){
       fill_n(h[l],S,1.-b);
       fill_n(d[l],S,0.);
     }else{
       for(int j=0;j<S;j++){
         double a=0.;
         #pragma clang loop unroll(full)
         for(int k=1;k<l;k++)a=__builtin_fma(k*h[k][j],z[l-k][j],a);
         d[l][j]=a/l;
       }
       for(int j=0;j<S;j++)h[l][j]=b*inner<25>(P+S*j,d[l]);
     }
     A.solve(h[l]);
     for(int j=0;j<S;j++)d[l][j]=__builtin_fma(p[j],h[l][j],d[l][j]);
     if(l+1<K){
       for(int j=0;j<S;j++){
        double a=0.;
        #pragma clang loop unroll(full)
        for(int k=1;k<l;k++)a=__builtin_fma(d[k][j],k*z[l-k][j],a);
        z[l][j]=__builtin_fma(d[l][j],1.-p[j],-a/l);
       }
     }
    }
    for(int l=0;l<T;l++){
     for(int k=0;k<K;k++)now[l*K+k]=__builtin_fma(b,inner<25>(O+l*S,d[k])-(k==0?v:k==1?1.:0.),(k==0?v:k==1?1.:0.));
    }
    if(index==0){
      for(int k=0;k<K;k++)copy_n(h[k],25,origin[k]);
      copy_n(now,13*K,first);
    }
    }
    if(paired){
       if(index==0&&side)copy_n(paired_first,T*K,other);
       else {
         for(int l=0;l<T;l++){
           for(int k=0;k<K;k++)other[l*K+k]=__builtin_fma(b,inner<25>(shifted_O+l*S,d[k])-(k==0?v:k==1?1.:0.),(k==0?v:k==1?1.:0.));
         }
         if(index==0)copy_n(other,T*K,paired_first);
       }
       if(index)for(int l=0;l<T;l++){
         Poly r;r.set(previous+l*K,other+l*K,step);paired->dir[side].poly.push_back(r);
       }
       swap(previous,other);
    }
    L.x.push_back(fabs(v));
    if(index){
     L.inv.push_back(1./step);
     for(int l=0;l<T;l++){
      Poly r;r.set(last+l*K,now+l*K,step);L.poly.push_back(r);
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
