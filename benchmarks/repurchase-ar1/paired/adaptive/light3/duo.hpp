using Pair=float64x2_t;
__attribute__((always_inline)) inline Pair ordered_add(Pair a,Pair b){
  auto c=vaddq_f64(a,b);
  __asm__("" : "+w"(c));
  return c;
}
struct DoubleSystem{
  Pair C[25][25];
  // Each vector contains one scalar from each of the two independent grids.
  // The elimination order down each column is the scalar order.
// Interleave consecutive rows. Each coefficient keeps the original
  // sequence of rounded pivot updates and the original reciprocal.
  template<int i,int b> __attribute__((always_inline)) inline void factor(){
    #pragma clang loop unroll(full)
    for(int j=i;j<i+b;j++){
      Pair inv=vdivq_f64(vdupq_n_f64(1.),C[j][j]);C[j][j]=inv;
      #pragma clang loop unroll(full)
      for(int l=j+1;l<i+b;l++){
        Pair u=vmulq_f64(C[l][j],inv);C[l][j]=u;
        #pragma clang loop unroll(full)
        for(int k=j+1;k<25;k++)C[l][k]=vfmsq_f64(C[l][k],C[j][k],u);
      }
    }
    constexpr int width=3;
    static_assert(24%width==0 && b%width==0);
    #pragma clang loop unroll(disable)
    for(int l=i+b;l<24;l+=width){
      Pair q[b][width];
      #pragma clang loop unroll(full)
      for(int j=0;j<b;j++){
        #pragma clang loop unroll(full)
        for(int r=0;r<width;r++){
          Pair u=C[l+r][i+j];
          #pragma clang loop unroll(full)
          for(int m=0;m<j;m++)u=vfmsq_f64(u,q[m][r],C[i+m][i+j]);
          C[l+r][i+j]=q[j][r]=vmulq_f64(u,C[i+j][i+j]);
        }
      }
      #pragma clang loop unroll_count(4)
      for(int k=i+b;k<25;k++){
         Pair u[width];
         #pragma clang loop unroll(full)
         for(int r=0;r<width;r++)u[r]=C[l+r][k];
         #pragma clang loop unroll(full)
         for(int j=0;j<b;j++){
           Pair pivot=C[i+j][k];
           #pragma clang loop unroll(full)
           for(int r=0;r<width;r++)u[r]=vfmsq_f64(u[r],pivot,q[j][r]);
         }
         #pragma clang loop unroll(full)
         for(int r=0;r<width;r++)C[l+r][k]=u[r];
      }
    }
    Pair q[b];
    #pragma clang loop unroll(full)
    for(int j=0;j<b;j++){
      Pair u=C[24][i+j];
      #pragma clang loop unroll(full)
      for(int m=0;m<j;m++)u=vfmsq_f64(u,q[m],C[i+m][i+j]);
      C[24][i+j]=q[j]=vmulq_f64(u,C[i+j][i+j]);
    }
    #pragma clang loop unroll(full)
    for(int k=i+b;k<25;k++){
       Pair u=C[24][k];
       #pragma clang loop unroll(full)
       for(int j=0;j<b;j++)u=vfmsq_f64(u,C[i+j][k],q[j]);
       C[24][k]=u;
    }
  }

  __attribute__((noinline)) void form(const double *bp,const double *p,const double *q){
    Pair z[25];
    for(int j=0;j<25;j++)z[j]=Pair{p[j],q[j]};
    for(int i=0;i<25;i++){
      #pragma clang loop unroll(full)
      for(int j=0;j<25;j++)C[i][j]=vmulq_n_f64(z[j],bp[i*25+j]);
      C[i][i]=vaddq_f64(C[i][i],vdupq_n_f64(1.));
    }
    factor<0,3>();factor<3,3>();factor<6,3>();factor<9,3>();factor<12,3>();factor<15,3>();factor<18,3>();factor<21,3>();
    C[24][24]=vdivq_f64(vdupq_n_f64(1.),C[24][24]);
  }
  __attribute__((noinline)) void solve(Pair* __restrict u) const {
   #pragma clang fp reassociate(off) contract(off)

   Pair f0=u[0];
   Pair prodf1=vfmaq_f64(vdupq_n_f64(0.),C[1][0],f0); __asm__("" : "+w"(prodf1));
   Pair f1=vsubq_f64(u[1],prodf1);
   Pair f2=vsubq_f64(u[2],vfmaq_f64(vfmaq_f64(vdupq_n_f64(0.),C[2][0],f0),C[2][1],f1));
   Pair f3=vsubq_f64(u[3],vfmaq_f64(vfmaq_f64(vfmaq_f64(vdupq_n_f64(0.),C[3][0],f0),C[3][1],f1),C[3][2],f2));
   Pair f4=vsubq_f64(u[4],vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vdupq_n_f64(0.),C[4][0],f0),C[4][1],f1),C[4][2],f2),C[4][3],f3));
   Pair f5=vsubq_f64(u[5],vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vdupq_n_f64(0.),C[5][0],f0),C[5][1],f1),C[5][2],f2),C[5][3],f3),C[5][4],f4));
   Pair f6=vsubq_f64(u[6],vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vdupq_n_f64(0.),C[6][0],f0),C[6][1],f1),C[6][2],f2),C[6][3],f3),C[6][4],f4),C[6][5],f5));
   Pair f7=vsubq_f64(u[7],vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vdupq_n_f64(0.),C[7][0],f0),C[7][1],f1),C[7][2],f2),C[7][3],f3),C[7][4],f4),C[7][5],f5),C[7][6],f6));
   auto f8_s0=vmulq_f64(C[8][0],f0);
   auto f8_s1=vmulq_f64(C[8][1],f1);
   auto f8_s2=vmulq_f64(C[8][2],f2);
   auto f8_s3=vmulq_f64(C[8][3],f3);
   auto f8_s4=vmulq_f64(C[8][4],f4);
   auto f8_s5=vmulq_f64(C[8][5],f5);
   auto f8_s6=vmulq_f64(C[8][6],f6);
   auto f8_s7=vmulq_f64(C[8][7],f7);
   __asm__("" : "+w"(f8_s0),"+w"(f8_s1),"+w"(f8_s2),"+w"(f8_s3));
   __asm__("" : "+w"(f8_s4),"+w"(f8_s5),"+w"(f8_s6),"+w"(f8_s7));
   Pair f8=vsubq_f64(u[8],ordered_add(ordered_add(ordered_add(f8_s0,f8_s2),ordered_add(f8_s4,f8_s6)),ordered_add(ordered_add(f8_s1,f8_s3),ordered_add(f8_s5,f8_s7))));
   auto f9_s0=vmulq_f64(C[9][0],f0);
   auto f9_s1=vmulq_f64(C[9][1],f1);
   auto f9_s2=vmulq_f64(C[9][2],f2);
   auto f9_s3=vmulq_f64(C[9][3],f3);
   auto f9_s4=vmulq_f64(C[9][4],f4);
   auto f9_s5=vmulq_f64(C[9][5],f5);
   auto f9_s6=vmulq_f64(C[9][6],f6);
   auto f9_s7=vmulq_f64(C[9][7],f7);
   __asm__("" : "+w"(f9_s0),"+w"(f9_s1),"+w"(f9_s2),"+w"(f9_s3));
   __asm__("" : "+w"(f9_s4),"+w"(f9_s5),"+w"(f9_s6),"+w"(f9_s7));
   Pair f9=vsubq_f64(u[9],vfmaq_f64(ordered_add(ordered_add(ordered_add(f9_s0,f9_s2),ordered_add(f9_s4,f9_s6)),ordered_add(ordered_add(f9_s1,f9_s3),ordered_add(f9_s5,f9_s7))),C[9][8],f8));
   auto f10_s0=vmulq_f64(C[10][0],f0);
   auto f10_s1=vmulq_f64(C[10][1],f1);
   auto f10_s2=vmulq_f64(C[10][2],f2);
   auto f10_s3=vmulq_f64(C[10][3],f3);
   auto f10_s4=vmulq_f64(C[10][4],f4);
   auto f10_s5=vmulq_f64(C[10][5],f5);
   auto f10_s6=vmulq_f64(C[10][6],f6);
   auto f10_s7=vmulq_f64(C[10][7],f7);
   __asm__("" : "+w"(f10_s0),"+w"(f10_s1),"+w"(f10_s2),"+w"(f10_s3));
   __asm__("" : "+w"(f10_s4),"+w"(f10_s5),"+w"(f10_s6),"+w"(f10_s7));
   Pair f10=vsubq_f64(u[10],vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(f10_s0,f10_s2),ordered_add(f10_s4,f10_s6)),ordered_add(ordered_add(f10_s1,f10_s3),ordered_add(f10_s5,f10_s7))),C[10][8],f8),C[10][9],f9));
   auto f11_s0=vmulq_f64(C[11][0],f0);
   auto f11_s1=vmulq_f64(C[11][1],f1);
   auto f11_s2=vmulq_f64(C[11][2],f2);
   auto f11_s3=vmulq_f64(C[11][3],f3);
   auto f11_s4=vmulq_f64(C[11][4],f4);
   auto f11_s5=vmulq_f64(C[11][5],f5);
   auto f11_s6=vmulq_f64(C[11][6],f6);
   auto f11_s7=vmulq_f64(C[11][7],f7);
   __asm__("" : "+w"(f11_s0),"+w"(f11_s1),"+w"(f11_s2),"+w"(f11_s3));
   __asm__("" : "+w"(f11_s4),"+w"(f11_s5),"+w"(f11_s6),"+w"(f11_s7));
   Pair f11=vsubq_f64(u[11],vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(f11_s0,f11_s2),ordered_add(f11_s4,f11_s6)),ordered_add(ordered_add(f11_s1,f11_s3),ordered_add(f11_s5,f11_s7))),C[11][8],f8),C[11][9],f9),C[11][10],f10));
   auto f12_s0=vmulq_f64(C[12][0],f0);
   auto f12_s1=vmulq_f64(C[12][1],f1);
   auto f12_s2=vmulq_f64(C[12][2],f2);
   auto f12_s3=vmulq_f64(C[12][3],f3);
   auto f12_s4=vmulq_f64(C[12][4],f4);
   auto f12_s5=vmulq_f64(C[12][5],f5);
   auto f12_s6=vmulq_f64(C[12][6],f6);
   auto f12_s7=vmulq_f64(C[12][7],f7);
   __asm__("" : "+w"(f12_s0),"+w"(f12_s1),"+w"(f12_s2),"+w"(f12_s3));
   __asm__("" : "+w"(f12_s4),"+w"(f12_s5),"+w"(f12_s6),"+w"(f12_s7));
   Pair f12=vsubq_f64(u[12],vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(f12_s0,f12_s2),ordered_add(f12_s4,f12_s6)),ordered_add(ordered_add(f12_s1,f12_s3),ordered_add(f12_s5,f12_s7))),C[12][8],f8),C[12][9],f9),C[12][10],f10),C[12][11],f11));
   auto f13_s0=vmulq_f64(C[13][0],f0);
   auto f13_s1=vmulq_f64(C[13][1],f1);
   auto f13_s2=vmulq_f64(C[13][2],f2);
   auto f13_s3=vmulq_f64(C[13][3],f3);
   auto f13_s4=vmulq_f64(C[13][4],f4);
   auto f13_s5=vmulq_f64(C[13][5],f5);
   auto f13_s6=vmulq_f64(C[13][6],f6);
   auto f13_s7=vmulq_f64(C[13][7],f7);
   __asm__("" : "+w"(f13_s0),"+w"(f13_s1),"+w"(f13_s2),"+w"(f13_s3));
   __asm__("" : "+w"(f13_s4),"+w"(f13_s5),"+w"(f13_s6),"+w"(f13_s7));
   Pair f13=vsubq_f64(u[13],vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(f13_s0,f13_s2),ordered_add(f13_s4,f13_s6)),ordered_add(ordered_add(f13_s1,f13_s3),ordered_add(f13_s5,f13_s7))),C[13][8],f8),C[13][9],f9),C[13][10],f10),C[13][11],f11),C[13][12],f12));
   auto f14_s0=vmulq_f64(C[14][0],f0);
   auto f14_s1=vmulq_f64(C[14][1],f1);
   auto f14_s2=vmulq_f64(C[14][2],f2);
   auto f14_s3=vmulq_f64(C[14][3],f3);
   auto f14_s4=vmulq_f64(C[14][4],f4);
   auto f14_s5=vmulq_f64(C[14][5],f5);
   auto f14_s6=vmulq_f64(C[14][6],f6);
   auto f14_s7=vmulq_f64(C[14][7],f7);
   __asm__("" : "+w"(f14_s0),"+w"(f14_s1),"+w"(f14_s2),"+w"(f14_s3));
   __asm__("" : "+w"(f14_s4),"+w"(f14_s5),"+w"(f14_s6),"+w"(f14_s7));
   Pair f14=vsubq_f64(u[14],vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(f14_s0,f14_s2),ordered_add(f14_s4,f14_s6)),ordered_add(ordered_add(f14_s1,f14_s3),ordered_add(f14_s5,f14_s7))),C[14][8],f8),C[14][9],f9),C[14][10],f10),C[14][11],f11),C[14][12],f12),C[14][13],f13));
   auto f15_s0=vmulq_f64(C[15][0],f0);
   auto f15_s1=vmulq_f64(C[15][1],f1);
   auto f15_s2=vmulq_f64(C[15][2],f2);
   auto f15_s3=vmulq_f64(C[15][3],f3);
   auto f15_s4=vmulq_f64(C[15][4],f4);
   auto f15_s5=vmulq_f64(C[15][5],f5);
   auto f15_s6=vmulq_f64(C[15][6],f6);
   auto f15_s7=vmulq_f64(C[15][7],f7);
   __asm__("" : "+w"(f15_s0),"+w"(f15_s1),"+w"(f15_s2),"+w"(f15_s3));
   __asm__("" : "+w"(f15_s4),"+w"(f15_s5),"+w"(f15_s6),"+w"(f15_s7));
   Pair f15=vsubq_f64(u[15],vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(f15_s0,f15_s2),ordered_add(f15_s4,f15_s6)),ordered_add(ordered_add(f15_s1,f15_s3),ordered_add(f15_s5,f15_s7))),C[15][8],f8),C[15][9],f9),C[15][10],f10),C[15][11],f11),C[15][12],f12),C[15][13],f13),C[15][14],f14));
   auto f16_s0=vfmaq_f64(vmulq_f64(C[16][0],f0),C[16][8],f8);
   auto f16_s1=vfmaq_f64(vmulq_f64(C[16][1],f1),C[16][9],f9);
   auto f16_s2=vfmaq_f64(vmulq_f64(C[16][2],f2),C[16][10],f10);
   auto f16_s3=vfmaq_f64(vmulq_f64(C[16][3],f3),C[16][11],f11);
   auto f16_s4=vfmaq_f64(vmulq_f64(C[16][4],f4),C[16][12],f12);
   auto f16_s5=vfmaq_f64(vmulq_f64(C[16][5],f5),C[16][13],f13);
   auto f16_s6=vfmaq_f64(vmulq_f64(C[16][6],f6),C[16][14],f14);
   auto f16_s7=vfmaq_f64(vmulq_f64(C[16][7],f7),C[16][15],f15);
   __asm__("" : "+w"(f16_s0),"+w"(f16_s1),"+w"(f16_s2),"+w"(f16_s3));
   __asm__("" : "+w"(f16_s4),"+w"(f16_s5),"+w"(f16_s6),"+w"(f16_s7));
   Pair f16=vsubq_f64(u[16],ordered_add(ordered_add(ordered_add(f16_s0,f16_s2),ordered_add(f16_s4,f16_s6)),ordered_add(ordered_add(f16_s1,f16_s3),ordered_add(f16_s5,f16_s7))));
   auto f17_s0=vfmaq_f64(vmulq_f64(C[17][0],f0),C[17][8],f8);
   auto f17_s1=vfmaq_f64(vmulq_f64(C[17][1],f1),C[17][9],f9);
   auto f17_s2=vfmaq_f64(vmulq_f64(C[17][2],f2),C[17][10],f10);
   auto f17_s3=vfmaq_f64(vmulq_f64(C[17][3],f3),C[17][11],f11);
   auto f17_s4=vfmaq_f64(vmulq_f64(C[17][4],f4),C[17][12],f12);
   auto f17_s5=vfmaq_f64(vmulq_f64(C[17][5],f5),C[17][13],f13);
   auto f17_s6=vfmaq_f64(vmulq_f64(C[17][6],f6),C[17][14],f14);
   auto f17_s7=vfmaq_f64(vmulq_f64(C[17][7],f7),C[17][15],f15);
   __asm__("" : "+w"(f17_s0),"+w"(f17_s1),"+w"(f17_s2),"+w"(f17_s3));
   __asm__("" : "+w"(f17_s4),"+w"(f17_s5),"+w"(f17_s6),"+w"(f17_s7));
   Pair f17=vsubq_f64(u[17],vfmaq_f64(ordered_add(ordered_add(ordered_add(f17_s0,f17_s2),ordered_add(f17_s4,f17_s6)),ordered_add(ordered_add(f17_s1,f17_s3),ordered_add(f17_s5,f17_s7))),C[17][16],f16));
   auto f18_s0=vfmaq_f64(vmulq_f64(C[18][0],f0),C[18][8],f8);
   auto f18_s1=vfmaq_f64(vmulq_f64(C[18][1],f1),C[18][9],f9);
   auto f18_s2=vfmaq_f64(vmulq_f64(C[18][2],f2),C[18][10],f10);
   auto f18_s3=vfmaq_f64(vmulq_f64(C[18][3],f3),C[18][11],f11);
   auto f18_s4=vfmaq_f64(vmulq_f64(C[18][4],f4),C[18][12],f12);
   auto f18_s5=vfmaq_f64(vmulq_f64(C[18][5],f5),C[18][13],f13);
   auto f18_s6=vfmaq_f64(vmulq_f64(C[18][6],f6),C[18][14],f14);
   auto f18_s7=vfmaq_f64(vmulq_f64(C[18][7],f7),C[18][15],f15);
   __asm__("" : "+w"(f18_s0),"+w"(f18_s1),"+w"(f18_s2),"+w"(f18_s3));
   __asm__("" : "+w"(f18_s4),"+w"(f18_s5),"+w"(f18_s6),"+w"(f18_s7));
   Pair f18=vsubq_f64(u[18],vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(f18_s0,f18_s2),ordered_add(f18_s4,f18_s6)),ordered_add(ordered_add(f18_s1,f18_s3),ordered_add(f18_s5,f18_s7))),C[18][16],f16),C[18][17],f17));
   auto f19_s0=vfmaq_f64(vmulq_f64(C[19][0],f0),C[19][8],f8);
   auto f19_s1=vfmaq_f64(vmulq_f64(C[19][1],f1),C[19][9],f9);
   auto f19_s2=vfmaq_f64(vmulq_f64(C[19][2],f2),C[19][10],f10);
   auto f19_s3=vfmaq_f64(vmulq_f64(C[19][3],f3),C[19][11],f11);
   auto f19_s4=vfmaq_f64(vmulq_f64(C[19][4],f4),C[19][12],f12);
   auto f19_s5=vfmaq_f64(vmulq_f64(C[19][5],f5),C[19][13],f13);
   auto f19_s6=vfmaq_f64(vmulq_f64(C[19][6],f6),C[19][14],f14);
   auto f19_s7=vfmaq_f64(vmulq_f64(C[19][7],f7),C[19][15],f15);
   __asm__("" : "+w"(f19_s0),"+w"(f19_s1),"+w"(f19_s2),"+w"(f19_s3));
   __asm__("" : "+w"(f19_s4),"+w"(f19_s5),"+w"(f19_s6),"+w"(f19_s7));
   Pair f19=vsubq_f64(u[19],vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(f19_s0,f19_s2),ordered_add(f19_s4,f19_s6)),ordered_add(ordered_add(f19_s1,f19_s3),ordered_add(f19_s5,f19_s7))),C[19][16],f16),C[19][17],f17),C[19][18],f18));
   auto f20_s0=vfmaq_f64(vmulq_f64(C[20][0],f0),C[20][8],f8);
   auto f20_s1=vfmaq_f64(vmulq_f64(C[20][1],f1),C[20][9],f9);
   auto f20_s2=vfmaq_f64(vmulq_f64(C[20][2],f2),C[20][10],f10);
   auto f20_s3=vfmaq_f64(vmulq_f64(C[20][3],f3),C[20][11],f11);
   auto f20_s4=vfmaq_f64(vmulq_f64(C[20][4],f4),C[20][12],f12);
   auto f20_s5=vfmaq_f64(vmulq_f64(C[20][5],f5),C[20][13],f13);
   auto f20_s6=vfmaq_f64(vmulq_f64(C[20][6],f6),C[20][14],f14);
   auto f20_s7=vfmaq_f64(vmulq_f64(C[20][7],f7),C[20][15],f15);
   __asm__("" : "+w"(f20_s0),"+w"(f20_s1),"+w"(f20_s2),"+w"(f20_s3));
   __asm__("" : "+w"(f20_s4),"+w"(f20_s5),"+w"(f20_s6),"+w"(f20_s7));
   Pair f20=vsubq_f64(u[20],vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(f20_s0,f20_s2),ordered_add(f20_s4,f20_s6)),ordered_add(ordered_add(f20_s1,f20_s3),ordered_add(f20_s5,f20_s7))),C[20][16],f16),C[20][17],f17),C[20][18],f18),C[20][19],f19));
   auto f21_s0=vfmaq_f64(vmulq_f64(C[21][0],f0),C[21][8],f8);
   auto f21_s1=vfmaq_f64(vmulq_f64(C[21][1],f1),C[21][9],f9);
   auto f21_s2=vfmaq_f64(vmulq_f64(C[21][2],f2),C[21][10],f10);
   auto f21_s3=vfmaq_f64(vmulq_f64(C[21][3],f3),C[21][11],f11);
   auto f21_s4=vfmaq_f64(vmulq_f64(C[21][4],f4),C[21][12],f12);
   auto f21_s5=vfmaq_f64(vmulq_f64(C[21][5],f5),C[21][13],f13);
   auto f21_s6=vfmaq_f64(vmulq_f64(C[21][6],f6),C[21][14],f14);
   auto f21_s7=vfmaq_f64(vmulq_f64(C[21][7],f7),C[21][15],f15);
   __asm__("" : "+w"(f21_s0),"+w"(f21_s1),"+w"(f21_s2),"+w"(f21_s3));
   __asm__("" : "+w"(f21_s4),"+w"(f21_s5),"+w"(f21_s6),"+w"(f21_s7));
   Pair f21=vsubq_f64(u[21],vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(f21_s0,f21_s2),ordered_add(f21_s4,f21_s6)),ordered_add(ordered_add(f21_s1,f21_s3),ordered_add(f21_s5,f21_s7))),C[21][16],f16),C[21][17],f17),C[21][18],f18),C[21][19],f19),C[21][20],f20));
   auto f22_s0=vfmaq_f64(vmulq_f64(C[22][0],f0),C[22][8],f8);
   auto f22_s1=vfmaq_f64(vmulq_f64(C[22][1],f1),C[22][9],f9);
   auto f22_s2=vfmaq_f64(vmulq_f64(C[22][2],f2),C[22][10],f10);
   auto f22_s3=vfmaq_f64(vmulq_f64(C[22][3],f3),C[22][11],f11);
   auto f22_s4=vfmaq_f64(vmulq_f64(C[22][4],f4),C[22][12],f12);
   auto f22_s5=vfmaq_f64(vmulq_f64(C[22][5],f5),C[22][13],f13);
   auto f22_s6=vfmaq_f64(vmulq_f64(C[22][6],f6),C[22][14],f14);
   auto f22_s7=vfmaq_f64(vmulq_f64(C[22][7],f7),C[22][15],f15);
   __asm__("" : "+w"(f22_s0),"+w"(f22_s1),"+w"(f22_s2),"+w"(f22_s3));
   __asm__("" : "+w"(f22_s4),"+w"(f22_s5),"+w"(f22_s6),"+w"(f22_s7));
   Pair f22=vsubq_f64(u[22],vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(f22_s0,f22_s2),ordered_add(f22_s4,f22_s6)),ordered_add(ordered_add(f22_s1,f22_s3),ordered_add(f22_s5,f22_s7))),C[22][16],f16),C[22][17],f17),C[22][18],f18),C[22][19],f19),C[22][20],f20),C[22][21],f21));
   auto f23_s0=vfmaq_f64(vmulq_f64(C[23][0],f0),C[23][8],f8);
   auto f23_s1=vfmaq_f64(vmulq_f64(C[23][1],f1),C[23][9],f9);
   auto f23_s2=vfmaq_f64(vmulq_f64(C[23][2],f2),C[23][10],f10);
   auto f23_s3=vfmaq_f64(vmulq_f64(C[23][3],f3),C[23][11],f11);
   auto f23_s4=vfmaq_f64(vmulq_f64(C[23][4],f4),C[23][12],f12);
   auto f23_s5=vfmaq_f64(vmulq_f64(C[23][5],f5),C[23][13],f13);
   auto f23_s6=vfmaq_f64(vmulq_f64(C[23][6],f6),C[23][14],f14);
   auto f23_s7=vfmaq_f64(vmulq_f64(C[23][7],f7),C[23][15],f15);
   __asm__("" : "+w"(f23_s0),"+w"(f23_s1),"+w"(f23_s2),"+w"(f23_s3));
   __asm__("" : "+w"(f23_s4),"+w"(f23_s5),"+w"(f23_s6),"+w"(f23_s7));
   Pair f23=vsubq_f64(u[23],vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(f23_s0,f23_s2),ordered_add(f23_s4,f23_s6)),ordered_add(ordered_add(f23_s1,f23_s3),ordered_add(f23_s5,f23_s7))),C[23][16],f16),C[23][17],f17),C[23][18],f18),C[23][19],f19),C[23][20],f20),C[23][21],f21),C[23][22],f22));
   auto f24_s0=vfmaq_f64(vfmaq_f64(vmulq_f64(C[24][0],f0),C[24][8],f8),C[24][16],f16);
   auto f24_s1=vfmaq_f64(vfmaq_f64(vmulq_f64(C[24][1],f1),C[24][9],f9),C[24][17],f17);
   auto f24_s2=vfmaq_f64(vfmaq_f64(vmulq_f64(C[24][2],f2),C[24][10],f10),C[24][18],f18);
   auto f24_s3=vfmaq_f64(vfmaq_f64(vmulq_f64(C[24][3],f3),C[24][11],f11),C[24][19],f19);
   auto f24_s4=vfmaq_f64(vfmaq_f64(vmulq_f64(C[24][4],f4),C[24][12],f12),C[24][20],f20);
   auto f24_s5=vfmaq_f64(vfmaq_f64(vmulq_f64(C[24][5],f5),C[24][13],f13),C[24][21],f21);
   auto f24_s6=vfmaq_f64(vfmaq_f64(vmulq_f64(C[24][6],f6),C[24][14],f14),C[24][22],f22);
   auto f24_s7=vfmaq_f64(vfmaq_f64(vmulq_f64(C[24][7],f7),C[24][15],f15),C[24][23],f23);
   __asm__("" : "+w"(f24_s0),"+w"(f24_s1),"+w"(f24_s2),"+w"(f24_s3));
   __asm__("" : "+w"(f24_s4),"+w"(f24_s5),"+w"(f24_s6),"+w"(f24_s7));
   Pair f24=vsubq_f64(u[24],ordered_add(ordered_add(ordered_add(f24_s0,f24_s2),ordered_add(f24_s4,f24_s6)),ordered_add(ordered_add(f24_s1,f24_s3),ordered_add(f24_s5,f24_s7))));
   Pair r24=vmulq_f64(f24,C[24][24]);
   u[24]=r24;
   Pair prodr23=vfmaq_f64(vdupq_n_f64(0.),C[23][24],r24); __asm__("" : "+w"(prodr23));
   Pair r23=vmulq_f64(vsubq_f64(f23,prodr23),C[23][23]);
   u[23]=r23;
   Pair r22=vmulq_f64(vsubq_f64(f22,vfmaq_f64(vfmaq_f64(vdupq_n_f64(0.),C[22][23],r23),C[22][24],r24)),C[22][22]);
   u[22]=r22;
   Pair r21=vmulq_f64(vsubq_f64(f21,vfmaq_f64(vfmaq_f64(vfmaq_f64(vdupq_n_f64(0.),C[21][22],r22),C[21][23],r23),C[21][24],r24)),C[21][21]);
   u[21]=r21;
   Pair r20=vmulq_f64(vsubq_f64(f20,vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vdupq_n_f64(0.),C[20][21],r21),C[20][22],r22),C[20][23],r23),C[20][24],r24)),C[20][20]);
   u[20]=r20;
   Pair r19=vmulq_f64(vsubq_f64(f19,vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vdupq_n_f64(0.),C[19][20],r20),C[19][21],r21),C[19][22],r22),C[19][23],r23),C[19][24],r24)),C[19][19]);
   u[19]=r19;
   Pair r18=vmulq_f64(vsubq_f64(f18,vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vdupq_n_f64(0.),C[18][19],r19),C[18][20],r20),C[18][21],r21),C[18][22],r22),C[18][23],r23),C[18][24],r24)),C[18][18]);
   u[18]=r18;
   Pair r17=vmulq_f64(vsubq_f64(f17,vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vdupq_n_f64(0.),C[17][18],r18),C[17][19],r19),C[17][20],r20),C[17][21],r21),C[17][22],r22),C[17][23],r23),C[17][24],r24)),C[17][17]);
   u[17]=r17;
   auto r16_s0=vmulq_f64(C[16][17],r17);
   auto r16_s1=vmulq_f64(C[16][18],r18);
   auto r16_s2=vmulq_f64(C[16][19],r19);
   auto r16_s3=vmulq_f64(C[16][20],r20);
   auto r16_s4=vmulq_f64(C[16][21],r21);
   auto r16_s5=vmulq_f64(C[16][22],r22);
   auto r16_s6=vmulq_f64(C[16][23],r23);
   auto r16_s7=vmulq_f64(C[16][24],r24);
   __asm__("" : "+w"(r16_s0),"+w"(r16_s1),"+w"(r16_s2),"+w"(r16_s3));
   __asm__("" : "+w"(r16_s4),"+w"(r16_s5),"+w"(r16_s6),"+w"(r16_s7));
   Pair r16=vmulq_f64(vsubq_f64(f16,ordered_add(ordered_add(ordered_add(r16_s0,r16_s2),ordered_add(r16_s4,r16_s6)),ordered_add(ordered_add(r16_s1,r16_s3),ordered_add(r16_s5,r16_s7)))),C[16][16]);
   u[16]=r16;
   auto r15_s0=vmulq_f64(C[15][16],r16);
   auto r15_s1=vmulq_f64(C[15][17],r17);
   auto r15_s2=vmulq_f64(C[15][18],r18);
   auto r15_s3=vmulq_f64(C[15][19],r19);
   auto r15_s4=vmulq_f64(C[15][20],r20);
   auto r15_s5=vmulq_f64(C[15][21],r21);
   auto r15_s6=vmulq_f64(C[15][22],r22);
   auto r15_s7=vmulq_f64(C[15][23],r23);
   __asm__("" : "+w"(r15_s0),"+w"(r15_s1),"+w"(r15_s2),"+w"(r15_s3));
   __asm__("" : "+w"(r15_s4),"+w"(r15_s5),"+w"(r15_s6),"+w"(r15_s7));
   Pair r15=vmulq_f64(vsubq_f64(f15,vfmaq_f64(ordered_add(ordered_add(ordered_add(r15_s0,r15_s2),ordered_add(r15_s4,r15_s6)),ordered_add(ordered_add(r15_s1,r15_s3),ordered_add(r15_s5,r15_s7))),C[15][24],r24)),C[15][15]);
   u[15]=r15;
   auto r14_s0=vmulq_f64(C[14][15],r15);
   auto r14_s1=vmulq_f64(C[14][16],r16);
   auto r14_s2=vmulq_f64(C[14][17],r17);
   auto r14_s3=vmulq_f64(C[14][18],r18);
   auto r14_s4=vmulq_f64(C[14][19],r19);
   auto r14_s5=vmulq_f64(C[14][20],r20);
   auto r14_s6=vmulq_f64(C[14][21],r21);
   auto r14_s7=vmulq_f64(C[14][22],r22);
   __asm__("" : "+w"(r14_s0),"+w"(r14_s1),"+w"(r14_s2),"+w"(r14_s3));
   __asm__("" : "+w"(r14_s4),"+w"(r14_s5),"+w"(r14_s6),"+w"(r14_s7));
   Pair r14=vmulq_f64(vsubq_f64(f14,vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(r14_s0,r14_s2),ordered_add(r14_s4,r14_s6)),ordered_add(ordered_add(r14_s1,r14_s3),ordered_add(r14_s5,r14_s7))),C[14][23],r23),C[14][24],r24)),C[14][14]);
   u[14]=r14;
   auto r13_s0=vmulq_f64(C[13][14],r14);
   auto r13_s1=vmulq_f64(C[13][15],r15);
   auto r13_s2=vmulq_f64(C[13][16],r16);
   auto r13_s3=vmulq_f64(C[13][17],r17);
   auto r13_s4=vmulq_f64(C[13][18],r18);
   auto r13_s5=vmulq_f64(C[13][19],r19);
   auto r13_s6=vmulq_f64(C[13][20],r20);
   auto r13_s7=vmulq_f64(C[13][21],r21);
   __asm__("" : "+w"(r13_s0),"+w"(r13_s1),"+w"(r13_s2),"+w"(r13_s3));
   __asm__("" : "+w"(r13_s4),"+w"(r13_s5),"+w"(r13_s6),"+w"(r13_s7));
   Pair r13=vmulq_f64(vsubq_f64(f13,vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(r13_s0,r13_s2),ordered_add(r13_s4,r13_s6)),ordered_add(ordered_add(r13_s1,r13_s3),ordered_add(r13_s5,r13_s7))),C[13][22],r22),C[13][23],r23),C[13][24],r24)),C[13][13]);
   u[13]=r13;
   auto r12_s0=vmulq_f64(C[12][13],r13);
   auto r12_s1=vmulq_f64(C[12][14],r14);
   auto r12_s2=vmulq_f64(C[12][15],r15);
   auto r12_s3=vmulq_f64(C[12][16],r16);
   auto r12_s4=vmulq_f64(C[12][17],r17);
   auto r12_s5=vmulq_f64(C[12][18],r18);
   auto r12_s6=vmulq_f64(C[12][19],r19);
   auto r12_s7=vmulq_f64(C[12][20],r20);
   __asm__("" : "+w"(r12_s0),"+w"(r12_s1),"+w"(r12_s2),"+w"(r12_s3));
   __asm__("" : "+w"(r12_s4),"+w"(r12_s5),"+w"(r12_s6),"+w"(r12_s7));
   Pair r12=vmulq_f64(vsubq_f64(f12,vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(r12_s0,r12_s2),ordered_add(r12_s4,r12_s6)),ordered_add(ordered_add(r12_s1,r12_s3),ordered_add(r12_s5,r12_s7))),C[12][21],r21),C[12][22],r22),C[12][23],r23),C[12][24],r24)),C[12][12]);
   u[12]=r12;
   auto r11_s0=vmulq_f64(C[11][12],r12);
   auto r11_s1=vmulq_f64(C[11][13],r13);
   auto r11_s2=vmulq_f64(C[11][14],r14);
   auto r11_s3=vmulq_f64(C[11][15],r15);
   auto r11_s4=vmulq_f64(C[11][16],r16);
   auto r11_s5=vmulq_f64(C[11][17],r17);
   auto r11_s6=vmulq_f64(C[11][18],r18);
   auto r11_s7=vmulq_f64(C[11][19],r19);
   __asm__("" : "+w"(r11_s0),"+w"(r11_s1),"+w"(r11_s2),"+w"(r11_s3));
   __asm__("" : "+w"(r11_s4),"+w"(r11_s5),"+w"(r11_s6),"+w"(r11_s7));
   Pair r11=vmulq_f64(vsubq_f64(f11,vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(r11_s0,r11_s2),ordered_add(r11_s4,r11_s6)),ordered_add(ordered_add(r11_s1,r11_s3),ordered_add(r11_s5,r11_s7))),C[11][20],r20),C[11][21],r21),C[11][22],r22),C[11][23],r23),C[11][24],r24)),C[11][11]);
   u[11]=r11;
   auto r10_s0=vmulq_f64(C[10][11],r11);
   auto r10_s1=vmulq_f64(C[10][12],r12);
   auto r10_s2=vmulq_f64(C[10][13],r13);
   auto r10_s3=vmulq_f64(C[10][14],r14);
   auto r10_s4=vmulq_f64(C[10][15],r15);
   auto r10_s5=vmulq_f64(C[10][16],r16);
   auto r10_s6=vmulq_f64(C[10][17],r17);
   auto r10_s7=vmulq_f64(C[10][18],r18);
   __asm__("" : "+w"(r10_s0),"+w"(r10_s1),"+w"(r10_s2),"+w"(r10_s3));
   __asm__("" : "+w"(r10_s4),"+w"(r10_s5),"+w"(r10_s6),"+w"(r10_s7));
   Pair r10=vmulq_f64(vsubq_f64(f10,vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(r10_s0,r10_s2),ordered_add(r10_s4,r10_s6)),ordered_add(ordered_add(r10_s1,r10_s3),ordered_add(r10_s5,r10_s7))),C[10][19],r19),C[10][20],r20),C[10][21],r21),C[10][22],r22),C[10][23],r23),C[10][24],r24)),C[10][10]);
   u[10]=r10;
   auto r9_s0=vmulq_f64(C[9][10],r10);
   auto r9_s1=vmulq_f64(C[9][11],r11);
   auto r9_s2=vmulq_f64(C[9][12],r12);
   auto r9_s3=vmulq_f64(C[9][13],r13);
   auto r9_s4=vmulq_f64(C[9][14],r14);
   auto r9_s5=vmulq_f64(C[9][15],r15);
   auto r9_s6=vmulq_f64(C[9][16],r16);
   auto r9_s7=vmulq_f64(C[9][17],r17);
   __asm__("" : "+w"(r9_s0),"+w"(r9_s1),"+w"(r9_s2),"+w"(r9_s3));
   __asm__("" : "+w"(r9_s4),"+w"(r9_s5),"+w"(r9_s6),"+w"(r9_s7));
   Pair r9=vmulq_f64(vsubq_f64(f9,vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(r9_s0,r9_s2),ordered_add(r9_s4,r9_s6)),ordered_add(ordered_add(r9_s1,r9_s3),ordered_add(r9_s5,r9_s7))),C[9][18],r18),C[9][19],r19),C[9][20],r20),C[9][21],r21),C[9][22],r22),C[9][23],r23),C[9][24],r24)),C[9][9]);
   u[9]=r9;
   auto r8_s0=vfmaq_f64(vmulq_f64(C[8][9],r9),C[8][17],r17);
   auto r8_s1=vfmaq_f64(vmulq_f64(C[8][10],r10),C[8][18],r18);
   auto r8_s2=vfmaq_f64(vmulq_f64(C[8][11],r11),C[8][19],r19);
   auto r8_s3=vfmaq_f64(vmulq_f64(C[8][12],r12),C[8][20],r20);
   auto r8_s4=vfmaq_f64(vmulq_f64(C[8][13],r13),C[8][21],r21);
   auto r8_s5=vfmaq_f64(vmulq_f64(C[8][14],r14),C[8][22],r22);
   auto r8_s6=vfmaq_f64(vmulq_f64(C[8][15],r15),C[8][23],r23);
   auto r8_s7=vfmaq_f64(vmulq_f64(C[8][16],r16),C[8][24],r24);
   __asm__("" : "+w"(r8_s0),"+w"(r8_s1),"+w"(r8_s2),"+w"(r8_s3));
   __asm__("" : "+w"(r8_s4),"+w"(r8_s5),"+w"(r8_s6),"+w"(r8_s7));
   Pair r8=vmulq_f64(vsubq_f64(f8,ordered_add(ordered_add(ordered_add(r8_s0,r8_s2),ordered_add(r8_s4,r8_s6)),ordered_add(ordered_add(r8_s1,r8_s3),ordered_add(r8_s5,r8_s7)))),C[8][8]);
   u[8]=r8;
   auto r7_s0=vfmaq_f64(vmulq_f64(C[7][8],r8),C[7][16],r16);
   auto r7_s1=vfmaq_f64(vmulq_f64(C[7][9],r9),C[7][17],r17);
   auto r7_s2=vfmaq_f64(vmulq_f64(C[7][10],r10),C[7][18],r18);
   auto r7_s3=vfmaq_f64(vmulq_f64(C[7][11],r11),C[7][19],r19);
   auto r7_s4=vfmaq_f64(vmulq_f64(C[7][12],r12),C[7][20],r20);
   auto r7_s5=vfmaq_f64(vmulq_f64(C[7][13],r13),C[7][21],r21);
   auto r7_s6=vfmaq_f64(vmulq_f64(C[7][14],r14),C[7][22],r22);
   auto r7_s7=vfmaq_f64(vmulq_f64(C[7][15],r15),C[7][23],r23);
   __asm__("" : "+w"(r7_s0),"+w"(r7_s1),"+w"(r7_s2),"+w"(r7_s3));
   __asm__("" : "+w"(r7_s4),"+w"(r7_s5),"+w"(r7_s6),"+w"(r7_s7));
   Pair r7=vmulq_f64(vsubq_f64(f7,vfmaq_f64(ordered_add(ordered_add(ordered_add(r7_s0,r7_s2),ordered_add(r7_s4,r7_s6)),ordered_add(ordered_add(r7_s1,r7_s3),ordered_add(r7_s5,r7_s7))),C[7][24],r24)),C[7][7]);
   u[7]=r7;
   auto r6_s0=vfmaq_f64(vmulq_f64(C[6][7],r7),C[6][15],r15);
   auto r6_s1=vfmaq_f64(vmulq_f64(C[6][8],r8),C[6][16],r16);
   auto r6_s2=vfmaq_f64(vmulq_f64(C[6][9],r9),C[6][17],r17);
   auto r6_s3=vfmaq_f64(vmulq_f64(C[6][10],r10),C[6][18],r18);
   auto r6_s4=vfmaq_f64(vmulq_f64(C[6][11],r11),C[6][19],r19);
   auto r6_s5=vfmaq_f64(vmulq_f64(C[6][12],r12),C[6][20],r20);
   auto r6_s6=vfmaq_f64(vmulq_f64(C[6][13],r13),C[6][21],r21);
   auto r6_s7=vfmaq_f64(vmulq_f64(C[6][14],r14),C[6][22],r22);
   __asm__("" : "+w"(r6_s0),"+w"(r6_s1),"+w"(r6_s2),"+w"(r6_s3));
   __asm__("" : "+w"(r6_s4),"+w"(r6_s5),"+w"(r6_s6),"+w"(r6_s7));
   Pair r6=vmulq_f64(vsubq_f64(f6,vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(r6_s0,r6_s2),ordered_add(r6_s4,r6_s6)),ordered_add(ordered_add(r6_s1,r6_s3),ordered_add(r6_s5,r6_s7))),C[6][23],r23),C[6][24],r24)),C[6][6]);
   u[6]=r6;
   auto r5_s0=vfmaq_f64(vmulq_f64(C[5][6],r6),C[5][14],r14);
   auto r5_s1=vfmaq_f64(vmulq_f64(C[5][7],r7),C[5][15],r15);
   auto r5_s2=vfmaq_f64(vmulq_f64(C[5][8],r8),C[5][16],r16);
   auto r5_s3=vfmaq_f64(vmulq_f64(C[5][9],r9),C[5][17],r17);
   auto r5_s4=vfmaq_f64(vmulq_f64(C[5][10],r10),C[5][18],r18);
   auto r5_s5=vfmaq_f64(vmulq_f64(C[5][11],r11),C[5][19],r19);
   auto r5_s6=vfmaq_f64(vmulq_f64(C[5][12],r12),C[5][20],r20);
   auto r5_s7=vfmaq_f64(vmulq_f64(C[5][13],r13),C[5][21],r21);
   __asm__("" : "+w"(r5_s0),"+w"(r5_s1),"+w"(r5_s2),"+w"(r5_s3));
   __asm__("" : "+w"(r5_s4),"+w"(r5_s5),"+w"(r5_s6),"+w"(r5_s7));
   Pair r5=vmulq_f64(vsubq_f64(f5,vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(r5_s0,r5_s2),ordered_add(r5_s4,r5_s6)),ordered_add(ordered_add(r5_s1,r5_s3),ordered_add(r5_s5,r5_s7))),C[5][22],r22),C[5][23],r23),C[5][24],r24)),C[5][5]);
   u[5]=r5;
   auto r4_s0=vfmaq_f64(vmulq_f64(C[4][5],r5),C[4][13],r13);
   auto r4_s1=vfmaq_f64(vmulq_f64(C[4][6],r6),C[4][14],r14);
   auto r4_s2=vfmaq_f64(vmulq_f64(C[4][7],r7),C[4][15],r15);
   auto r4_s3=vfmaq_f64(vmulq_f64(C[4][8],r8),C[4][16],r16);
   auto r4_s4=vfmaq_f64(vmulq_f64(C[4][9],r9),C[4][17],r17);
   auto r4_s5=vfmaq_f64(vmulq_f64(C[4][10],r10),C[4][18],r18);
   auto r4_s6=vfmaq_f64(vmulq_f64(C[4][11],r11),C[4][19],r19);
   auto r4_s7=vfmaq_f64(vmulq_f64(C[4][12],r12),C[4][20],r20);
   __asm__("" : "+w"(r4_s0),"+w"(r4_s1),"+w"(r4_s2),"+w"(r4_s3));
   __asm__("" : "+w"(r4_s4),"+w"(r4_s5),"+w"(r4_s6),"+w"(r4_s7));
   Pair r4=vmulq_f64(vsubq_f64(f4,vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(r4_s0,r4_s2),ordered_add(r4_s4,r4_s6)),ordered_add(ordered_add(r4_s1,r4_s3),ordered_add(r4_s5,r4_s7))),C[4][21],r21),C[4][22],r22),C[4][23],r23),C[4][24],r24)),C[4][4]);
   u[4]=r4;
   auto r3_s0=vfmaq_f64(vmulq_f64(C[3][4],r4),C[3][12],r12);
   auto r3_s1=vfmaq_f64(vmulq_f64(C[3][5],r5),C[3][13],r13);
   auto r3_s2=vfmaq_f64(vmulq_f64(C[3][6],r6),C[3][14],r14);
   auto r3_s3=vfmaq_f64(vmulq_f64(C[3][7],r7),C[3][15],r15);
   auto r3_s4=vfmaq_f64(vmulq_f64(C[3][8],r8),C[3][16],r16);
   auto r3_s5=vfmaq_f64(vmulq_f64(C[3][9],r9),C[3][17],r17);
   auto r3_s6=vfmaq_f64(vmulq_f64(C[3][10],r10),C[3][18],r18);
   auto r3_s7=vfmaq_f64(vmulq_f64(C[3][11],r11),C[3][19],r19);
   __asm__("" : "+w"(r3_s0),"+w"(r3_s1),"+w"(r3_s2),"+w"(r3_s3));
   __asm__("" : "+w"(r3_s4),"+w"(r3_s5),"+w"(r3_s6),"+w"(r3_s7));
   Pair r3=vmulq_f64(vsubq_f64(f3,vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(r3_s0,r3_s2),ordered_add(r3_s4,r3_s6)),ordered_add(ordered_add(r3_s1,r3_s3),ordered_add(r3_s5,r3_s7))),C[3][20],r20),C[3][21],r21),C[3][22],r22),C[3][23],r23),C[3][24],r24)),C[3][3]);
   u[3]=r3;
   auto r2_s0=vfmaq_f64(vmulq_f64(C[2][3],r3),C[2][11],r11);
   auto r2_s1=vfmaq_f64(vmulq_f64(C[2][4],r4),C[2][12],r12);
   auto r2_s2=vfmaq_f64(vmulq_f64(C[2][5],r5),C[2][13],r13);
   auto r2_s3=vfmaq_f64(vmulq_f64(C[2][6],r6),C[2][14],r14);
   auto r2_s4=vfmaq_f64(vmulq_f64(C[2][7],r7),C[2][15],r15);
   auto r2_s5=vfmaq_f64(vmulq_f64(C[2][8],r8),C[2][16],r16);
   auto r2_s6=vfmaq_f64(vmulq_f64(C[2][9],r9),C[2][17],r17);
   auto r2_s7=vfmaq_f64(vmulq_f64(C[2][10],r10),C[2][18],r18);
   __asm__("" : "+w"(r2_s0),"+w"(r2_s1),"+w"(r2_s2),"+w"(r2_s3));
   __asm__("" : "+w"(r2_s4),"+w"(r2_s5),"+w"(r2_s6),"+w"(r2_s7));
   Pair r2=vmulq_f64(vsubq_f64(f2,vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(r2_s0,r2_s2),ordered_add(r2_s4,r2_s6)),ordered_add(ordered_add(r2_s1,r2_s3),ordered_add(r2_s5,r2_s7))),C[2][19],r19),C[2][20],r20),C[2][21],r21),C[2][22],r22),C[2][23],r23),C[2][24],r24)),C[2][2]);
   u[2]=r2;
   auto r1_s0=vfmaq_f64(vmulq_f64(C[1][2],r2),C[1][10],r10);
   auto r1_s1=vfmaq_f64(vmulq_f64(C[1][3],r3),C[1][11],r11);
   auto r1_s2=vfmaq_f64(vmulq_f64(C[1][4],r4),C[1][12],r12);
   auto r1_s3=vfmaq_f64(vmulq_f64(C[1][5],r5),C[1][13],r13);
   auto r1_s4=vfmaq_f64(vmulq_f64(C[1][6],r6),C[1][14],r14);
   auto r1_s5=vfmaq_f64(vmulq_f64(C[1][7],r7),C[1][15],r15);
   auto r1_s6=vfmaq_f64(vmulq_f64(C[1][8],r8),C[1][16],r16);
   auto r1_s7=vfmaq_f64(vmulq_f64(C[1][9],r9),C[1][17],r17);
   __asm__("" : "+w"(r1_s0),"+w"(r1_s1),"+w"(r1_s2),"+w"(r1_s3));
   __asm__("" : "+w"(r1_s4),"+w"(r1_s5),"+w"(r1_s6),"+w"(r1_s7));
   Pair r1=vmulq_f64(vsubq_f64(f1,vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(ordered_add(ordered_add(ordered_add(r1_s0,r1_s2),ordered_add(r1_s4,r1_s6)),ordered_add(ordered_add(r1_s1,r1_s3),ordered_add(r1_s5,r1_s7))),C[1][18],r18),C[1][19],r19),C[1][20],r20),C[1][21],r21),C[1][22],r22),C[1][23],r23),C[1][24],r24)),C[1][1]);
   u[1]=r1;
   auto r0_s0=vfmaq_f64(vfmaq_f64(vmulq_f64(C[0][1],r1),C[0][9],r9),C[0][17],r17);
   auto r0_s1=vfmaq_f64(vfmaq_f64(vmulq_f64(C[0][2],r2),C[0][10],r10),C[0][18],r18);
   auto r0_s2=vfmaq_f64(vfmaq_f64(vmulq_f64(C[0][3],r3),C[0][11],r11),C[0][19],r19);
   auto r0_s3=vfmaq_f64(vfmaq_f64(vmulq_f64(C[0][4],r4),C[0][12],r12),C[0][20],r20);
   auto r0_s4=vfmaq_f64(vfmaq_f64(vmulq_f64(C[0][5],r5),C[0][13],r13),C[0][21],r21);
   auto r0_s5=vfmaq_f64(vfmaq_f64(vmulq_f64(C[0][6],r6),C[0][14],r14),C[0][22],r22);
   auto r0_s6=vfmaq_f64(vfmaq_f64(vmulq_f64(C[0][7],r7),C[0][15],r15),C[0][23],r23);
   auto r0_s7=vfmaq_f64(vfmaq_f64(vmulq_f64(C[0][8],r8),C[0][16],r16),C[0][24],r24);
   __asm__("" : "+w"(r0_s0),"+w"(r0_s1),"+w"(r0_s2),"+w"(r0_s3));
   __asm__("" : "+w"(r0_s4),"+w"(r0_s5),"+w"(r0_s6),"+w"(r0_s7));
   Pair r0=vmulq_f64(vsubq_f64(f0,ordered_add(ordered_add(ordered_add(r0_s0,r0_s2),ordered_add(r0_s4,r0_s6)),ordered_add(ordered_add(r0_s1,r0_s3),ordered_add(r0_s5,r0_s7)))),C[0][0]);
   u[0]=r0;
  }
};
