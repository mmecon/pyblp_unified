// Unit test for both the 25 by 25 factorization and ordered triangular solves.
// A pair may have entirely different probabilities and convergence histories.
#include "reuse4/bellman13.hpp"
#include <random>
#include <cstdio>
static bool same(double a,double b){return std::memcmp(&a,&b,sizeof(a))==0;}
int main() {
    std::mt19937_64 gen(220012);
    std::uniform_real_distribution<double> draw(0.,1.);
    for(int test=0;test<10000;test++){
        Lin left,right;
        DoubleSystem pair;
        double bp[625],p[25],q[25];
        for(int i=0;i<25;i++){
            double mass=0.;
            for(int j=0;j<25;j++){
                double v=draw(gen);
                if(test%3==0 && std::abs(i-j)>3)v=0.;
                if(test%3==1)v=i==j?1.:0.;
                bp[i*25+j]=v;mass+=v;
            }
            for(int j=0;j<25;j++)bp[i*25+j]*=-.81/mass;
            p[i]=test%5?draw(gen):double(i%2);
            q[i]=test%7?draw(gen):1.;
        }
        left.form(25,bp,p,-1.);right.form(25,bp,q,-1.);
        pair.form(bp,p,q);
        for(int i=0;i<25;i++)for(int j=0;j<25;j++){
            if(!same(left.A[i][j],pair.C[i][j][0])||!same(right.A[i][j],pair.C[i][j][1])){
                std::printf("factor mismatch %d (%d,%d) %.17g %.17g %.17g %.17g\n",test,i,j,
                  left.A[i][j],pair.C[i][j][0],right.A[i][j],pair.C[i][j][1]);
                return 1;
            }
        }
        for(int trial=0;trial<6;trial++){
            Pair u[25];double a[25],b[25];
            for(int j=0;j<25;j++){
                a[j]=trial?2.*draw(gen)-1.:.19;
                b[j]=trial?2.*draw(gen)-1.:.19;
                u[j]=Pair{a[j],b[j]};
            }
            left.solve(a);right.solve(b);pair.solve(u);
            for(int j=0;j<25;j++)
              if(!same(a[j],u[j][0])||!same(b[j],u[j][1])){
                std::printf("solution mismatch %d rhs %d row %d\n",test,trial,j);
                return 2;
              }
        }
    }
    std::puts("10000 paired factorizations and 120000 scalar solutions matched byte for byte");
}
