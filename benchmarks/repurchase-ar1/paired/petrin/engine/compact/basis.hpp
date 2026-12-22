#pragma once
#include <cstddef>
// The ten non-price slopes are rank-one within a household and year.
// Store the two factors, expanding only a household or one product at a time.
namespace basis {
__attribute__((always_inline)) inline void row(const double *data,int n,int N,int i,int year,int j,double *out) {
  auto x=data+(i*13+year)*7;auto r=data+n*13*7+j*9;
  out[0]=x[0];
  for(int k=1;k<6;k++)out[k]=x[k]*r[k-1];
  for(int k=6;k<10;k++)out[k]=x[6]*r[k-1];
  // Each product must be rounded independently as in the original array.
  __asm__ volatile("" : "+m"(*(double (*)[10])out));
}
}
