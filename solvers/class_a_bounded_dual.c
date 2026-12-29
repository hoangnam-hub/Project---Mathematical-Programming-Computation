/* Worst case at given moments with the multiplier d of the mean restricted to [lo0, hi0].
   For every problem i:  min over d in [lo0,hi0] and g of  d*mu + g*S + max_k (t_k - d*x_k - g*x_k^2).
   env: for fixed d, the value at S of the upper hull of the points (x_k^2, t_k - d*x_k). run: bisection on d. */
#include <math.h>
static double env(const double*x,const double*t,int K,double d,double S,double*Ex,double*g){ /* upper hull of (x^2, t-d*x) at S */
  static int h[4096]; int n=0; 
  for(int k=0;k<K;k++){ double sk=x[k]*x[k],fk=t[k]-d*x[k];
    while(n>1){ int a=h[n-2],b=h[n-1]; double sa=x[a]*x[a],sb=x[b]*x[b],fa=t[a]-d*x[a],fb=t[b]-d*x[b]; if((fb-fa)*(sk-sa)<=(fk-fa)*(sb-sa)) n--; else break; }
    h[n++]=k; }
  int e=0; while(e<n-2 && x[h[e+1]]*x[h[e+1]]<S) e++; int a=h[e],b=h[e+1]; double sa=x[a]*x[a],sb=x[b]*x[b],w=(S-sa)/(sb-sa),fa=t[a]-d*x[a],fb=t[b]-d*x[b];
  *Ex=(1-w)*x[a]+w*x[b]; *g=(fb-fa)/(sb-sa); return (1-w)*fa+w*fb; }
void run(long n,int K,const double*x,const double*T,const double*mu,const double*S,double lo0,double hi0,double*V,double*D,double*G){
  for(long i=0;i<n;i++){ double lo=lo0,hi=hi0,Ex,g,v; const double*t=T+i*K; v=env(x,t,K,lo,S[i],&Ex,&g); 
    if(mu[i]-Ex>=0) hi=lo; else { v=env(x,t,K,hi,S[i],&Ex,&g); if(mu[i]-Ex<=0) lo=hi; }
    for(int it=0;it<64 && hi>lo;it++){ double m=.5*(lo+hi); env(x,t,K,m,S[i],&Ex,&g); if(mu[i]-Ex<0) lo=m; else hi=m; }
    double m=.5*(lo+hi); v=env(x,t,K,m,S[i],&Ex,&g); V[i]=v+m*mu[i]; D[i]=m; G[i]=g; } }
