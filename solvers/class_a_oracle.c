
/* Class A: worst case of one site at given moments, its cuts, the cost of a decision, and complete enumeration.
   No bound on a dual multiplier is used anywhere. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define KM 512
#define IM 64
/* service cost phi[k] at demands d_k = k+1 and marginal unit cost mc[k]; ord = facilities by cost */
static void service(int I,int K,const double*c,const int*ord,const double*C,double p,const double*y,double*phi,double*mc){
  double cum=0,cost=0; int k=0;
  for(int a=0;a<I&&k<K;a++){int i=ord[a];double cap=C[i]*y[i]; if(cap<=0)continue;
    while(k<K && k+1<=cum+cap){phi[k]=cost+c[i]*(k+1-cum);mc[k]=c[i];k++;}
    cost+=c[i]*cap;cum+=cap;}
  for(;k<K;k++){phi[k]=cost+p*(k+1-cum);mc[k]=p;}
}
/* max sum pi_k phi_k : sum pi=1, sum pi d=mu, sum pi d^2=S, pi>=0 (3-row primal simplex) */
static double worst(int K,const double*phi,double mu,double S,int*b,double*w,int*bad){
  double x=(S-(double)K*K)/(mu-K)-K; int p=(int)floor(x);
  if(p<1)p=1; if(p>K-2)p=K-2;
  double B[3]={p,p+1,K}; double scale=1+fabs(phi[K-1]);
  for(int it=0;it<2000;it++){
    for(int a=0;a<3;a++){double u=B[(a+1)%3],v=B[(a+2)%3];
      w[a]=(S-(u+v)*mu+u*v)/((B[a]-u)*(B[a]-v));}
    if(it==0) for(int a=0;a<3;a++) if(w[a]<-1e-7)*bad=1;
    double f0=phi[(int)B[0]-1],f1=phi[(int)B[1]-1],f2=phi[(int)B[2]-1];
    double d01=(f1-f0)/(B[1]-B[0]),d12=(f2-f1)/(B[2]-B[1]),g=(d12-d01)/(B[2]-B[0]);
    double best=1e-11*scale;int e=-1;
    for(int k=0;k<K;k++){double d=k+1;double r=phi[k]-(f0+(d-B[0])*(d01+g*(d-B[1])));
      if(r>best){e=k+1;if(it>500)break;best=r;}}
    if(e<0||e==B[0]||e==B[1]||e==B[2]){for(int a=0;a<3;a++){b[a]=(int)B[a];if(w[a]<0)w[a]=0;}
      return w[0]*f0+w[1]*f1+w[2]*f2;}
    int l=-1;double th=1e300;
    for(int a=0;a<3;a++){double u=B[(a+1)%3],v=B[(a+2)%3];double L=(e-u)*(e-v)/((B[a]-u)*(B[a]-v));
      if(L>1e-13){double q=(w[a]>0?w[a]:0)/L;if(q<th){th=q;l=a;}}}
    B[l]=e;
  }
  *bad=2; for(int a=0;a<3;a++)b[a]=(int)B[a]; return -1e300;
}
/* cut v(m,y) >= a + g'y taken at y */
double cut(int I,int K,const double*c,const int*ord,const double*C,double p,const double*y,double mu,double S,double*g,int*bad){
  double phi[KM],mc[KM],w[3];int b[3];
  service(I,K,c,ord,C,p,y,phi,mc);
  double v=worst(K,phi,mu,S,b,w,bad),a=v;
  for(int i=0;i<I;i++){g[i]=0;for(int q=0;q<3;q++){double z=c[i]-mc[b[q]-1];if(z<0)g[i]+=w[q]*C[i]*z;}a-=g[i]*y[i];}
  return a;
}
/* many cuts: site js[n], point ys[n*I], targets */
void cuts(int N,int I,int K,const double*c,const int*ord,const double*C,double p,const int*js,const double*ys,const double*mu,const double*S,double*a,double*g,int*bad){
  for(int n=0;n<N;n++)a[n]=cut(I,K,c+js[n]*I,ord+js[n]*I,C,p,ys+n*I,mu[n],S[n],g+n*I,bad);
}
/* F(y), revenue outside: f'y - r sum mu_j(y) + sum_j v_j */
double evalF(int I,int J,int K,const double*c,const int*ord,const double*C,double p,double r,const double*f,const double*mb,const double*sb,const double*lm,const double*ls,const double*y,int*bad){
  double F=0,phi[KM],mc[KM],w[3];int b[3];
  for(int i=0;i<I;i++)F+=f[i]*y[i];
  for(int j=0;j<J;j++){double u=1,s=1;for(int i=0;i<I;i++){u+=lm[j*I+i]*y[i];s-=ls[j*I+i]*y[i];}
    double mu=mb[j]*u,S=sb[j]*sb[j]*s+mu*mu;
    service(I,K,c+j*I,ord+j*I,C,p,y,phi,mc);F+=worst(K,phi,mu,S,b,w,bad)-r*mu;}
  return F;
}
double enumerate(int I,int J,int K,const double*c,const int*ord,const double*C,double p,double r,const double*f,const double*mb,const double*sb,const double*lm,const double*ls,long long from,long long to,long long*arg,int*bad){
  double best=1e300,y[IM];
  for(long long m=from;m<to;m++){for(int i=0;i<I;i++)y[i]=(m>>i)&1;
    double F=evalF(I,J,K,c,ord,C,p,r,f,mb,sb,lm,ls,y,bad);if(F<best){best=F;*arg=m;}}
  return best;
}
