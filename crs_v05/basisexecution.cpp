// Fused row-local Horner graph, no dense feature matrix.
#include <cmath>
#include <cstdint>
#include <cfenv>
#include <limits>
#include <vector>
#include <algorithm>
#if defined(__SSE2__)
#include <xmmintrin.h>
#endif
static bool fp_ok(){
    if(std::fegetround()!=FE_TONEAREST) return false;
#if defined(__SSE2__)
    if(_mm_getcsr() & ((1u<<15)|(1u<<6))) return false;
#endif
    volatile double tiny=std::numeric_limits<double>::denorm_min(), one=1.;
    return tiny*one==tiny && tiny>0.;
}
template<int Q> static void eval(const double* X,const double* c,const int* s,const int* v,const int* ch,int n,int p,int q,int nodes,double* out){
    const int w=Q?Q:q;std::vector<double> work(size_t(nodes)*w);
    for(int r=0;r<n;++r){const double* x=X+size_t(r)*p;
        for(int k=0;k<nodes;++k){double* a=work.data()+size_t(k)*w;const double* b=c+size_t(k)*w;
            for(int j=0;j<w;++j)a[j]=b[j];
            for(int e=s[k];e<s[k+1];++e){const double z=x[v[e]];const double* h=work.data()+size_t(ch[e])*w;
                for(int j=0;j<w;++j)a[j]+=z*h[j];}
        }
        std::copy_n(work.data()+size_t(nodes-1)*w,w,out+size_t(r)*w);
    }
}
extern "C" int crs_horner(const double* X,const double* c,const int* s,const int* v,const int* ch,int n,int p,int q,int nodes,double* out){
    if(!fp_ok())return 1;
    try{switch(q){case 1:eval<1>(X,c,s,v,ch,n,p,q,nodes,out);break;case 2:eval<2>(X,c,s,v,ch,n,p,q,nodes,out);break;case 4:eval<4>(X,c,s,v,ch,n,p,q,nodes,out);break;default:eval<0>(X,c,s,v,ch,n,p,q,nodes,out);}}
    catch(...){return 2;}return 0;
}
extern "C" int crs_guard(const double* X,const double* R,const int* j,const int* i,const double* ab,const double* h,const double* margin,double tol,int n,int p,int q,int steps,uint8_t* g){
    if(!fp_ok())return 1;
    try{std::vector<double> sum(q);for(int r=0;r<n;++r){const double* x=X+size_t(r)*p;bool ok=true;
        for(int k=0;k<p;++k)if(std::abs(x[k])>R[k]){ok=false;break;}
        if(!ok){g[r]=0;continue;}
        std::fill(sum.begin(),sum.end(),0.);
        for(int k=0;k<steps;++k){double z=i[k]>=0?ab[2*k]*x[i[k]]+ab[2*k+1]:ab[2*k+1];double d=std::abs(x[j[k]]-z);
            for(int o=0;o<q;++o)sum[o]+=d*h[size_t(k)*q+o];}
        for(int o=0;o<q;++o){double e=std::nextafter(sum[o]+margin[o],std::numeric_limits<double>::infinity());if(!std::isfinite(e)||e>tol){ok=false;break;}}
        g[r]=ok;
    }}catch(...){return 2;}return 0;
}
extern "C" int crs_features(const double* X,const int* s,const int* v,int n,int p,int terms,double* out){
    if(!fp_ok())return 1;
    for(int r=0;r<n;++r){const double* x=X+size_t(r)*p;double* f=out+size_t(r)*terms;
        for(int k=0;k<terms;++k){const int a=s[k],m=s[k+1]-a;
            switch(m){case 0:f[k]=1.;break;case 1:f[k]=x[v[a]];break;case 2:f[k]=x[v[a]]*x[v[a+1]];break;case 3:f[k]=(x[v[a]]*x[v[a+1]])*x[v[a+2]];break;
            default:{double z=x[v[a]];for(int j=a+1;j<s[k+1];++j)z*=x[v[j]];f[k]=z;}}
        }
    }return 0;
}
