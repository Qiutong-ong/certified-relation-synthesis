// Fused certified screening and survivor evaluation. IEEE binary32/binary64.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <cfenv>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif
static inline double up(double x) { return std::nextafter(x, INFINITY); }
static inline double down(double x) { return std::nextafter(x, -INFINITY); }
static inline double dot(const float* w, const float* x, int d) {
    // FP32 products are exact in FP64. Independent lanes enable SIMD without
    // reassociation or fast-math. The bound covers any order of accumulation.
    double s[8]={}; int k=0;
    for (;k+7<d;k+=8) for(int j=0;j<8;++j) s[j]+=double(w[k+j])*double(x[k+j]);
    for (;k<d;++k) s[0]+=double(w[k])*double(x[k]);
    double v=0; for(double a:s) v+=a; return v;
}
extern "C" int crs_screen(const float* w, const float* x,
 const float* partial, const double* norms, const double* headnorm,
 const double* tailnorm, const double* qnorm, int n, int d, int groups,
 double mx, double e, double e32, int32_t* possible, int32_t* counts) {
    if (std::fegetround()!=FE_TONEAREST) return -2;
#if defined(__SSE__)
    if (_mm_getcsr() & ((1u<<15)|(1u<<6))) return -2;
#endif
    const double under=4.0*(d+2)*std::numeric_limits<float>::min();
    int champ=0;
    for(int i=0;i<n;++i) {
        if(!std::isfinite(partial[i])) return -1;
        if(partial[i]>partial[champ]) champ=i;
    }
    // Each completed row is represented by its certified upper interval endpoint.
    // Monotone lower frontier only increases, so a discarded row stays discarded.
    double v=dot(w+size_t(champ)*d,x,d), err=up(e*norms[champ]*mx);
    double lower=down(v-err);
    int m=1, evaluated=1;
    possible[0]=champ;
    try {
        std::vector<double> uppers; uppers.reserve(std::min(n,256));
        uppers.push_back(up(v+err));
        for(int i=0;i<n;++i) {
            if(i==champ) continue;
            double b=e32*headnorm[i]*qnorm[0]+under;
            for(int g=0;g<groups;++g) b+=tailnorm[size_t(g)*n+i]*qnorm[g+1];
            const double score=double(partial[i]);
            // Explicit outward padding also bounds the final addition.
            const double upper=score+(b*(1+e)+e*std::abs(score));
            if(upper<lower) continue;
            v=dot(w+size_t(i)*d,x,d); err=up(e*norms[i]*mx);
            ++evaluated;
            lower=std::max(lower,down(v-err));
            const double u=up(v+err);
            if(u>=lower) { possible[m++]=i; uppers.push_back(u); }
        }
        int keep=0;
        for(int j=0;j<m;++j) if(uppers[j]>=lower) possible[keep++]=possible[j];
        counts[0]=evaluated; counts[1]=keep;
        return keep>0?0:-1;
    } catch (...) { return -1; }
}

// Full score frontier: tighter certified error envelope and local FP64 refinement.
static int refine(const float* w, const float* x, const double* norm,
 int d, double mx, double e, int32_t* possible, int count) {
    if(count<=1) return count;
    try {
        std::vector<double> uppers; uppers.reserve(count);
        double lower=-INFINITY; int m=0;
        for(int j=0;j<count;++j) {
            const int i=possible[j];
            const double v=dot(w+size_t(i)*d,x,d), err=up(e*norm[i]*mx);
            lower=std::max(lower,down(v-err));
            const double upper=up(v+err);
            if(upper>=lower) {possible[m++]=i; uppers.push_back(upper);}
        }
        int keep=0;
        for(int j=0;j<m;++j) if(uppers[j]>=lower) possible[keep++]=possible[j];
        return keep?keep:-1;
    } catch (...) {return -1;}
}
extern "C" int crs_full(const float* w, const float* x, const float* score,
 const double* norm, const double* l2, int n, int d,
 double mx, double qnorm, double e, double e32, int32_t* possible) {
    if (std::fegetround()!=FE_TONEAREST) return -2;
#if defined(__SSE__)
    if (_mm_getcsr() & ((1u<<15)|(1u<<6))) return -2;
#endif
    const double under=4.0*(d+2)*std::numeric_limits<float>::min();
    int champ=0;
    for(int i=0;i<n;++i) {
        if(!std::isfinite(score[i])) return -1;
        if(score[i]>score[champ]) champ=i;
    }
    auto error=[&](int i) {
        return (e32*std::min(norm[i]*mx,l2[i]*qnorm)+under)*(1+e)+e*std::abs(double(score[i]));
    };
    const double lower=down(double(score[champ])-error(champ));
    int count=0;
    for(int i=0;i<n;++i) {
        if(double(score[i])+error(i)>=lower) possible[count++]=i;
    }
    return count?refine(w,x,norm,d,mx,e,possible,count):-1;
}
extern "C" void crs_full_panel(const float* w, const float* x, const float* score,
 const double* norm, const double* l2, int n, int d, int b,
 const double* mx, const double* qnorm, double e, double e32,
 int32_t* possible, int32_t* counts) {
    for(int j=0;j<b;++j) counts[j]=crs_full(w,x+size_t(j)*d,score+size_t(j)*n,norm,l2,n,d,mx[j],qnorm[j],e,e32,possible+size_t(j)*n);
}
extern "C" void crs_screen_panel(const float* w, const float* x,
 const float* partial, const double* norms, const double* headnorm,
 const double* tailnorm, const double* qnorm, int n, int d, int groups,
 int b, const double* mx, double e, double e32, int32_t* possible,
 int32_t* counts, int32_t* status) {
    for(int j=0;j<b;++j) status[j]=crs_screen(w,x+size_t(j)*d,partial+size_t(j)*n,norms,
     headnorm,tailnorm,qnorm+size_t(j)*(groups+1),n,d,groups,mx[j],e,e32,
     possible+size_t(j)*n,counts+size_t(j)*2);
}
