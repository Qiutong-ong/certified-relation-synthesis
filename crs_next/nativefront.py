"""CPU replay kernel. Keep only current particle states and a horizon-length stack."""

import ctypes as ct
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .nativepath import code_for


def _stepper(model):
    if model.base is not None:
        m = model.base
        if any(np.isfinite(m.lo[i]) or np.isfinite(m.hi[i]) for i in m.links):
            raise ValueError("bounded fallback link requires Python backend")
        model = SimpleNamespace(
            base=None,
            width=model.width,
            angles=model.angles,
            models=m.models,
            lo=m.lo,
            hi=m.hi,
            links={i: (j, r, True) for i, (j, r) in m.links.items()},
        )
    if len(model.models) != model.width - 1:
        raise ValueError("model dimension mismatch")
    return code_for(model).split('extern "C"')[0]


def program(main, shadow):
    if main.width != shadow.width or main.angles != shadow.angles:
        raise ValueError("state domains differ")
    return """
#include <cmath>
#include <algorithm>
#include <vector>
namespace primary {
MAIN
}
namespace reference {
SHADOW
}
constexpr int D=primary::D;
struct Part {long end;double c,g;};
extern "C" int predict(const double* start,const double* probes,const double* u,
  const double* scale,double* y,double* score,long B,long H,long K,double tol){
 try{
 std::vector<double> cloud(K*D),peak(K);
 std::vector<Part> stack(H);
 for(long b=0;b<B;b++){
  std::copy(probes+b*K*D,probes+(b+1)*K*D,cloud.begin());
  std::fill(peak.begin(),peak.end(),0.);
  double prev=0;
  long size=0;
  for(long t=0;t<H;t++){
   const long id=b*H+t;
   double* center=y+id*D;
   double x[D+1];
   const double* prior=t?center-D:start+b*D;
   std::copy(prior,prior+D,x);
   x[D]=u[id];
   primary::advance(x,center);
   double p=0;
   for(long j=0;j<K;j++){
    double* a=cloud.data()+D*j;
    std::copy(a,a+D,x);
    reference::advance(x,a);
    double r=0;
    for(int l=0;l<D;l++){
     double q=a[l]-center[l];
     if(primary::angle[l])q=primary::wrap(q);
     q/=scale[l];r+=q*q;
    }
    if(!std::isfinite(r))return 1;
    peak[j]=std::max(peak[j],std::sqrt(r/D));
    double z=1./std::max(1e-9,peak[j]/tol);
    p+=1./(1.+z*z*z*z*z);
   }
   p/=K;
   double c=p-prev,g=std::max(1.-p,1e-10);
   prev=p;
   while(size && stack[size-1].c*g>c*stack[size-1].g){
    --size;c+=stack[size].c;g+=stack[size].g;
   }
   stack[size++]={t,c,g};
  }
  long t=0;
  for(long k=0;k<size;k++){
   while(t<=stack[k].end)score[b*H+t++]=stack[k].c/stack[k].g;
  }
 }
 return 0;
 }catch(...){return 2;}
}
""".replace("MAIN", _stepper(main)).replace("SHADOW", _stepper(shadow))


class NativeFront:
    def __init__(self, ref):
        self._d = ref.engine.model.width - 1
        code = program(ref.engine.model, ref.reference)
        with tempfile.TemporaryDirectory() as tmp:
            dest = str(Path(tmp) / "front.so")
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-std=c++17",
                    "-march=native",
                    "-fno-math-errno",
                    "-ffp-contract=off",
                    "-fPIC",
                    "-shared",
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    dest,
                ],
                input=code.encode(),
                check=True,
            )
            self._run = ct.CDLL(dest).predict
        self._run.argtypes = [ct.c_void_p] * 6 + [ct.c_long] * 3 + [ct.c_double]
        self._run.restype = ct.c_int

    def run(self, start, rays, u, scale, tol):
        start, rays, u, scale = [
            np.require(a, dtype="d", requirements=["C", "A"])
            for a in (start, rays, u, scale)
        ]
        if (
            u.ndim != 2
            or not u.size
            or rays.ndim != 3
            or not rays.size
            or start.shape != (len(u), self._d)
            or rays.shape != (len(u), rays.shape[1], self._d)
            or scale.shape != (self._d,)
            or not all(np.isfinite(a).all() for a in (start, rays, u, scale))
            or not (scale > 0).all()
            or not 0 < tol < np.inf
        ):
            raise ValueError("invalid inputs")
        y = np.empty((*u.shape, self._d))
        s = np.empty(u.shape)
        if self._run(
            *(x.ctypes.data for x in (start, rays, u, scale, y, s)),
            *u.shape,
            rays.shape[1],
            tol,
        ):
            raise ArithmeticError("invalid trajectory or insufficient memory")
        if not np.isfinite(y).all() or not np.isfinite(s).all():
            raise ArithmeticError("nonfinite native prediction")
        return y, s
