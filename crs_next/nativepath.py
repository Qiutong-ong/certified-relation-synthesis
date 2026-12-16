"""Fuse a learned increment model and its uncertainty probes for short CPU blocks."""

import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .continuous import expression


def code_for(model):
    if model.base is not None:
        raise ValueError("use the Python backend for a fallback World")
    d = int(model.width) - 1

    def num(x):
        if not np.isfinite(x):
            raise ValueError("invalid numerical literal")
        return float(x).hex()

    body = []
    for k, m in enumerate(model.models):
        lines, result = expression(m, d + 1, factor=False)
        body.append("{" + chr(10).join(lines) + f"y[{k}]=x[{k}] + " + result + ";}")
        if np.isfinite(model.lo[k]):
            body.append(f"y[{k}]=std::max(y[{k}],{num(model.lo[k])});")
        if np.isfinite(model.hi[k]):
            body.append(f"y[{k}]=std::min(y[{k}],{num(model.hi[k])});")
    body.append(f"double raw[{d}];std::copy(y,y+D,raw);")
    for k, (j, r, end) in model.links.items():
        k, j = int(k), int(j)
        if not (0 <= k < d and 0 <= j < d):
            raise ValueError("bad link")
        body.append(f"y[{k}]=x[{k}]+{num(r)}*{'raw' if end else 'x'}[{j}];")
    for k in model.angles:
        k = int(k)
        if not 0 <= k < d:
            raise ValueError("bad angle")
        body.append(f"y[{k}]=wrap(y[{k}]);")
    periodic = ",".join(str(int(j in model.angles)) for j in range(d))
    return (
        """
#include <cmath>
#include <algorithm>
constexpr int D=WIDTH,N=2*D+1;
constexpr bool angle[D]={ANGLES};
inline double wrap(double x){
 constexpr double pi=3.141592653589793;
 return x-2*pi*std::floor((x+pi)/(2*pi));
}
inline void advance(double* x,double* y){
 const int i=0;
 BODY
}
extern "C" int run(double* rays,const double* actions,const double* scale,const double* bounds,
                   double* out,long b,long h,const double* noise,double cutoff,long* lengths){
 for(long j=0;j<b;j++){
  double *z=rays+j*N*D;
  double peak=0;
  if(lengths)lengths[j]=h;
  for(long t=0;t<h;t++){
   for(int a=0;a<N;a++){
    double x[D+1];std::copy(z+a*D,z+(a+1)*D,x);
    x[D]=actions[j*h+t];
    advance(x,z+a*D);
   }
   double *row=out+(j*h+t)*(D+2);
   double s=0,n=0;
   for(int k=0;k<D;k++){
    row[k]=z[k];
    double v=std::max(0.,std::max(bounds[k]-z[k],z[k]-bounds[D+k]))/scale[k];
    n+=v*v;
    for(int a=1;a<N;a++){
     double diff=z[a*D+k]-z[k];
     double q=(angle[k]?wrap(diff):diff)/scale[k];
     s+=q*q;
    }
   }
   if(!std::isfinite(s+n))return 1;
   row[D]=std::sqrt(s/(2*D));row[D+1]=std::sqrt(n);
   if(lengths){
    double q=.003*std::sqrt(double(t+1))/std::max(.005,noise[j]);
    peak=std::max(peak,row[D]*std::sqrt(1+q*q)+.006*row[D+1]+.00004*(t+1));
    row[D]=peak;
    if(peak>=cutoff){lengths[j]=t;break;}
   }
  }
 }
 return 0;
}
""".replace("WIDTH", str(d))
        .replace("ANGLES", periodic)
        .replace("BODY", "\n".join(body))
    )


class NativePath:
    def __init__(self, engine):
        self.scale = np.array(engine.scale, dtype="d", order="C", copy=True)
        self.bounds = np.array(engine.bounds, dtype="d", order="C", copy=True)
        self.d = int(engine.model.width) - 1
        if (
            self.scale.shape != (self.d,)
            or self.bounds.shape != (2, self.d)
            or self.d < 1
            or not np.isfinite(self.scale).all() or not (self.scale > 0).all()
            or not np.isfinite(self.bounds).all() or np.any(self.bounds[0] > self.bounds[1])
            or len(engine.model.models) != self.d
        ):
            raise ValueError("invalid engine")
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "step.so")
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
                    path,
                ],
                input=code_for(engine.model).encode(),
                check=True,
            )
            self._call = ct.CDLL(path).run
        self._call.argtypes = [ct.c_void_p] * 5 + [
            ct.c_long,
            ct.c_long,
            ct.c_void_p,
            ct.c_double,
            ct.c_void_p,
        ]
        self._call.restype = ct.c_int

    def chunk(self, cloud, actions, *, noise=None, cutoff=None):
        z = np.array(cloud, dtype="d", order="C", copy=True)
        u = np.require(actions, dtype="d", requirements=["A", "C"])
        if (u.ndim != 2 or not u.size or z.shape != (len(u), 2 * self.d + 1, self.d)
                or not np.isfinite(u).all() or not np.isfinite(z).all()):
            raise ValueError("invalid native block")
        out = np.empty((*u.shape, self.d + 2))
        extra = (None, 0.0, None)
        if noise is not None:
            noise = np.require(noise, dtype="d", requirements=["A", "C"])
            if (noise.shape != (len(u),) or not np.isfinite(noise).all() or np.any(noise < 0)
                    or cutoff is None or np.isnan(cutoff)):
                raise ValueError("bad threshold")
            lengths = np.empty(len(u), dtype=ct.c_long)
            extra = noise.ctypes.data, cutoff, lengths.ctypes.data
            out.fill(np.nan)
        if self._call(
            *(x.ctypes.data for x in (z, u, self.scale, self.bounds, out)),
            *u.shape,
            *extra,
        ):
            raise ArithmeticError("invalid compiled trajectory")
        if noise is not None:
            stopped = lengths < u.shape[1]
            out[stopped, lengths[stopped], : self.d] = np.nan
            return (
                out[:, :, : self.d],
                out[:, :, self.d],
                lengths,
                int(lengths.sum() + stopped.sum()),
            )
        return z, out
