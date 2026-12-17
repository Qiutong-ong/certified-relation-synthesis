"""Fixed-gate kernel build ablation, identical geometry and predictions."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05.placedkernel import gates,placed_paths,PLACED
from crs_v05.metricspace import standard,parts,center,PENALTIES

def reference(X,A,y,V,W):
    x,v,*_=standard(X,V);a,w,*_=standard(A,W)
    raw,law,vr,vl=parts(x,x),parts(a,a),parts(v,x),parts(w,a)
    def kern(raw,law,a,b,h):
        l,d=raw;hh,_=law;S=gates(a)@gates(b).T
        return l+hh+np.exp(-d/h)+S*(1.+l+np.exp(-d/h))
    ym=float(y.mean());out=[]
    for _,h in PLACED:
        K,T=center(kern(raw,law,a,a,h),kern(vr,vl,w,a,h));e,U=np.linalg.eigh((K+K.T)*.5);e=np.maximum(e,0.)
        coef=U@((U.T@(y-ym))[:,None]/(e[:,None]+len(y)*np.array(PENALTIES)[None,:]));out.append(ym+T@coef)
    return np.column_stack(out)

def run():
    rows=[]
    with threadpool_limits(limits=1):
        for p in (32,240,560):
            for n in (32,128):
                for k in (2,12):
                    rng=np.random.default_rng(206+p+n+k);X=rng.normal(size=(n,p));V=rng.normal(size=(512,p));A=rng.normal(size=(n,k));W=rng.normal(size=(512,k));y=rng.normal(size=n)
                    f=[lambda:reference(X,A,y,V,W),lambda:placed_paths(X,A,y,V,W,())];a,b=[g() for g in f];assert np.array_equal(a,b)
                    times=[[],[]]
                    for rep in range(11):
                        for j in rng.permutation(2):
                            t=time.perf_counter();f[j]();times[j].append(time.perf_counter()-t)
                    rows.append(dict(p=p,n=n,k=k,queries=len(V),old_seconds=median(times[0]),new_seconds=median(times[1]),maxdiff=float(np.max(np.abs(a-b)))))
    return rows
if __name__=='__main__':
    r=run();Path(sys.argv[1]).write_text(json.dumps(r,indent=2));print(len(r),sum(x['old_seconds'] for x in r),sum(x['new_seconds'] for x in r),sum(x['old_seconds']>x['new_seconds'] for x in r))
