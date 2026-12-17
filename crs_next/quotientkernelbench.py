"""Solver-only ablation: identical standardized ridge path, shared inputs.
Synthetic compact basis and redundant law matrix; excludes expression evaluation,
rank discovery, guards, and final model export. Tests the fold-moment kernel.
"""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05.innovation import _moment_cv
from crs_v05.quotientspace import _quotient_cv

def main(out):
    rows=[]
    with threadpool_limits(limits=1):
        for n in (256,2048,8192):
            for k in (8,16,32):
                for seed in (4921,4922,4923):
                    rng=np.random.default_rng(seed); B=rng.normal(size=(n,16)); H=rng.normal(size=(n,4)); R=rng.normal(size=(4,k)); L=H@R; y=B[:,0]+H[:,0]+rng.normal(size=n)*.5; folds=np.array_split(rng.permutation(n),3)
                    calls=[lambda:_moment_cv(B,L,y,folds),lambda:_quotient_cv(B,H,R,y,folds)]
                    ref=[f() for f in calls]; times=[[],[]]
                    for i in range(9):
                        for j in rng.permutation(2):
                            t=time.perf_counter(); calls[j](); times[j].append(time.perf_counter()-t)
                    rows.append(dict(n=n,k=k,seed=seed,full=median(times[0]),quotient=median(times[1]),max_abs=float(np.max(abs(ref[0]-ref[1]))),max_rel=float(np.max(abs(ref[0]-ref[1])/np.maximum(abs(ref[0]),1e-20)))))
    Path(out).write_text(json.dumps(rows,indent=2,allow_nan=False))
if __name__=='__main__':main(*sys.argv[1:])
