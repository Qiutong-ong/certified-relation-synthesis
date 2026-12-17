"""SECA.44 family benchmark on real histories; same coefficients and scope.
Three-way interleaved times on already constructed banks; include full snapshot.
"""
import sys,json,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05.basiscompile import BasisBank
from crs_v05.basiscompile_reference35 import BasisBank as OldBank
from .basiscompactbench import build,equal,snapshots,fresh_panel
from .basiscompilebench import source_bank
from .invarianttabularbench import panel
from .crossfitnewbench import panel as new_panel


def run(path,seed):
    rng=np.random.default_rng(seed);rows=[]
    for name,X,Y,env,target in list(panel())+list(new_panel())+list(fresh_panel()):
        src=np.concatenate(env);m=X[src].mean(0);s=np.max(np.abs(X[src]-m),axis=0);X=(X-m)/np.where(s>1e-8,s,1.);ys=Y[src].std(0);Y=(Y-Y[src].mean(0))/np.where(ys>1e-8,ys,1.)
        k=64 if name in ('digits_0','wdbc_0','randhie_0') else 24
        _,models,_,fit,_=source_bank(X,Y,env,name,rng,k);ports=(tuple(f'x{i}' for i in range(X.shape[1])),tuple(f'y{i}' for i in range(Y.shape[1])));radius=np.full(X.shape[1],1.5)
        banks=[build(cls,models,name,ports) for cls in (OldBank,BasisBank)]
        def family():
            full,others=banks[1].snapshot_family(radius=radius,tolerances=(.01,.05,.1,.25));return (full,)+others
        fn=[lambda:snapshots(banks[0],radius),lambda:snapshots(banks[1],radius),family]
        # Warm mean cache, then time complete snapshot family and validate.
        ref=fn[0]();fn[1]();fn[2]();ts=[[],[],[]];out=[None]*3
        for _ in range(5):
            for j in rng.permutation(3):
                start=time.perf_counter();out[j]=fn[j]();ts[j].append(time.perf_counter()-start)
        for ss in out:
            for a,b in zip(ref,ss):equal(a,b);assert a.radius==b.radius
        # On held-out source/target rows check complete and compressed predictions.
        v=X[target];g=np.all(np.abs(v)<=radius,axis=1);maxdiff=0.
        for j in (1,2):
            for aa,bb in zip(out[0],out[j]):
                if aa.radius is not None and not g.any():continue
                xx=v if aa.radius is None else v[g]
                p=aa.predict(xx,scope=name);q=bb.predict(xx,scope=name);np.testing.assert_array_equal(p,q)
                maxdiff=max(maxdiff,float(np.max(np.abs(p-q))))
        rec=dict(name=name,k=k,n=len(v),terms=len(ref[0].terms),seconds=[float(np.median(t)) for t in ts],maxdiff=maxdiff);rows.append(rec);Path(path).write_text(json.dumps(rows,indent=2,allow_nan=False));print(rec,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1],int(sys.argv[2]))
