"""Equal-model query-time ablation. Synthetic inputs; not a task-accuracy panel."""
import json,sys,time
from statistics import median
from dataclasses import replace
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05.positiongeometry import PositionModel
from crs_v05.metricspace import paths,MetricModel
from crs_v05.synth import Model

def run():
    results=[]
    with threadpool_limits(limits=1):
        for p in (32,240,560):
            for n in (32,64):
                for seed in (113,114):
                    rng=np.random.default_rng(seed);X=rng.normal(size=(n,p));V=rng.normal(size=(512,p));A=X[:,:2]**2;y=A[:,0]+X[:,1];laws=(((('*',0,0),1.),),((('*',1,1),1.),));base=Model([1],np.array([.2]),.1,np.inf)
                    _,states=paths(X,A,y,X[:0],A[:0],laws,((1.,2.),),fit=True);s=states[0];idx=np.arange(n);c=rng.normal(size=(n,1));q=np.ones_like(c)
                    m=PositionModel(MetricModel(base,s,2,1.),s[0][idx],s[1][idx],c,q,.6)
                    f=replace(m,indices=idx);a=m.predict(V);b=f.predict(V);np.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-11)
                    ts=[[],[]]
                    for rep in range(7):
                        for i in rng.permutation(2):
                            t=time.perf_counter();(m,f)[i].predict(V);ts[i].append(time.perf_counter()-t)
                    results.append(dict(p=p,n=n,seed=seed,queries=len(V),reference_seconds=median(ts[0]),shared_seconds=median(ts[1]),maxdiff=float(np.max(np.abs(a-b)))))
    return results
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(),indent=2))
