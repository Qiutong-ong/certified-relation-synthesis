"""Scaling with real source fits, same declared polynomial objective at each prefix."""
import json,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05.basiscompile import BasisBank
from .basiscompilebench import source_bank,sequential
from .invarianttabularbench import panel
from .crossfitnewbench import panel as new_panel
from .affinecompilebench import timepair

def run(path):
    rng=np.random.default_rng(4291);out=[]
    for name,X,Y,env,target in list(panel())+list(new_panel()):
        if name not in ('digits_0','wdbc_0','star98_0'):continue
        src=np.concatenate(env);m=X[src].mean(0);s=np.max(np.abs(X[src]-m),axis=0);X=(X-m)/np.where(s>1e-8,s,1.);ys=Y[src].std(0);Y=(Y-Y[src].mean(0))/np.where(ys>1e-8,ys,1.)
        _,models,_,fit,build=source_bank(X,Y,env,name,rng,256);v=X[target];ports=(tuple(f'x{i}' for i in range(X.shape[1])),tuple(f'y{i}' for i in range(Y.shape[1])));bank=BasisBank(scope=name,ports=ports,max_degree=3);update=0.
        for i,(t,c,w) in enumerate(models):
            start=time.perf_counter();bank.append(t,c,source_id=str(i),scope=name,ports=ports,weight=w);update+=time.perf_counter()-start
            k=i+1
            if k not in (16,64,256):continue
            start=time.perf_counter();s=bank.snapshot();snap=time.perf_counter()-start
            times,ps=timepair(lambda:sequential(models[:k],v),lambda:s.predict(v,scope=name),rng,11);np.testing.assert_allclose(*ps,rtol=1e-11,atol=1e-11)
            out.append(dict(name=name,k=k,n=len(v),occurrences=sum(len(t) for t,c,w in models[:k]),terms=len(s.terms),update=update,snapshot=snap,source_fit_256=fit,seconds=times,maxdiff=float(np.max(np.abs(ps[0]-ps[1])))));Path(path).write_text(json.dumps(out,indent=2));print(name,k,out[-1],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1])
