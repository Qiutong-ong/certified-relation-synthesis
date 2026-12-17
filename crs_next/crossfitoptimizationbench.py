"""Matched dev30 vs dev31, identical data, fixed candidates, independent audit.
Times include policy fitting and both baseline and admitted predictions.
"""
import sys,json,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import learn_historical_relations,MeanHistory,consensus_basis,source_basis
from crs_v05 import crossfitcertificate38_reference as old, crossfitcertificate as new
from .invarianttabularbench import panel
from .crossfitnewbench import panel as new_panel


def run(out,seeds):
    rows=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        for name,X,Y,env,target in list(panel())+list(new_panel()):
            models=[];probes=[]
            for ids in env:
                ids=rng.permutation(ids);n=min(128,len(ids)*2//3);t,h=ids[:n],ids[n:];models.append(learn_historical_relations(X[t],Y[t],seed=seed));probes.append(X[h][:24])
            hist=MeanHistory(tuple(models));p=np.vstack(probes);A=np.array([m.predict(p) for m in models]);A=A-A.mean(axis=(0,1),keepdims=True);co=consensus_basis(A);sv=source_basis(A.mean(0));ids=rng.permutation(target)
            for n in (24,48,96):
                if len(ids)<n+12:continue
                t,h=ids[:n],ids[n:];x,y=X[t],Y[t];v,z=X[h],Y[h];scope=f'{name}/{seed}/{n}';scale=max(np.sqrt(np.mean((z-z.mean(0))**2)),1e-12)
                for mode in ('empirical','statistical') if name.startswith(('digits_','star98_')) else ('empirical',):
                    opts=dict(alpha=.05,outcome_range=(0,1)) if mode=='statistical' else {}
                    def evaluate(mod):
                        start=time.perf_counter();a=mod.fit_crossfit_policy(x,y,lambda xx,yy:mod.directional_family(hist,sv,co,xx,yy,seed=seed),scope=scope,folds=4,seed=seed,**opts);b=a.predict(v,scope=scope,baseline=True);p=a.predict(v,scope=scope);return time.perf_counter()-start,a,b,p
                    times=[[],[]];res=[None,None]
                    for repeat in range(3):
                        for j in rng.permutation(2):
                            d=evaluate((old,new)[j]);times[j].append(d[0]);res[j]=d[1:]
                        a,b,p=res[0];aa,bb,pp=res[1];assert [m.audit for m in a.members]==[m.audit for m in aa.members], (name,n,mode)
                        assert (a.mixture_lower,a.ensemble_lower,a.ensemble_enabled)==(aa.mixture_lower,aa.ensemble_lower,aa.ensemble_enabled)
                        np.testing.assert_array_equal(b,bb);np.testing.assert_array_equal(p,pp)
                    rows.append(dict(name=name,seed=seed,n=n,mode=mode,test=len(v),outputs=z.shape[1],seconds=[float(np.median(s)) for s in times],nrmse=float(np.sqrt(np.mean((p-z)**2))/scale),accepted=sum(m.candidate is not None for m in a.members),enabled=bool(a.ensemble_enabled),maxdiff=float(np.max(np.abs(p-pp))),raw_times=times))
                    Path(out).write_text(json.dumps(rows,indent=2,allow_nan=False))
            print(seed,name,len(rows),flush=True)
    return rows

if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1],map(int,sys.argv[2:]))
