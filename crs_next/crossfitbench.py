"""Matched target-label budgets; source-only histories; target holdout untouched."""
import json,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_next.invarianttabularbench import panel
from crs_v05 import (learn_historical_relations,MeanHistory,consensus_basis,source_basis,
    directional_family,fit_crossfit_policy,propose_reference_geometry,propose_multi_relation)
from crs_v05.crossfitcertificate import audit_member


def stream(name,X,Y,env,target,seed):
    rng=np.random.default_rng(seed); models=[];probes=[];start=time.perf_counter()
    for ids in env:
        ids=rng.permutation(ids);n=min(128,len(ids)*2//3);t,h=ids[:n],ids[n:];models.append(learn_historical_relations(X[t],Y[t],seed=seed));probes.append(X[h][:24])
    hist=MeanHistory(tuple(models));p=np.vstack(probes);A=np.array([m.predict(p) for m in models]);A=A-A.mean(axis=(0,1),keepdims=True);co=consensus_basis(A);sv=source_basis(A.mean(0));prep=time.perf_counter()-start;ids=rng.permutation(target)
    family=lambda x,y:directional_family(hist,sv,co,x,y,seed=seed)
    for n in (24,48,96):
        if len(ids)<n+12:continue
        t,h=ids[:n],ids[n:];x,y=X[t],Y[t];v,z=X[h],Y[h];scope=f'{name}/{seed}/{n}'; times=[];preds=[]
        def timed(fn):
            st=time.perf_counter();result=fn();times.append(time.perf_counter()-st);return result
        def fixed():
            nf=n*3//4;b,p=family(x[:nf],y[:nf]);a=audit_member(b,p,x[nf:],y[nf:],scope=scope);return b.predict(v),a.predict(v,scope=scope)
        preds.extend(timed(fixed))
        def ensemble(folds):
            a=fit_crossfit_policy(x,y,family,scope=scope,folds=folds,seed=seed)
            B,P=a._arrays(v);return (B.mean(0),P.mean(0)),sum(m.candidate is not None for m in a.members)
        (b4,p4),accepted4=timed(lambda:ensemble(4));preds.extend((b4,p4))
        (b8,p8),accepted8=timed(lambda:ensemble(8));preds.extend((b8,p8))
        preds.append(timed(lambda:propose_multi_relation(None,x,y,mode='cold',seed=seed).predict(v)))
        preds.append(timed(lambda:propose_reference_geometry(hist,x,y,seed=seed).predict(v)))
        def full_family():
            b,p=family(x,y);return [m.predict(v) for m in (b,*p)]
        preds.extend(timed(full_family))
        scale=max(np.sqrt(np.mean((z-z.mean(0))**2)),1e-12)
        yield dict(name=name,seed=seed,n=n,test=len(h),outputs=z.shape[1],prep=prep,seconds=times,accepted4=accepted4,accepted8=accepted8,nrmse=[float(np.sqrt(np.mean((q-z)**2))/scale) for q in preds])

if __name__=='__main__':
    out=Path(sys.argv[1]);out.parent.mkdir(parents=True,exist_ok=True);rows=[]
    with threadpool_limits(limits=1):
        for seed in map(int,sys.argv[2:]):
            for task in panel():
                r=list(stream(*task,seed));rows.extend(r);out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,task[0],[(a['n'],[round(v,4) for v in a['nrmse'][:8]]) for a in r],flush=True)
