"""Hold out entire target class(es) from historical source environments.
Fixed fit/calibration/test splits; all comparisons use matched history.
"""
import json,sys,time
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits,load_wine,load_breast_cancer,load_diabetes
from threadpoolctl import threadpool_limits
from crs_v05 import (learn_historical_relations,propose_directional_geometry,propose_multi_relation,propose_reference_geometry,source_basis,consensus_basis,MeanHistory,audit_transfer,apply_audit,audit_policy)

def panel():
    d=load_digits();a=d.data/16;mask=np.zeros((8,8),bool);mask[2:6,2:6]=1;mask=mask.ravel()
    for k in (0,1,2,3,4,5,6,7,8,9):
        env=[np.flatnonzero(d.target==j) for j in range(10) if j!=k];yield f'digits_{k}',a[:,~mask],a[:,mask],env,np.flatnonzero(d.target==k)
    d=load_wine();a=d.data
    for k in range(3):
        env=[np.flatnonzero(d.target==j) for j in range(3) if j!=k];ids=np.concatenate(env);m=a[ids].mean(0);s=np.maximum(a[ids].std(0),1e-12);z=(a-m)/s;yield f'wine_{k}',z[:,:9],z[:,9:],env,np.flatnonzero(d.target==k)
    d=load_breast_cancer();a=d.data
    for k in range(2):
        ids=np.flatnonzero(d.target!=k);z=(a-a[ids].mean(0))/np.maximum(a[ids].std(0),1e-12); # source environments differ in source-only tumor radius
        v=ids[np.argsort(a[ids,0])];env=np.array_split(v,3);yield f'wdbc_{k}',z[:,:26],z[:,26:],env,np.flatnonzero(d.target==k)
    d=load_diabetes();a=d.data
    for k in (False,True):
        ids=np.flatnonzero((a[:,1]>0)!=k);v=ids[np.argsort(a[ids,2])];env=np.array_split(v,3);yield f'diabetes_{k}',a[:,:6],a[:,6:],env,np.flatnonzero((a[:,1]>0)==k)

def stream(name,X,Y,env,target,seed,fraction=.5):
    rng=np.random.default_rng(seed);st=time.perf_counter();models=[];probes=[];src=[]
    for ids in env:
        ids=rng.permutation(ids);n=min(128,len(ids)*2//3);t,h=ids[:n],ids[n:];models.append(learn_historical_relations(X[t],Y[t],seed=seed));probes.append(X[h][:24]);src.extend(t)
    hist=MeanHistory(tuple(models));p=np.vstack(probes);A=np.array([m.predict(p) for m in models]);# subtract shared probe mean, retain between-environment offsets
    A=A-A.mean(axis=(0,1),keepdims=True);co=consensus_basis(A);sv=source_basis(A.mean(0));prep=time.perf_counter()-st;ids=rng.permutation(target);rows=[]
    for n in (24,48,96):
        if len(ids)<n+12:continue
        nf=int(n*fraction);t,c,h=ids[:nf],ids[nf:n],ids[n:];x,y=X[t],Y[t];v,z=X[h],Y[h];u,j=X[c],Y[c];start=time.perf_counter()
        cold=propose_directional_geometry(hist,sv,x,y,seed=seed,mode='none');glob=propose_directional_geometry(hist,sv,x,y,seed=seed,mode='global');var=propose_directional_geometry(hist,sv,x,y,seed=seed,mode='hierarchical');inv=propose_directional_geometry(hist,co.basis,x,y,seed=seed,mode='hierarchical');inv.weights*=co.stability
        # Freeze all models prior to calibration. No refit after audit.
        models2=[inv,var,glob];bc=cold.predict(u);pc=[m.predict(u) for m in models2];aud=audit_transfer(j,bc,pc,scope=f'{name}/{seed}/{n}');b=cold.predict(v);pt=[m.predict(v) for m in models2];selected=apply_audit(b,pt,aud);policy=audit_policy(cold,models2,u,j,scope=aud.scope);np.testing.assert_array_equal(policy.predict(v,scope=aud.scope),selected);seconds=time.perf_counter()-start
        allids=ids[:n];coldall=propose_multi_relation(None,X[allids],Y[allids],mode='cold',seed=seed).predict(v);dev28=propose_directional_geometry(hist,sv,X[allids],Y[allids],seed=seed,mode='hierarchical').predict(v);dev27=propose_reference_geometry(hist,X[allids],Y[allids],seed=seed).predict(v)
        invall=propose_directional_geometry(hist,co.basis,X[allids],Y[allids],seed=seed,mode='hierarchical');invall.weights*=co.stability;preds=[b,hist.predict(v),pt[2],pt[1],pt[0],selected,coldall,dev28,dev27,invall.predict(v)];scale=max(np.sqrt(np.mean((z-z.mean(0))**2)),1e-12)
        rows.append(dict(name=name,n=n,fit=nf,seed=seed,test=len(h),outputs=z.shape[1],nrmse=[float(np.sqrt(np.mean((q-z)**2))/scale) for q in preds],audit=aud.__dict__,prep=prep,seconds=seconds))
    return rows
if __name__=='__main__':
    out=Path(sys.argv[1]);rows=[]
    with threadpool_limits(limits=1):
        for seed in map(int,sys.argv[3:]):
            for task in panel():
                r=stream(*task,seed,fraction=float(sys.argv[2]));rows.extend(r);out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,task[0],[(a['n'],[round(v,3) for v in a['nrmse']]) for a in r],flush=True)
