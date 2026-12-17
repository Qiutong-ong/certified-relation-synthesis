"""Independent calibration split for bounded raw-pixel loss.
No claim that finite class datasets constitute iid deployment samples.
"""
import sys,json
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from threadpoolctl import threadpool_limits
from crs_v05.predictiveledger import learn_gain_ledger,fit_gain_predictors,audit_gain_predictors
from crs_v05.relationatlas import fit_relation_atlas

def run(path,seed):
    a=load_digits();x=a.data/16.;mask=np.zeros((8,8),bool);mask[2:6,2:6]=1;mask=mask.ravel();X,Y=x[:,~mask],x[:,mask];results=[]
    for k in range(10):
        rng=np.random.default_rng(seed);env=[rng.choice(np.flatnonzero(a.target==i),96,replace=False) for i in range(10) if i!=k];s=np.concatenate(env);ids=rng.permutation(np.flatnonzero(a.target==k));l=learn_gain_ledger(X[s],Y[s],np.array_split(np.arange(len(s)),len(env)),seed=seed)
        for n in (48,96):
            t,c,h=ids[:n//2],ids[n//2:n],ids[n:]
            models=fit_gain_predictors(l,X[t],Y[t],seed=seed);scope=f'digits/{k}/{n}/{seed}'
            policy=audit_gain_predictors(models['cold'],[models['meta'],models['directional']],X[c],Y[c],scope=scope,outcome_range=(0.,1.))
            preds=[np.clip(models[z].predict(X[h]),0,1) for z in ('cold','meta','directional')]+[policy.predict(X[h],scope=scope),np.clip(fit_relation_atlas(None,X[ids[:n]],Y[ids[:n]],mode='cold',seed=seed).predict(X[h]),0,1)]
            result=dict(name=f'digits_{k}',n=n,train=len(t),audit=len(c),test=len(h),selected=policy.audit.selected,scale=policy.audit.scale,lower_bound=policy.audit.lower_bound,mse=[float(np.mean((p-Y[h])**2)) for p in preds])
            results.append(result);Path(path).write_text(json.dumps(results,indent=2,allow_nan=False));print(result,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1],int(sys.argv[2]))
