"""Exact-arithmetic fusion identity: floating-point replay on real data."""
import json,sys,time
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from threadpoolctl import threadpool_limits
from crs_v05.predictiveledger import learn_gain_ledger,fit_gain_predictors,_correction

def run(path):
    rng=np.random.default_rng(48);a=load_digits();x=a.data/16;mask=np.zeros((8,8),bool);mask[2:6,2:6]=1;mask=mask.ravel();X,Y=x[:,~mask],x[:,mask];rows=[]
    for k in (0,1,3,5,9):
        source=np.concatenate([rng.choice(np.flatnonzero(a.target==i),96,replace=False) for i in range(10) if i!=k]);env=np.array_split(np.arange(len(source)),9);hold=rng.permutation(np.flatnonzero(a.target==k));l=learn_gain_ledger(X[source],Y[source],env,seed=48);T,H=hold[:48],hold[48:];models=fit_gain_predictors(l,X[T],Y[T]);R=l.source.predict(X[T])
        for mode in ('meta','directional'):
            m=models[mode]
            def raw():
                b,d=_correction(X[T],Y[T],R,X[H],l.source.predict(X[H]),m.cold.config)
                return b+(d@m.weights if m.weights.ndim==1 else np.einsum('nqi,qi->nq',d,m.weights))
            def compiled():return m.predict(X[H])
            p,q=raw(),compiled();np.testing.assert_allclose(p,q,atol=2e-10,rtol=2e-10);t=[[],[]]
            for _ in range(7):
                for j in rng.permutation(2):
                    s=time.perf_counter();(raw,compiled)[j]();t[j].append(time.perf_counter()-s)
            rows.append(dict(name=k,mode=mode,test=len(H),max_abs=float(np.max(np.abs(p-q))),seconds=[float(np.median(v)) for v in t],quad_tensor=m.reference.quadratic is not None,radial=m.reference.radial_x is not None))
            Path(path).write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1])
