"""No physics prior: real disjoint populations and image quadrants."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from crs_next.referencegeometrybench import panel
from crs_v05 import learn_historical_relations,propose_reference_geometry,propose_multi_relation,source_basis,propose_directional_geometry
from sklearn.datasets import load_wine,load_diabetes,load_digits

def extra():
    a=load_digits();x=a.data/16;m=np.zeros((8,8),bool);m[2:6,2:6]=True;m=m.ravel()
    for name,src in [('digits_even_to_odd',a.target%2==0),('digits_odd_to_even',a.target%2==1)]:
        yield name,x[src][:,~m],x[src][:,m],x[~src][:,~m],x[~src][:,m],None,None
    a=load_wine();x=a.data
    for c in (0,1,2):
        src=a.target!=c;mu=x[src].mean(0);s=np.maximum(x[src].std(0),1e-12);z=(x-mu)/s
        yield 'wine_class_'+str(c),z[src,:9],z[src,9:],z[~src,:9],z[~src,9:],None,None
    a=load_diabetes();x=a.data;src=x[:,1]>0;mu=x[src].mean(0);s=np.maximum(x[src].std(0),1e-12);z=(x-mu)/s
    yield 'diabetes_cross_sex',z[src,:6],z[src,6:],z[~src,:6],z[~src,6:],None,None

def stream(name,S,Z,X,Y,g,H,seed):
    rng=np.random.default_rng(seed);ix=rng.permutation(len(S))[:256];S,Z=S[ix],Z[ix];st=time.perf_counter();hist=learn_historical_relations(S,Z,seed=seed);A=hist.predict(S);U=source_basis(A-A.mean(0));prep=time.perf_counter()-st
    if g is not None:te=np.flatnonzero(g==seed%4);tr=rng.permutation(np.flatnonzero(g!=seed%4))
    else:tr,te=np.array_split(rng.permutation(len(X)),2)
    v,z=X[te],Y[te];scale=max(np.sqrt(np.mean((z-z.mean(0))**2)),1e-12);rows=[]
    for n in (16,32,128):
        if len(tr)<n or len(te)<8:continue
        t=tr[:n];x,y=X[t],Y[t];gg=None if g is None else g[t]
        if gg is not None and len(np.unique(gg))<2:continue
        names=['cold','source','global','diagonal','robust','hierarchical','dev27']
        def fit(mode):return propose_directional_geometry(hist,U,x,y,groups=gg,seed=seed,mode=mode)
        fs=[lambda:propose_multi_relation(None,x,y,mode='cold',groups=gg,seed=seed).predict(v),lambda:hist.predict(v)]+[lambda mode=mode:fit(mode).predict(v) for mode in ('global','diagonal','robust','hierarchical')]+[lambda:propose_reference_geometry(hist,x,y,groups=gg,seed=seed).predict(v)]
        times=[[] for _ in fs];pred=[None]*len(fs)
        for rep in range(3):
            for j in rng.permutation(len(fs)):
                st=time.perf_counter();pred[j]=fs[j]();times[j].append(time.perf_counter()-st)
        weights=fit('robust').weights;np.testing.assert_allclose(fit('none').predict(v),pred[0],rtol=1e-10,atol=1e-10)
        rows.append(dict(name=name,seed=seed,n=n,test=len(te),outputs=Y.shape[1],rank=U.shape[1],active=int(np.count_nonzero(weights)),weights=weights.tolist(),methods=names,nrmse=[float(np.sqrt(np.mean((a-z)**2))/scale) for a in pred],seconds=[median(a) for a in times],prep=prep))
    return rows
if __name__=='__main__':
    from itertools import chain
    p=Path(sys.argv[1]);rows=[]
    with threadpool_limits(limits=1):
        for seed in map(int,sys.argv[2:]):
            for task in chain(panel(),extra()):
                r=stream(*task,seed);rows.extend(r);p.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,task[0],[(a['n'],a['active'],[round(x,4) for x in a['nrmse']]) for a in r],flush=True)
