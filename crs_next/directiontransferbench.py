"""Spatially disjoint real-image evaluation and known partial transfer stress."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from skimage import data
from threadpoolctl import threadpool_limits
from crs_next.multirelationbench import patch
from crs_v05 import compile_biharmonic,learn_reference_residual,propose_reference_geometry,source_basis,propose_directional_transfer,directional_weights

PAIRS=[('camera','clock'),('astronaut','hubble_deep_field'),('coffee','immunohistochemistry'),('grass','microaneurysms'),('chelsea','colorwheel'),('rocket','coins'),('coffee','chelsea'),('camera','moon'),('brick','grass'),('grass','gravel'),('page','text'),('coins','rocket'),('astronaut','camera')]

def real(src,tgt,seed):
    S,Z,_,_=patch(getattr(data,src)());X,Y,g,_=patch(getattr(data,tgt)());rng=np.random.default_rng(seed);ix=rng.permutation(len(S))[:256];S,Z=S[ix],Z[ix]
    m=np.zeros((12,12),bool);m[4:8,4:8]=True;H=compile_biharmonic(m)
    st=time.perf_counter();hist=learn_reference_residual(S,Z,H,seed=seed);U=source_basis(hist.predict(S)-S@H);prep=time.perf_counter()-st
    te=np.flatnonzero(g==seed%4);tr=rng.permutation(np.flatnonzero(g!=seed%4));v,z=X[te],Y[te];lo=v.min(1)[:,None];hi=v.max(1)[:,None];scale=np.sqrt(np.mean((z-z.mean(0))**2));rows=[]
    for n in (32,128):
        if len(tr)<n or len(te)<8:continue
        t=tr[:n];x,y=X[t],Y[t];group=g[t]
        if len(np.unique(group))<2:continue
        names=['physics','full_source','global','diagonal','robust','hierarchical','dev27']
        def fit(mode):return propose_directional_transfer(hist,H,U,x,y,groups=group,seed=seed,mode=mode)
        fs=[lambda:v@H,lambda:hist.predict(v)]+[lambda mode=mode:fit(mode).predict(v) for mode in ('global','diagonal','robust','hierarchical')]+[lambda:propose_reference_geometry(hist,x,y,reference=H,groups=group,seed=seed,guard_reference=True).predict(v)]
        timings=[[] for _ in fs];pred=[None]*len(fs)
        for rep in range(3):
            for j in rng.permutation(len(fs)):
                st=time.perf_counter();pred[j]=np.clip(fs[j](),lo,hi);timings[j].append(time.perf_counter()-st)
        weights=fit('robust').weights;err=[float(np.sqrt(np.mean((a-z)**2))/max(scale,1e-12)) for a in pred]
        rows.append(dict(name=src+'->'+tgt,seed=seed,n=n,test=len(te),outputs=Y.shape[1],rank=U.shape[1],active=int(np.count_nonzero(weights)),weights=weights.tolist(),methods=names,nrmse=err,seconds=[median(a) for a in timings],prep=prep))
    return rows

def controlled():
    rows=[]
    for seed in range(20):
        rng=np.random.default_rng(seed+3600);n=64;p=12;D=rng.normal(size=(n,p));T=rng.normal(size=(2048,p));noise=rng.normal(scale=.35,size=(n,p));N=rng.normal(scale=.35,size=T.shape);groups=np.repeat(np.arange(4),n//4)
        for k in (0,3,6,12):
            theta=np.r_[np.ones(k),-np.ones(p-k)] # nontransferable directions reverse
            R=D*theta+noise;Z=T*theta+N;methods=['none','full','global','diagonal','robust','hierarchical'];weights=[directional_weights(R,D,groups,mode=m) for m in methods]
            rows.append(dict(seed=seed,k=k,methods=methods,rmse=[float(np.sqrt(np.mean((T*w-Z)**2))) for w in weights],active=int(np.count_nonzero(weights[-1])),false_active=int(np.count_nonzero(weights[-1][k:]))))
    return rows

if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        (out/'controlled.json').write_text(json.dumps(controlled(),indent=2));rows=[]
        for seed in map(int,sys.argv[2:]):
            for s,t in PAIRS:
                r=real(s,t,seed);rows.extend(r);(out/'real.json').write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,s,t,[(a['n'],a['active'],[round(x,4) for x in a['nrmse']]) for a in r],flush=True)
