"""Frozen SECA.35 confirmatory workload: disjoint spatial test regions or populations."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.datasets import load_digits,load_breast_cancer
from skimage import data
from skimage.restoration import inpaint_biharmonic
from threadpoolctl import threadpool_limits
from crs_next.multirelationbench import patch,pooled_krr
from crs_v05.multirelation import learn_historical_relations,propose_multi_relation
from crs_v05.referencegeometry import propose_reference_geometry


def panel():
    for src,tgt in [('astronaut','camera'),('coffee','chelsea'),('rocket','coins'),('camera','moon'),('brick','grass'),('grass','gravel'),('page','text'),('coins','rocket')]:
        S,Z,_,_=patch(getattr(data,src)());X,Y,g,H=patch(getattr(data,tgt)());yield f'{src}_to_{tgt}',S,Z,X,Y,g,H
    d=load_digits();a=d.data/16.;m=np.zeros((8,8),bool);m[2:6,2:6]=True;m=m.ravel();src=d.target<5;tgt=~src
    yield 'digits_0to4_to_5to9',a[src][:,~m],a[src][:,m],a[tgt][:,~m],a[tgt][:,m],None,None
    d=load_breast_cancer();a=d.data
    for c in (0,1):
        src=d.target==c;tgt=~src;mu=a[src].mean(0);s=np.maximum(a[src].std(0),1e-12);z=(a-mu)/s
        yield f'wdbc_{c}_to_{1-c}',z[src,:26],z[src,26:],z[tgt,:26],z[tgt,26:],None,None

def biharmonic():
    m=np.zeros((12,12),bool);m[4:8,4:8]=True
    return m

def stream(name,S,Z,X,Y,g,H,seed):
    rng=np.random.default_rng(seed);ix=rng.permutation(len(S))[:256];S,Z=S[ix],Z[ix];start=time.perf_counter();hist=learn_historical_relations(S,Z,seed=seed);prep=time.perf_counter()-start
    if g is not None:test=np.flatnonzero(g==seed%4);train=rng.permutation(np.flatnonzero(g!=seed%4))
    else:train,test=np.array_split(rng.permutation(len(X)),[len(X)//2])
    rows=[];bh=None;bh_time=None
    if H is not None:
        m=biharmonic();start=time.perf_counter();out=[]
        for v in X[test]:
            a=np.zeros(m.shape);a[~m]=v;out.append(inpaint_biharmonic(a,m)[m])
        bh=np.array(out);bh_time=time.perf_counter()-start
    for n in (32,128):
        if len(train)<n or len(test)<8:continue
        t=train[:n];x,y,v,z=X[t],Y[t],X[test],Y[test]
        def new():return propose_reference_geometry(hist,x,y,reference=H,seed=seed)
        def direct():return propose_reference_geometry(hist,x,y,reference=H,seed=seed,transfer=False)
        def tree(pool):
            a,b=(np.vstack((S,x)),np.vstack((Z,y))) if pool else (x,y)
            return ExtraTreesRegressor(n_estimators=64,min_samples_leaf=2,max_features=1.,random_state=seed,n_jobs=1).fit(a,b).predict(v)
        names=['crs','same_math_direct','target_krr','source_residual','pooled_krr','target_trees','pooled_trees','source_only','relation_krr']
        fns=[lambda:new().predict(v),lambda:direct().predict(v),lambda:propose_multi_relation(None,x,y,mode='cold',seed=seed).predict(v),lambda:propose_multi_relation(hist,x,y,mode='residual',seed=seed).predict(v),lambda:pooled_krr(S,Z,x,y,v,seed),lambda:tree(False),lambda:tree(True),lambda:hist.predict(v),lambda:propose_multi_relation(hist,x,y,mode='relation',seed=seed).predict(v)]
        if H is not None:
            names+=['harmonic','harmonic_residual'];fns += [lambda:v@H,lambda:propose_reference_geometry(hist,x,y,reference=H,seed=seed,mode='reference_residual').predict(v)]
        times=[[] for _ in fns];pred=[None]*len(fns)
        for rep in range(3):
            for j in rng.permutation(len(fns)):
                start=time.perf_counter();pred[j]=fns[j]();times[j].append(time.perf_counter()-start)
        if bh is not None:names+=['biharmonic'];pred.append(bh);times.append([bh_time])
        model=new();ref=direct();np.testing.assert_allclose(pred[0],pred[1],rtol=1e-8,atol=1e-8);assert model.config==ref.config;assert all(np.isfinite(p).all() for p in pred)
        scale=np.sqrt(np.mean((z-z.mean(0))**2));err=[float(np.sqrt(np.mean((p-z)**2))/max(scale,1e-12)) for p in pred]
        rows.append(dict(name=name,seed=seed,n=n,test=len(test),outputs=y.shape[1],source=len(S),prep=prep,methods=names,nrmse=err,seconds=[median(a) for a in times],config=model.config,weights=model.weights.tolist(),maxdiff=float(np.max(abs(pred[0]-pred[1])))))
    return rows

if __name__=='__main__':
    p=Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True);out=json.loads(p.read_text()) if p.exists() else [];done={(o['name'],o['seed']) for o in out}
    with threadpool_limits(limits=1):
        for name,S,Z,X,Y,g,H in panel():
            for seed in map(int,sys.argv[2:]):
                if (name,seed) in done:continue
                rows=stream(name,S,Z,X,Y,g,H,seed);out.extend(rows);p.write_text(json.dumps(out,indent=2,allow_nan=False));print(name,seed,[(r['n'],[round(v,4) for v in r['nrmse']],r['weights']) for r in rows],flush=True)
