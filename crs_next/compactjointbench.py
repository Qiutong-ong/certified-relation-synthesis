"""Repeated few-label real targets, no injected mathematical ground truth."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold,GridSearchCV
from sklearn.ensemble import ExtraTreesRegressor
from crs_v05 import AbstractRelationSpace,AccuracyLawSpace,solve
from crs_next.jointcompilebench import panels
from crs_next.growthbench import metrics

def stream(name,x,ys,seed):
    rng=np.random.default_rng(seed); idx=rng.permutation(len(x)); src=idx[:len(x)//2]; rest=idx[len(src):]
    lib=AbstractRelationSpace(); space=AccuracyLawSpace([str(i) for i in range(x.shape[1])]); t=time.perf_counter(); source=[]
    for block,i in zip(np.array_split(src,2),range(2)):
        a,b,c=np.split(block,[int(.6*len(block)),int(.8*len(block))]); m=solve(x[a],ys[i][a],x[b],ys[i][b],mode='stable');source.append([lib.remember(str(i),m,x[c],ys[i][c],max_error=1.),space.remember(m,x[c],ys[i][c],max_error=1.)])
    prep=time.perf_counter()-t; rows=[]
    for j,block in enumerate(np.array_split(rest,4)):
        n=min(32,len(block)//2); a,b,c=np.split(block,[n,n+max(3,(len(block)-n)//4)])
        if len(a)<16 or len(c)<8 or np.std(ys[2][c])<=1e-12:continue
        X,y,V,v,T,u=x[a],ys[2][a],x[b],ys[2][b],x[c],ys[2][c];args=X,y,V,v
        def ridge():
            return GridSearchCV(make_pipeline(StandardScaler(),Ridge()),{'ridge__alpha':[l*len(y) for l in (.001,.01,.1,1.,10.)]},cv=KFold(4,shuffle=True,random_state=431),scoring='neg_mean_squared_error',n_jobs=1).fit(X,y)
        fns={'dev9':lambda:lib.propose_separable(space,*args,budget=8192,pair_budget=8192),'compact':lambda:lib.propose_compact_joint(space,*args),'cold':lambda:lib.propose_compact_joint(space,*args,use_history=False),'ridge':ridge,'trees':lambda:ExtraTreesRegressor(n_estimators=64,min_samples_leaf=3,random_state=431,n_jobs=1).fit(X,y)}
        times={k:[] for k in fns}; models={}
        for _ in range(3):
            for k in rng.permutation(list(fns)):
                t=time.perf_counter();o=fns[k]();m=getattr(o,'model',o);m.predict(T);times[k].append(time.perf_counter()-t);models[k]=o
        out={k:dict(nrmse=metrics(getattr(o,'model',o),T,u),seconds=median(times[k])) for k,o in models.items()}
        for k in ('dev9','compact','cold'):out[k]['route']=models[k].route
        out['compact']['config']=[float(a) if np.isfinite(a) else None for a in models['compact'].config];out['compact']['laws']=models['compact'].laws
        rows.append(dict(name=name,seed=seed,task=j,n_train=n,n_test=len(c),**out))
    return dict(name=name,seed=seed,source=source,prep_seconds=prep,rows=rows)
if __name__=='__main__':
    p=Path(sys.argv[1]); results=json.loads(p.read_text()) if p.exists() else []; done={(r['name'],r['seed']) for r in results}
    with threadpool_limits(limits=1):
        for name,x,ys in panels():
            for seed in map(int,sys.argv[2:]):
                if (name,seed) in done: continue
                result=stream(name,x,ys,seed); results.append(result);p.write_text(json.dumps(results,indent=2,allow_nan=False));r=result['rows'];
                if not r: continue
                print(name,seed,len(r),[(k,round(np.mean([a[k]['nrmse'] for a in r]),4),round(sum(a[k]['seconds'] for a in r),4)) for k in ('dev9','compact','cold','ridge','trees')],flush=True)
