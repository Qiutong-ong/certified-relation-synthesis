"""Frozen source libraries, independently held-out natural target labels."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold,GridSearchCV
from crs_next.growthbench import datasets,metrics
from crs_v05 import AbstractRelationSpace,AccuracyLawSpace,solve

def panels():
    yield from datasets()
    import statsmodels.api as sm
    d=sm.datasets.anes96.load_pandas().data
    x=d[['age','educ','income','TVnews','selfLR','logpopul']].to_numpy(float)
    yield 'anes96',x,[d['ClinLR'].to_numpy(float),d['DoleLR'].to_numpy(float),d['PID'].to_numpy(float)]
    d=sm.datasets.engel.load_pandas().data
    yield 'engel',d[['income']].to_numpy(float),[d.foodexp.to_numpy(float)]*3

def compare(name,x,ys,seed):
    rng=np.random.default_rng(seed); a,b,c,d,e,f,g,h=np.array_split(rng.permutation(len(x)),8)
    lib=AbstractRelationSpace(); space=AccuracyLawSpace([str(i) for i in range(x.shape[1])]);t=time.perf_counter(); source=[]
    for i,(tr,va,asmt) in enumerate(((a,b,c),(d,e,f))):
        if np.std(ys[i][asmt])<=1e-12: continue
        m=solve(x[tr],ys[i][tr],x[va],ys[i][va],mode='stable');source.append([lib.remember(str(i),m,x[asmt],ys[i][asmt],max_error=1.),space.remember(m,x[asmt],ys[i][asmt],max_error=1.)])
    templates=len(lib.templates); prep=time.perf_counter()-t
    ft,fv=np.split(g,[int(.75*len(g))]);X,y,V,v=x[ft],ys[2][ft],x[fv],ys[2][fv];T,u=x[h],ys[2][h];args=X,y,V,v
    if len(ft)<16 or len(fv)<3 or np.std(u)<=1e-12:return
    def poly(deg):
        est=make_pipeline(StandardScaler(),PolynomialFeatures(deg,include_bias=False),StandardScaler(),Ridge())
        return GridSearchCV(est,{'ridge__alpha':[l*len(y) for l in (.001,.01,.1,1.)]},cv=KFold(4,shuffle=True,random_state=431),scoring='neg_mean_squared_error',n_jobs=1).fit(X,y)
    fns={'dev9':lambda:lib.propose_separable(space,*args,budget=8192,pair_budget=8192),'joint':lambda:lib.propose_joint(space,*args),'cold_joint':lambda:lib.propose_joint(space,*args,use_history=False),'ridge':lambda:poly(1),'poly':lambda:poly(2),'trees':lambda:ExtraTreesRegressor(n_estimators=64,min_samples_leaf=3,random_state=431,n_jobs=1).fit(X,y)}
    times={k:[] for k in fns}; models={}
    for _ in range(2):
        for k in rng.permutation(list(fns)):
            t=time.perf_counter();o=fns[k]();m=getattr(o,'model',o);m.predict(T);times[k].append(time.perf_counter()-t);models[k]=o
    out={k:dict(nrmse=metrics(getattr(o,'model',o),T,u),seconds=median(times[k])) for k,o in models.items()}
    for k in ('dev9','joint','cold_joint'):
        o=models[k];out[k]['route']=o.route
        if k!='dev9':out[k].update(config=o.config,candidates=o.candidates,inherited=o.inherited,selected_history=o.selected_history)
    return dict(name=name,seed=seed,n_train=len(y),n_test=len(u),source=source,templates=templates,prep_seconds=prep,**out)

if __name__=='__main__':
    path=Path(sys.argv[1]);rows=[];seeds=tuple(map(int,sys.argv[2:]))
    with threadpool_limits(limits=1):
        for name,x,ys in panels():
            for seed in seeds:
                r=compare(name,x,ys,seed)
                if r is None:continue
                rows.append(r);path.write_text(json.dumps(rows,indent=2,allow_nan=False));print(name,seed,*[(k,round(r[k]['nrmse'],4),round(r[k]['seconds'],4),r[k].get('route','')) for k in ('dev9','joint','cold_joint','ridge','poly','trees')],flush=True)
