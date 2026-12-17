"""Real observations: disjoint source/test rows or chronological blocks."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
import statsmodels.api as sm
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold,GridSearchCV
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from crs_v05 import AbstractRelationSpace,AccuracyLawSpace,solve
from crs_next.jointcompilebench import panels
from crs_next.growthbench import metrics

def tasks():
    for name,x,ys in panels():
        yield name,x,ys,None,False
    d=load_breast_cancer();x=d.data
    yield 'wdbc_diagnosis',x[:,:10],[x[:,20],x[:,24],d.target.astype(float)],None,False
    d=sm.datasets.star98.load_pandas().data;x=d.iloc[:,2:14].to_numpy(float);y=(d.NABOVE/(d.NABOVE+d.NBELOW)).to_numpy(float)
    yield 'star98_math',x,[y]*3,None,False
    d=sm.datasets.modechoice.load_pandas().data;x=d[['mode','ttme','invc','invt','gc','hinc','psize']].to_numpy(float);y=d.choice.to_numpy(float)
    yield 'modechoice_group',x,[y]*3,d.individual.to_numpy(),False
    d=sm.datasets.macrodata.load_pandas().data
    rates=np.column_stack([np.diff(np.log(d[k].to_numpy(float))) for k in ('realgdp','realcons','realinv','realgovt','realdpi','cpi')]);x=np.column_stack([rates[1:-1],rates[:-2]])
    yield 'macro_forecast',x,[rates[2:,i] for i in (1,2,0)],None,True
    z=sm.datasets.co2.load_pandas().data.co2.to_numpy(float);lag=(1,2,4,8,13,26,52);ids=np.arange(max(lag),len(z));x=np.column_stack([z[ids-k] for k in lag]);y=z[ids];ok=np.isfinite(x).all(1)&np.isfinite(y)
    yield 'co2_forecast',x[ok],[y[ok]]*3,None,True
    z=sm.datasets.sunspots.load_pandas().data.SUNACTIVITY.to_numpy(float);ids=np.arange(12,len(z));x=np.column_stack([z[ids-k] for k in (1,2,3,4,5,6,9,12)]);y=z[ids]
    yield 'sunspot_forecast',x,[y]*3,None,True

def stream(name,x,ys,group,chron,seed):
    rng=np.random.default_rng(seed)
    if group is not None:
        units=rng.permutation(np.unique(group));blocks=[np.flatnonzero(np.isin(group,u)) for u in np.array_split(units,4)]
    elif chron:blocks=np.array_split(np.arange(len(x)),4)
    else:blocks=np.array_split(rng.permutation(len(x)),4)
    lib=AbstractRelationSpace();space=AccuracyLawSpace([str(i) for i in range(x.shape[1])]);source=[];start=time.perf_counter()
    for i,block in enumerate(blocks[:2]):
        if group is not None:
            parts=np.array_split(np.unique(group[block]),3);a,b,c=[block[np.isin(group[block],p)] for p in parts]
        else:
            if len(block)>360:block=block[np.linspace(0,len(block)-1,360,dtype=int)]
            a,b,c=np.split(block,[int(.6*len(block)),int(.8*len(block))])
        if len(a)<8 or len(b)<3 or len(c)<3 or ys[i][c].std()<1e-12:continue
        m=solve(x[a],ys[i][a],x[b],ys[i][b],mode='stable');source.append(bool(space.remember(m,x[c],ys[i][c],max_error=1.)))
    prep=time.perf_counter()-start;rows=[]
    for j,block in enumerate(blocks[2:]):
        for labels in (16,32,64):
            if group is not None:
                gs=np.unique(group[block]);n=labels//4;a=block[np.isin(group[block],gs[:n])];b=block[np.isin(group[block],gs[n:n+3])];c=block[np.isin(group[block],gs[n+3:])]
            else:
                if len(block)<labels+15:continue
                a,b,c=np.split(block,[labels,labels+max(3,min(12,(len(block)-labels)//4))])
            if len(a)<8 or len(b)<3 or len(c)<8 or ys[2][c].std()<1e-12:continue
            X,y,V,v,T,u=x[a],ys[2][a],x[b],ys[2][b],x[c],ys[2][c];args=X,y,V,v
            def poly():
                return GridSearchCV(make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),StandardScaler(),Ridge()),{'ridge__alpha':[l*len(y) for l in (.01,.1,1.,10.)]},cv=KFold(4,shuffle=True,random_state=431),scoring='neg_mean_squared_error',n_jobs=1).fit(np.vstack((X,V)),np.r_[y,v])
            XV=np.vstack((X,V));yv=np.r_[y,v]
            fns={'dev10':lambda:lib.propose_compact_joint(space,*args),'evidence':lambda:lib.propose_evidence_transfer(space,*args),'no_atoms':lambda:lib.propose_evidence_transfer(space,*args,shared_atoms=False),'cold':lambda:lib.propose_compact_joint(space,*args,use_history=False),'dev10_all':lambda:lib.propose_compact_joint(space,XV,yv,V,v),'cold_all':lambda:lib.propose_compact_joint(space,XV,yv,V,v,use_history=False),'poly':poly,'trees':lambda:ExtraTreesRegressor(n_estimators=64,min_samples_leaf=3,random_state=431,n_jobs=1).fit(XV,yv),'hgb':lambda:HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=15,min_samples_leaf=5,l2_regularization=.1,random_state=431).fit(XV,yv)}
            times={k:[] for k in fns};models={}
            for rep in range(2):
                for k in rng.permutation(list(fns)):
                    t=time.perf_counter();o=fns[k]();getattr(o,'model',o).predict(T);times[k].append(time.perf_counter()-t);models[k]=o
            out={k:dict(nrmse=metrics(getattr(o,'model',o),T,u),seconds=median(times[k])) for k,o in models.items()}
            for k in ('dev10','evidence','no_atoms','cold','dev10_all','cold_all'):out[k]['route']=models[k].route
            for k in out:
                if not np.isfinite(out[k]['nrmse']):out[k]['nrmse']=None;out[k]['nonfinite_prediction']=True
            out['evidence']['atoms']=models['evidence'].atoms;out['evidence']['laws']=models['evidence'].laws;out['evidence']['weight']=models['evidence'].weight
            rows.append(dict(name=name,seed=seed,task=j,labels=labels,n_train=len(y),n_calibration=len(v),n_test=len(u),**out))
    return dict(name=name,seed=seed,chronological=chron,grouped=group is not None,source=source,prep_seconds=prep,rows=rows)

if __name__=='__main__':
    p=Path(sys.argv[1]);r=json.loads(p.read_text()) if p.exists() else [];done={(v['name'],v['seed']) for v in r}
    with threadpool_limits(limits=1):
        for name,x,ys,group,chron in tasks():
            for seed in map(int,sys.argv[2:]):
                if (name,seed) in done or (chron and seed!=int(sys.argv[2])):continue
                o=stream(name,x,ys,group,chron,seed);r.append(o);p.write_text(json.dumps(r,indent=2,allow_nan=False));rows=o['rows']
                if rows:print(name,seed,len(rows),[(k,round(np.mean([a[k]['nrmse'] for a in rows if a[k]['nrmse'] is not None]),4),round(sum(a[k]['seconds'] for a in rows),4)) for k in ('dev10','evidence','no_atoms','dev10_all','cold_all','poly','trees','hgb')], 'calibrated',sum(a['evidence']['route']=='calibrated' for a in rows),flush=True)
