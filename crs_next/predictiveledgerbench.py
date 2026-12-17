"""SECA.48 real-data held-out environment benchmark, sklearn bundled data.
No external downloads. All methods share sampled source and target support;
test rows are untouched by all fitting. Task settings are not independent.
"""
import json,sys,time
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits,load_diabetes,load_wine,load_breast_cancer
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from crs_v05.predictiveledger import learn_gain_ledger,fit_gain_predictors
from crs_v05.relationatlas import learn_relation_atlas,fit_relation_atlas
from crs_v05.multirelation import learn_historical_relations
from crs_v05.referencegeometry import propose_reference_geometry
from crs_v05.invariantspace import splits

NAMES=('cold','affine','unmeta','meta_affine','meta','source_only','compiled','dev39_affine','dev39_rich','dev27','extra_trees','pooled_affine','pooled_quadratic','pooled_radial','directional_affine','directional')

def panel(kind='old'):
    if kind in ('old','develop','confirm'):
        a=load_digits();x=a.data/16;mask=np.zeros((8,8),bool);mask[2:6,2:6]=1;mask=mask.ravel()
        for k in range(10):
            yield f'digits_{k}',x[:,~mask],x[:,mask],[np.flatnonzero(a.target==j) for j in range(10) if j!=k],np.flatnonzero(a.target==k)
        a=load_wine();x=a.data
        for k in range(3):
            yield f'wine_{k}',x[:,:9],x[:,9:],[np.flatnonzero(a.target==j) for j in range(3) if j!=k],np.flatnonzero(a.target==k)
        a=load_breast_cancer();x=a.data
        for k in range(2):
            s=np.flatnonzero(a.target!=k);env=np.array_split(s[np.argsort(x[s,0])],3)
            yield f'wdbc_{k}',x[:,:26],x[:,26:],env,np.flatnonzero(a.target==k)
        a=load_diabetes();x=a.data
        for k in (False,True):
            s=np.flatnonzero((x[:,1]>0)!=k);env=np.array_split(s[np.argsort(x[s,2])],3)
            yield f'diabetes_{k}',x[:,:6],x[:,6:],env,np.flatnonzero((x[:,1]>0)==k)
        env=np.array_split(np.argsort(x[:,2],kind='stable'),3)
        for k,h in enumerate(env):
            yield f'diabetes_progress_{k}',x,a.target[:,None],[g for i,g in enumerate(env) if i!=k],h
    elif kind=='fresh':
        # Frozen directional mechanism, previously untested task definitions.
        a=load_digits();x=a.data/16.;mask=np.zeros((8,8),bool);mask[2:4,1:7]=1;mask=mask.ravel()
        for k in (0,3,6,8):
            yield f'digits_band_{k}',x[:,~mask],x[:,mask],[np.flatnonzero(a.target==j) for j in range(10) if j!=k],np.flatnonzero(a.target==k)
        a=load_diabetes();x=a.data;env=[]
        for sex in (False,True):
            ix=np.flatnonzero((x[:,1]>0)==sex)
            env.extend(np.array_split(ix[np.argsort(x[ix,0],kind='stable')],3))
        for k,h in enumerate(env):
            yield f'diabetes_age_sex_{k}',x,a.target[:,None],[g for i,g in enumerate(env) if i!=k],h
        a=load_wine();x=a.data;env=[np.flatnonzero(a.target==j) for j in range(3)]
        for k,h in enumerate(env):
            yield f'wine_mineral_{k}',x[:,[i for i in range(13) if i not in (4,12)]],x[:,[4,12]],[g for i,g in enumerate(env) if i!=k],h
    else:
        # New tasks, not new data sources: different measured outcomes/masks.
        a=load_digits();x=a.data/16.;mask=np.zeros((8,8),bool);mask[1:7,3:5]=1;mask=mask.ravel()
        for k in (1,2,4,5,7,9):
            yield f'digits_stripe_{k}',x[:,~mask],x[:,mask],[np.flatnonzero(a.target==j) for j in range(10) if j!=k],np.flatnonzero(a.target==k)
        a=load_wine();x=a.data;env=[np.flatnonzero(a.target==j) for j in range(3)]
        for k,h in enumerate(env):
            yield f'wine_alcohol_{k}',x[:,1:],x[:,:1],[g for i,g in enumerate(env) if i!=k],h
        a=load_breast_cancer();x=a.data;env=np.array_split(np.argsort(x[:,0],kind='stable'),4)
        # Measured texture/concavity, not a medical diagnosis model.
        for k,h in enumerate(env):
            cols=[1,6,11,16,21,26];use=[i for i in range(x.shape[1]) if i not in cols]
            yield f'wdbc_texture_{k}',x[:,use],x[:,cols],[g for i,g in enumerate(env) if i!=k],h

DEV={'digits_0','digits_3','wine_0','wdbc_0','diabetes_False','diabetes_progress_0'}

def trees(X,Y,T,H,seed):
    cfg=[(1,1.),(3,1.),(1,.7),(3,.7)]
    def model(a,b):return ExtraTreesRegressor(n_estimators=64,min_samples_leaf=a,max_features=b,random_state=seed,n_jobs=1)
    def fit(t,a,b):return model(a,b).fit(X[t],Y[t].ravel() if Y.shape[1]==1 else Y[t])
    e=[sum(np.sum((fit(T[t],a,b).predict(X[T[h]]).reshape(len(h),-1)-Y[T[h]])**2) for t,h in splits(len(T),seed=seed)) for a,b in cfg]
    a,b=cfg[np.argmin(e)]
    return fit(T,a,b).predict(X[H]).reshape(len(H),-1)

def run(path,kind,seed):
    rows=[]
    for name,X,Y,env,hold in panel(kind):
        if kind=='develop' and name not in DEV or kind=='confirm' and name in DEV:continue
        rng=np.random.default_rng(seed);env=[np.sort(rng.choice(g,min(96,len(g)),replace=False)) for g in env];source=np.concatenate(env)
        # Outer scaling derived only from sampled source; output units match
        # SECA.47's source-standardized joint-output NRMSE definition.
        mu=X[source].mean(0);s=np.max(np.abs(X[source]-mu),0);X=(X-mu)/np.where(s>1e-8,s,1)
        mu=Y[source].mean(0);s=Y[source].std(0);Y=(Y-mu)/np.where(s>1e-8,s,1)
        vs=np.split(np.arange(len(source)),np.cumsum(list(map(len,env)))[:-1]);ids=rng.permutation(hold)
        start=time.perf_counter();ledger=learn_gain_ledger(X[source],Y[source],vs,seed=seed);prep=time.perf_counter()-start
        old=learn_relation_atlas(X[source],Y[source],vs,seed=seed);history=learn_historical_relations(X[source],Y[source],seed=seed)
        for n in (24,48):
            n=min(n,len(ids)-12)
            if n<16 or any(r['name']==name and r['n']==n for r in rows):continue
            T,H=ids[:n],ids[n:];start=time.perf_counter();models=fit_gain_predictors(ledger,X[T],Y[T],seed=seed)
            preds=[models[k].predict(X[H]) for k in NAMES[:7]];secs=time.perf_counter()-start
            preds.extend(fit_relation_atlas(old,X[T],Y[T],mode=k,seed=seed).predict(X[H]) for k in ('richaffine','rich'))
            preds.append(propose_reference_geometry(history,X[T],Y[T],seed=seed).predict(X[H]))
            preds.append(trees(X,Y,T,H,seed))
            R=ledger.source.predict(X[H]);preds.extend(R[:,:,2*i] for i in range(3));preds.extend(models[k].predict(X[H]) for k in NAMES[-2:])
            z=Y[H];scale=max(np.sqrt(np.mean((z-z.mean(0))**2)),1e-12)
            errors=[float(np.sqrt(np.mean((p-z)**2))/scale) for p in preds]
            if not np.isfinite(errors).all():raise FloatingPointError(name)
            r=dict(name=name,n=n,test=len(H),outputs=Y.shape[1],seed=seed,source=len(source),envs=len(env),source_weights=ledger.weights.tolist(),target_weights={k:v.weights.tolist() for k,v in models.items()},source_gains=[float(2*c@ledger.weights-ledger.weights@G@ledger.weights) for c,G in ledger.per_env],prep=prep,seconds=secs,nrmse=dict(zip(NAMES,errors)))
            rows.append(r);Path(path).write_text(json.dumps(rows,indent=2,allow_nan=False));print(name,n,[round(v,4) for v in errors[:11]],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
