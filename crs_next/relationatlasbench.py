"""Matched label budget, held-out environment prediction. Source atlas uses
exactly the same source fits as guarded basis transfer. Confirmation seeds
are specified before running. Repeated settings are not independent units.
"""
import sys,json,time
from pathlib import Path
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import ExtraTreesRegressor
from statsmodels import datasets
from threadpoolctl import threadpool_limits
from crs_v05.relationatlas import build_relation_atlas,fit_relation_atlas,learn_relation_atlas
from crs_v05.basisguard import fit_guarded_basis_transfer
from crs_v05.referencegeometry import propose_reference_geometry
from crs_v05.multirelation import HistoricalRelations
from crs_v05.invariantspace import splits
from .basiscompilebench import source_bank,rmse,transfer
from .basisguardbench import additional
from .invarianttabularbench import panel
from .crossfitnewbench import panel as old_new_panel
from .basisoptimizationbench import fresh_panel


def new_panel():
    # Actual supervised disease-progression outcome, rather than feature reconstruction.
    a=load_diabetes();X=a.data;Y=a.target[:,None];groups=np.array_split(np.argsort(X[:,2],kind='stable'),3)
    for k,t in enumerate(groups):yield f'diabetes_progress_{k}',X,Y,[g for i,g in enumerate(groups) if i!=k],t
    # Historical survey, predict self-reported political ideology from other survey items.
    # No vote or party variable used as a predictor.
    a=datasets.anes96.load_pandas().data;X=a[['logpopul','TVnews','age','educ','income','ClinLR','DoleLR']].to_numpy();Y=a[['selfLR']].to_numpy();groups=np.array_split(np.argsort(X[:,2],kind='stable'),4)
    for k,t in enumerate(groups):yield f'anes_ideology_{k}',X,Y,[g for i,g in enumerate(groups) if i!=k],t


def trees(X,Y,T,H,seed,chrono):
    yy=Y[T];x=X[T];errs=[];cfg=[(1,1.),(3,1.),(1,.7),(3,.7)]
    def model(a,b):return ExtraTreesRegressor(n_estimators=64,min_samples_leaf=a,max_features=b,random_state=seed,n_jobs=1)
    for a,b in cfg:
        error=0.
        for t,h in splits(len(T),seed=seed,chronological=chrono):
            p=model(a,b).fit(x[t],yy[t].ravel() if yy.shape[1]==1 else yy[t]).predict(x[h]).reshape(len(h),-1);error+=np.sum((p-yy[h])**2)
        errs.append(error)
    a,b=cfg[np.argmin(errs)];return model(a,b).fit(x,yy.ravel() if yy.shape[1]==1 else yy).predict(X[H]).reshape(len(H),-1)


def run(path,seeds,panel_name):
    tasks=list(new_panel()) if panel_name=='new' else list(panel())+list(old_new_panel())+list(fresh_panel())+list(additional());rows=[]
    for seed in seeds:
        for name,X,Y,env,target in tasks:
            rng=np.random.default_rng(seed);src=np.concatenate(env);m=X[src].mean(0);s=np.max(np.abs(X[src]-m),axis=0);X=(X-m)/np.where(s>1e-8,s,1.);ym=Y[src].mean(0);ys=Y[src].std(0);Y=(Y-ym)/np.where(ys>1e-8,ys,1.)
            chrono='forward' in name;ids=np.asarray(target) if chrono else rng.permutation(target);k=64 if name in ('digits_0','wdbc_0','randhie_0') else 24
            st=time.perf_counter();bank,models,lin,*_=source_bank(X,Y,env,name,rng,k);full=bank.snapshot();W=sum(w for _,_,w in lin);a=sum(w*a for a,b,w in lin)/W;b=sum(w*b for a,b,w in lin)/W
            probes=np.vstack([X[rng.choice(e,min(64,len(e)),replace=False)] for e in env]);atlas=build_relation_atlas(models,lin,np.arange(k)%len(env),probes);prep=time.perf_counter()-st
            hist=HistoricalRelations(np.zeros(X.shape[1]),np.ones(X.shape[1]),a,b)
            st=time.perf_counter();rich=learn_relation_atlas(X,Y,env,seed=seed,chronological=chrono);richprep=time.perf_counter()-st
            for n in (24,48):
                n=min(n,len(ids)-12)
                if n<16 or any(r['name']==name and r['seed']==seed and r['n']==n for r in rows):continue
                T,H=ids[:n],ids[n:];F,C=T[:n*3//4],T[n*3//4:];v=X[H];z=Y[H];pred=[];elapsed=[];cfg=[]
                for mode in ('cold','affine','mean','atlas'):
                    st=time.perf_counter();p=fit_relation_atlas(atlas,X[T],Y[T],mode=mode,seed=seed,chronological=chrono);pred.append(p.predict(v));elapsed.append(time.perf_counter()-st);cfg.append([list(p.config),p.weight])
                st=time.perf_counter();guard=fit_guarded_basis_transfer(full,(a,b),X[F],Y[F],X[C],Y[C],scope=name);pred.append(guard.predict(v,scope=name));elapsed.append(time.perf_counter()-st)
                st=time.perf_counter();pred.append(trees(X,Y,T,H,seed,chrono));elapsed.append(time.perf_counter()-st)
                # Original dev27 affine reference model; temporal tasks omitted since it has random CV.
                st=time.perf_counter();pred.append(propose_reference_geometry(hist,X[T],Y[T],seed=seed).predict(v) if not chrono else None);elapsed.append(time.perf_counter()-st)
                for mode in ('richaffine','richprior','rich'):
                    st=time.perf_counter();p=fit_relation_atlas(rich,X[T],Y[T],mode=mode,seed=seed,chronological=chrono);pred.append(p.predict(v));elapsed.append(time.perf_counter()-st);cfg.append([list(p.config),p.weight])
                rec=dict(name=name,seed=seed,n=n,rows=len(H),outputs=Y.shape[1],prep=prep,richprep=richprep,config=cfg,nrmse=[rmse(p,z) if p is not None else None for p in pred],seconds=elapsed)
                rows.append(rec);Path(path).write_text(json.dumps(rows,indent=2,allow_nan=False));print(name,seed,n,[round(x,4) if x is not None else None for x in rec['nrmse']],cfg[-1],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1],list(map(int,sys.argv[3:])),sys.argv[2])
