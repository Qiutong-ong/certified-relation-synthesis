from crs_v05.placedkernel import propose_placed
from crs_v05.conditionedkernel import propose_conditioned
from .metricspace_reference28 import propose_metric as old_metric
from .placedkernel_reference28 import propose_placed as old_placed
from .conditionedkernel_reference28 import propose_conditioned as old_conditioned
from .positiongeometry_reference28 import propose_position as old_position
from crs_v05.positiongeometry import propose_position
"""Frozen real observation panels; independent source audits and future targets."""
import json,sys,time,copy
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import ExtraTreesRegressor
from crs_next.foldcompilebench import tasks as old_tasks

def tasks():
    from sklearn.datasets import load_digits,load_breast_cancer
    d=load_digits();x=d.data;y=d.target
    yield 'digits_48_pixels',x[:,:48],[x[:,50],x[:,53],x[:,58]],None,False
    yield 'digits_64_class',x,[(y==3).astype(float),(y==8).astype(float),(y==9).astype(float)],None,False
    yield 'digits_64_same',x,[(y==8).astype(float)]*3,None,False
    d=load_breast_cancer();x=d.data
    yield 'wdbc_28_cross',x[:,:28],[x[:,28],x[:,29],d.target.astype(float)],None,False
    yield from old_tasks()
    from sklearn.datasets import load_wine
    from statsmodels import api as sm
    d=load_wine(); x=d.data
    yield "wine_cross_chemistry", x[:,:8], [x[:,8],x[:,9],x[:,10]],None,False
    d=sm.datasets.cancer.load_pandas().data
    x=d[["population"]].to_numpy(float); y=d["cancer"].to_numpy(float)
    yield "cancer_counts",x,[y]*3,None,False
from crs_v05 import AccuracyLawSpace,solve
from crs_v05.lawspace import _LawProgram
from crs_v05.invariantspace import propose_conditional,audit_gain
from crs_v05 import propose_split,SplitLawSpace,propose_metric
from crs_v05.invariantspace import splits
from crs_v05.splitspace import use_split

def stream(name,x,ys,group,chron,seed):
    rng=np.random.default_rng(seed)
    units=np.unique(group) if group is not None else None
    if group is not None:blocks=[np.flatnonzero(np.isin(group,u)) for u in np.array_split(rng.permutation(units),4)]
    elif chron:blocks=np.array_split(np.arange(len(x)),4)
    else:blocks=np.array_split(rng.permutation(len(x)),4)
    def partition(block,fracs):
        if group is not None:
            u=np.unique(group[block]);return [block[np.isin(group[block],q)] for q in np.split(u,[int(f*len(u)) for f in fracs])]
        return np.split(block,[int(f*len(block)) for f in fracs])
    space=SplitLawSpace([str(i) for i in range(x.shape[1])]);sources=[];t=time.perf_counter()
    for i,block in enumerate(blocks[:2]):
        cap=180 if x.shape[1]>=28 else 360
        if group is None and len(block)>cap:block=block[np.linspace(0,len(block)-1,cap,dtype=int)]
        a,b,c,d=partition(block,[.5,.65,.8]);own=SplitLawSpace(space.columns)
        if min(len(a),len(b),len(c),len(d))<3 or len(a)<8 or ys[i][c].std()<1e-12:continue
        if x.shape[1]>32:
            z=x[a]-x[a].mean(0);r=ys[i][a]-ys[i][a].mean();score=np.abs(z.T@r)/np.maximum(np.linalg.norm(z,axis=0),1e-12)
            ports=tuple(map(int,np.sort(np.argsort(-score,kind='stable')[:24])))
        else:ports=tuple(range(x.shape[1]))
        m=solve(x[a][:,ports],ys[i][a],x[b][:,ports],ys[i][b],mode='stable');ok=own.remember_ports(m,ports,x[c],ys[i][c],max_error=1.)
        if ok:space.remember_ports(m,ports,x[c],ys[i][c],max_error=1.)
        sources.append((i,a,b,d,own))
    prep=time.perf_counter()-t;rows=[];e=[];evidence=0.;audit=0.
    for k,block in enumerate(blocks[2:]):
        for labels in (16,32,64):
            if group is not None:
                u=np.unique(group[block]);n=labels//4;a=block[np.isin(group[block],u[:n])];c=block[np.isin(group[block],u[n:])]
            else:a,c=block[:labels],block[labels:]
            if len(a)<8 or len(c)<8 or ys[2][c].std()<1e-12:continue
            X,y,T,z=x[a],ys[2][a],x[c],ys[2][c];kw=dict(groups=group[a] if group is not None else None,chronological=chron)
            methods={'metric':(old_metric,propose_metric),'placed':(old_placed,propose_placed),'conditioned':(old_conditioned,propose_conditioned),'position':(old_position,propose_position)}
            fn={q+str(i): (lambda f=f:f(space,X,y,**kw)) for q,pair in methods.items() for i,f in enumerate(pair)}
            times={q:[] for q in fn};out={};preds={}
            for rep in range(3):
                for q in rng.permutation(list(fn)):
                    t=time.perf_counter();o=fn[q]();p=getattr(o,'model',o).predict(T);times[q].append(time.perf_counter()-t)
                    preds[q]=p;err=float(np.sqrt(np.mean((p-z)**2))/z.std());out[q]=dict(nrmse=err if np.isfinite(err) else None,route=getattr(o,'route','tree'),weight=getattr(o,'weight',None),config=[float(v) if np.isfinite(v) else None for v in getattr(o,'config',())])
            for q in fn:out[q]['seconds']=median(times[q])
            diffs={}
            for q in methods:
                a0,a1=q+'0',q+'1';diffs[q]=float(np.max(np.abs(preds[a0]-preds[a1])))
                np.testing.assert_array_equal(preds[a0],preds[a1]);assert all(out[a0][k]==out[a1][k] for k in ('route','weight','config'))
            rows.append(dict(name=name,seed=seed,task=k,labels=labels,n_train=len(X),n_test=len(T),p=X.shape[1],maxdiff=diffs,**out))
    return dict(name=name,seed=seed,grouped=group is not None,chronological=chron,source_laws=len(space.laws),source_audit=e,evidence=evidence,prep_seconds=prep,audit_seconds=audit,rows=rows)


if __name__=='__main__':
    from crs_next.splitimagebench import tasks as photo_tasks
    p=Path(sys.argv[1]);r=json.loads(p.read_text()) if p.exists() else [];done={(v['name'],v['seed']) for v in r}
    panel=list(photo_tasks())+list(tasks())
    with threadpool_limits(limits=1):
        for name,x,ys,g,c in panel:
            for seed in map(int,sys.argv[2:]):
                if (name,seed) in done or (c and seed!=int(sys.argv[2])):continue
                o=stream(name,x,ys,g,c,seed);r.append(o);p.write_text(json.dumps(r,indent=2,allow_nan=False));rr=o['rows'];print(name,seed,len(rr),o['source_laws'],[(q,round(np.mean([a[q]['nrmse'] for a in rr]),5),round(sum(a[q]['seconds'] for a in rr),4)) for q in ('metric0','metric1','placed0','placed1','conditioned0','conditioned1','position0','position1')] if rr else [],flush=True)
