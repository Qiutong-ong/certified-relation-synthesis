"""SECA.30: real target replay and controlled anchor kernel benchmarks."""
import json,sys,time
from pathlib import Path
from statistics import median
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.datasets import load_digits,load_breast_cancer,load_wine,load_diabetes
from crs_v05 import solve,invariantspace as inv,foldcompile as fc,splitspace as ss,compactjoint as cj
from crs_v05.metricspace import propose_metric
from crs_next import foldcompile_reference29 as fc0,splitspace_reference29 as ss0,compactjoint_reference29 as cj0
from crs_next.splitimagebench import tasks as photos

def panel():
    d=load_digits();x=d.data;yield 'digits',x[:,:48],[x[:,50],x[:,53],x[:,58]]
    d=load_breast_cancer();x=d.data;yield 'wdbc',x[:,:28],[x[:,28],x[:,29],d.target.astype(float)]
    d=load_wine();x=d.data;yield 'wine',x[:,:8],[x[:,8],x[:,9],x[:,10]]
    d=load_diabetes();yield 'diabetes',d.data,[d.target]*3
    for name,x,ys,_,_ in photos():
        if name.endswith('_cross'):yield name,x,ys

def timed(fn0,fn1,rng,reps=7):
    ts=[[],[]];out=[None,None]
    for _ in range(reps):
        for j in rng.permutation(2):
            t=time.perf_counter();out[j]=(fn0,fn1)[j]();ts[j].append(time.perf_counter()-t)
    return out,[median(x) for x in ts]

def stream(name,x,ys,seed):
    rng=np.random.default_rng(seed);a,b,c,d=np.array_split(rng.permutation(len(x)),4);space=ss.SplitLawSpace([str(i) for i in range(x.shape[1])]);start=time.perf_counter()
    for i,block in enumerate((a,b)):
        tr,va,te=np.array_split(block[:120],3)
        if len(tr)<8 or ys[i][te].std()==0:continue
        zz=x[tr]-x[tr].mean(0);r=ys[i][tr]-ys[i][tr].mean();score=np.abs(zz.T@r)/np.maximum(np.linalg.norm(zz,axis=0),1e-12)
        ports=tuple(map(int,np.sort(np.argsort(-score,kind='stable')[:min(12,x.shape[1])])))
        model=solve(x[tr][:,ports],ys[i][tr],x[va][:,ports],ys[i][va],mode='stable');space.remember_ports(model,ports,x[te],ys[i][te],max_error=1.)
    prep=time.perf_counter()-start;rows=[]
    for block in (c,d):
        for n in (16,32,64,128):
            tr,te=block[:n],block[n:]
            if len(tr)!=n or len(te)<8 or ys[2][te].std()==0:continue
            X,y,T,z=x[tr],ys[2][tr],x[te],ys[2][te]
            for label,fn in [('anchor',lambda:inv.propose_conditional(space,X,y,observation_split=True)),('metric',lambda:propose_metric(space,X,y))]:
                ts=[[],[]];outs=[None,None]
                for rep in range(5):
                    for j in rng.permutation(2):
                        with ExitStack() as stack:
                            if j==0:
                                for m,k,v in [(inv,'_paths',cj0._paths),(fc,'compiled_predictions',fc0.compiled_predictions),(ss,'split_paths',ss0.split_paths)]:stack.enter_context(patch.object(m,k,v))
                            t=time.perf_counter();o=fn();p=o.model.predict(T);ts[j].append(time.perf_counter()-t);outs[j]=(o,p)
                (o,p),(q,v)=outs;np.testing.assert_allclose(p,v,atol=1e-10,rtol=1e-10);assert (o.route,o.config,o.weight)==(q.route,q.config,q.weight)
                assert np.isfinite(p).all()
                rows.append(dict(dataset=name,seed=seed,labels=n,dimension=x.shape[1],laws=len(space.laws),method=label,old=median(ts[0]),new=median(ts[1]),maxdiff=float(np.max(np.abs(p-v))),nrmse=float(np.sqrt(np.mean((v-z)**2))/z.std()),route=q.route))
    return dict(name=name,seed=seed,prep=prep,rows=rows)

def stress():
    rng=np.random.default_rng(90831);rows=[]
    for n,p,k in [(32,32,2),(64,32,12),(128,64,16),(128,64,32),(256,64,32),(512,64,32),(256,128,32)]:
        for seed in range(3):
            B=rng.normal(size=(n,p));A=rng.normal(size=(n,k));y=rng.normal(size=n);folds=np.array_split(rng.permutation(n),4)
            for method,old,new,args in [('fold',fc0.compiled_predictions,fc.compiled_predictions,(B,A,y,folds,cj.CONFIGS)),('raw_refit',cj0._paths,cj._paths,(B,A,y,B[:0],A[:0],((.1,np.inf),))),('dual_refit',lambda *a:ss0.split_paths(*a,coefficients=True),lambda *a:ss.split_paths(*a,coefficients=True),(B,A,y,B[:0],A[:0],((.1,np.inf),(1.,.01))))]:
                (x,z),t=timed(lambda:old(*args),lambda:new(*args),rng,11)
                if isinstance(x,dict):
                    for c in x:
                        for u,v in zip(x[c],z[c]):np.testing.assert_allclose(u,v,atol=1e-10,rtol=1e-10)
                else:np.testing.assert_array_equal(x,z)
                diff=max(float(np.max(np.abs(u-v),initial=0.)) for c in x for u,v in zip(x[c],z[c])) if isinstance(x,dict) else float(np.max(np.abs(x-z)))
                rows.append(dict(method=method,n=n,p=p,k=k,seed=seed,old=t[0],new=t[1],maxdiff=diff))
    return rows

if __name__=='__main__':
    p=Path(sys.argv[1]);out=json.loads(p.read_text()) if p.exists() else {'real':[],'stress':[]}
    with threadpool_limits(limits=1):
        if 'stress' in sys.argv:out['stress']=stress();p.write_text(json.dumps(out,indent=2,allow_nan=False))
        else:
            done={(o['name'],o['seed']) for o in out['real']}
            for name,x,ys in panel():
                for seed in (2301,2302):
                    if (name,seed) in done:continue
                    o=stream(name,x,ys,seed);out['real'].append(o);p.write_text(json.dumps(out,indent=2,allow_nan=False));print(name,seed,len(o['rows']),flush=True)
