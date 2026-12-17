"""SECA.27 real partial observation recovery; four disjoint splits."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from sklearn.datasets import load_digits,load_wine,load_breast_cancer,load_diabetes,load_sample_images
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits
from crs_v05.observationquotient import compile_observations, learned_relation_geometry, reference_weights

def datasets():
    d=load_digits(); yield 'digits',d.data,np.array([27,28,35,36,43,44])
    d=load_wine(); yield 'wine',d.data,np.array([9,10,11,12])
    d=load_breast_cancer(); yield 'wdbc',np.column_stack([d.data,d.target]),np.array([20,21,22,30])
    d=load_diabetes(); yield 'diabetes',np.column_stack([d.data,d.target]),np.array([10])
    for i,img in enumerate(load_sample_images().images):
        s=16; a=np.asarray(img,float).mean(2)/255
        x=np.stack([a[r:r+s,c:c+s].ravel() for r in range(0,a.shape[0]-s+1,s) for c in range(0,a.shape[1]-s+1,s)])
        yield f'photo{i}',x,np.array([r*s+c for r in range(6,10) for c in range(6,10)])

def run(name,x,T,seed):
    rng=np.random.default_rng(seed); n,p=x.shape; ids=rng.permutation(n)
    a,b,c,d=np.split(ids,[int(.45*n),int(.60*n),int(.80*n)])
    mu=x[a].mean(0); sd=x[a].std(0); sd=np.where(sd>1e-10,sd,1.)
    z=(x-mu)/sd; pool=np.setdiff1d(np.arange(p),T)
    budgets=tuple(sorted(set(min(len(pool),v) for v in (2,4,8,16,32)))); m=budgets[-1]
    C=z[a].T@z[a]/len(a); eye=np.eye(p)
    start=time.perf_counter(); lw=LedoitWolf().fit(z[a]).covariance_+.00001*eye; baseprep=time.perf_counter()-start
    start=time.perf_counter(); R=learned_relation_geometry(z[a]); geoms={'lw':lw,'emp01':.99*C+.01*eye,'emp10':.9*C+.1*eye,'rel25':.75*C+.25*R+.01*eye,'rel75':.25*C+.75*R+.01*eye}
    plans={k:compile_observations(g,T,m) for k,g in geoms.items()}; prep=time.perf_counter()-start+baseprep
    def predict(plan,ix):return plan.predict(z[ix][:,plan.order],budgets)
    def mse(plan,ix):return np.mean((predict(plan,ix)-z[ix][:,None,T])**2)
    chosen=min(plans,key=lambda k:mse(plans[k],b)); plan=plans[chosen]; geom=geoms[chosen]
    cold=min(('lw','emp01','emp10'),key=lambda k:mse(plans[k],b)); coldplan=plans[cold]
    randomplan=compile_observations(geom,T,m,order=rng.choice(pool,m,replace=False))
    static=pool[np.argsort(-np.sum(geom[np.ix_(T,pool)]**2,axis=0)/np.diag(geom)[pool],kind='stable')[:m]]
    staticplan=compile_observations(geom,T,m,order=static)
    models={'crs':plan,'empirical_tuned':coldplan,'lw_greedy':plans['lw'],'static':staticplan,'random':randomplan}
    rows={}
    for k,path in models.items():
        pred=predict(path,d); truth=z[d][:,None,T]; err=(pred-truth)**2
        q=path.calibrate(z[c][:,path.order],z[c][:,T],budgets)
        half=q*np.sqrt(path.variance[list(budgets)]); coverage=np.all(np.abs(pred-truth)<=half,axis=(1,2))
        rows[k]={'rmse':np.sqrt(err.mean((0,2))).tolist(),'joint_coverage':float(coverage.mean()),'half_width':float(half.mean()),'q':q,'order':path.order.tolist()}
    ref=reference_weights(geom,T,plan.order,budgets); O=z[d][:,plan.order]
    yp=plan.predict(O,budgets); yr=np.stack([O[:,:k]@w for k,w in zip(budgets,ref)],axis=1)
    return dict(name=name,seed=seed,n=n,p=p,targets=len(T),budgets=budgets,split_counts=list(map(len,(a,b,c,d))),chosen=chosen,cold=cold,models=rows,prep_seconds=prep,lw_prep_seconds=baseprep,maxdiff=float(np.max(np.abs(yp-yr))))

def timing():
    rng=np.random.default_rng(96073); out=[]
    _,x,T=list(datasets())[-1]; z=(x-x[:len(x)//2].mean(0))/np.maximum(x[:len(x)//2].std(0),1e-9); C=z[:len(z)//2].T@z[:len(z)//2]/(len(z)//2)+.05*np.eye(z.shape[1]); T=np.arange(96,128)
    for m in (32,64,128):
        order=rng.choice(np.setdiff1d(np.arange(len(C)),T),m,False); budgets=tuple(range(1,m+1)); O=z[len(z)//2:][:,order]
        def compiled():return compile_observations(C,T,m,order=order)
        def reference():return reference_weights(C,T,order,budgets)
        plan=compiled(); ref=reference()
        def fast():return plan.predict(O,budgets)
        def slow():return np.stack([O[:,:j]@w for j,w in zip(budgets,ref)],1)
        funcs={'compile':compiled,'ref_compile':reference,'predict':fast,'ref_predict':slow}; ts={k:[] for k in funcs}
        for _ in range(5):
            for k in rng.permutation(list(funcs)):
                t=time.perf_counter(); funcs[k]();ts[k].append(time.perf_counter()-t)
        out.append(dict(budget=m,rows=len(O),targets=len(T),times={k:median(v) for k,v in ts.items()},maxdiff=float(np.max(np.abs(fast()-slow())))))
    return out

if __name__=='__main__':
    path=Path(sys.argv[1]); rows=[]
    with threadpool_limits(limits=1):
        for name,x,T in datasets():
            for seed in (51021,51077,51133):
                r=run(name,x,T,seed);rows.append(r); print(name,seed,r['chosen'],r['models']['crs']['rmse'],flush=True)
        result={'rows':rows,'timing':timing()}
    path.write_text(json.dumps(result,indent=2,allow_nan=False))
