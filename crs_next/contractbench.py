"""Paired SECA.12/13 target fitting, independent final test, alternating timing."""
import json,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import AccuracyLawSpace
from crs_next.growthbench import datasets,metrics

def compare(space,args,T,u):
    models={}; times={False:[],True:[]}
    for rep in range(3):
        for ref in ([True,False] if rep%2==0 else [False,True]):
            t=time.perf_counter(); m=space.propose_accuracy(*args,reference=ref); p=m.model.predict(T); times[ref].append(time.perf_counter()-t); models[ref]=(m,p)
    old,op=models[True]; new,npred=models[False]
    return dict(old=metrics(old.model,T,u),new=metrics(new.model,T,u),old_seconds=float(np.median(times[True])),new_seconds=float(np.median(times[False])),same_config=old.config==new.config,max_pred_diff=float(np.max(np.abs(op-npred))),max_loss_diff=float(np.max(np.abs(old.fold_sse-new.fold_sse))) if old.fold_sse.size else 0.,old_config=old.config,new_config=new.config)

def natural(seeds):
    for name,x,ys in datasets():
        for seed in seeds:
            a,b,c,e,f,g=np.array_split(np.random.default_rng(seed).permutation(len(x)),6)
            space=AccuracyLawSpace([f'x{i}' for i in range(x.shape[1])]); t=time.perf_counter()
            prop=space.propose_growth(x[a],ys[0][a],x[b],ys[0][b]); admitted=False
            if prop.candidate is not None: admitted=space.confirm_growth(prop.candidate,x[c],ys[1][c],x[e],ys[1][e]).accepted
            if not admitted:
                base=space.propose_quotient(x[c],ys[1][c],x[e],ys[1][e]).model; space.remember(base,x[e],ys[1][e],max_error=1.)
            initial=time.perf_counter()-t
            ft,fv=np.split(f,[int(.75*len(f))]); args=x[ft],ys[2][ft],x[fv],ys[2][fv]
            yield dict(name=name,seed=seed,n_train=len(ft),d=x.shape[1],initial_seconds=initial,**compare(space,args,x[g],ys[2][g]))

def controlled(seeds):
    for d in (8,16,32):
        for seed in seeds:
            rng=np.random.default_rng(seed+d); x=rng.normal(size=(600,d)); y=x@rng.normal(size=d)*.15+1.2*x[:,0]*x[:,1]-.7*x[:,2]*x[:,3]+.6*x[:,4]**2+.3*np.abs(x[:,5]-.3)+rng.normal(size=len(x))*.25
            space=AccuracyLawSpace([f'x{i}' for i in range(d)])
            yield dict(name=f'controlled-{d}',seed=seed,n_train=240,d=d,initial_seconds=0.,**compare(space,(x[:240],y[:240],x[240:320],y[240:320]),x[320:],y[320:]))

if __name__=='__main__':
    out=Path(sys.argv[1]); rows=[]; seeds=tuple(map(int,sys.argv[3:])) or (19231,19232,19233)
    with threadpool_limits(limits=1):
        for row in (natural(seeds) if sys.argv[2]=='natural' else controlled(seeds)):
            rows.append(row); out.write_text(json.dumps(rows,indent=2,allow_nan=False)); print(row['name'],row['seed'],round(row['old_seconds']/row['new_seconds'],2),row['same_config'],row['max_pred_diff'],flush=True)
