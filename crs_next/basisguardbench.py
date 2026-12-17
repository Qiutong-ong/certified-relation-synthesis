"""Development/confirmation on real held-out environments; no test-label tuning."""
import sys,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from statsmodels import datasets
from crs_v05.basisguard import fit_guarded_basis_transfer
from .basiscompilebench import source_bank,transfer,rmse
from .basisoptimizationbench import fresh_panel
from .invarianttabularbench import panel
from .crossfitnewbench import panel as old_new_panel


def additional():
    # Forecast two future values using six preceding observed years.
    a=datasets.sunspots.load_pandas().data.SUNACTIVITY.to_numpy();X=np.array([a[i:i+6] for i in range(len(a)-7)]);Y=np.array([a[i+6:i+8] for i in range(len(a)-7)])
    # Gap prevents source/target windows sharing observed years.
    for i,b in enumerate((120,170)):
        ids=np.arange(b);env=np.array_split(ids,3);target=np.arange(b+8,min(b+108,len(X)),2)
        yield f'sunspots_forward_{i}',X,Y,env,target


def run(path,seed):
    rng=np.random.default_rng(seed);rows=[]
    for name,X,Y,env,target in list(panel())+list(old_new_panel())+list(fresh_panel())+list(additional()):
        src=np.concatenate(env);m=X[src].mean(0);s=np.max(np.abs(X[src]-m),axis=0);X=(X-m)/np.where(s>1e-8,s,1.);ym=Y[src].mean(0);ys=Y[src].std(0);Y=(Y-ym)/np.where(ys>1e-8,ys,1.)
        ids=np.asarray(target) if 'forward' in name else rng.permutation(target);n=min(48,len(ids)-12);T,C,H=ids[:n*3//4],ids[n*3//4:n],ids[n:];v=X[H];z=Y[H];k=64 if name in ('digits_0','wdbc_0','randhie_0') else 24
        bank,models,lin,_,_=source_bank(X,Y,env,name,rng,k);full=bank.snapshot();W=sum(w for _,_,w in lin);a=sum(w*a for a,b,w in lin)/W;b=sum(w*b for a,b,w in lin)/W
        cold,ap,wa=transfer(X,Y,T,C,H,lambda x:x@a+b);_,pp,wp=transfer(X,Y,T,C,H,lambda x:full.predict(x,scope=name));g=fit_guarded_basis_transfer(full,(a,b),X[T],Y[T],X[C],Y[C],scope=name);gp=g.predict(v,scope=name)
        rec=dict(name=name,seed=seed,n=len(H),outside=int(np.sum(np.max(np.abs(v),axis=1)>=1.5)),weights=list(g.weights),rmse=[rmse(p,z) for p in (cold,ap,pp,gp)]);rows.append(rec);Path(path).write_text(json.dumps(rows,indent=2,allow_nan=False));print(rec,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1],int(sys.argv[2]))
