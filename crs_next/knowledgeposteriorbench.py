"""Same historical observations for affine and nonlinear source information.
No test data in selection; source fit cap 48 per environment, 256 pooled.
"""
import sys,json,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05.knowledgeposterior import compile_source_information,fit_information_family,RADII
from .relationatlasbench import new_panel
from .invarianttabularbench import panel
from .crossfitnewbench import panel as old_new_panel
from .basisoptimizationbench import fresh_panel
from .basisguardbench import additional
from .basiscompilebench import rmse

def run(path,seed,kind):
    tasks=list(new_panel()) if kind=='new' else list(panel())+list(old_new_panel())+list(fresh_panel())+list(additional());rows=[]
    for name,X,Y,env,target in tasks:
        rng=np.random.default_rng(seed);src=np.concatenate(env);m=X[src].mean(0);s=np.max(np.abs(X[src]-m),axis=0);X=(X-m)/np.where(s>1e-8,s,1.);ym=Y[src].mean(0);ys=Y[src].std(0);Y=(Y-ym)/np.where(ys>1e-8,ys,1.)
        chrono='forward' in name;ids=np.asarray(target) if chrono else rng.permutation(target);r=np.random.default_rng(seed+99);S=np.concatenate([r.choice(e,min(48,len(e)),replace=False) for e in env]);G=np.concatenate([np.full(min(48,len(e)),j) for j,e in enumerate(env)]);sel=r.choice(len(S),min(256,len(S)),replace=False);S,G=S[sel],G[sel];st=time.perf_counter();a=[compile_source_information(X[S],Y[S],G,radius=rad,nonlinear=False) for rad in RADII];b=[compile_source_information(X[S],Y[S],G,radius=rad,nonlinear=True) for rad in RADII];prep=time.perf_counter()-st
        for budget in (24,48):
            n=min(budget,len(ids)-12)
            if n<16 or any(j['name']==name and j['n']==n for j in rows):continue
            T,H=ids[:n],ids[n:];res=[];cfg=[];times=[]
            for fam,mode in ((a,'cold'),(a,'prior'),(a,'full'),(b,'prior'),(b,'full')):
                st=time.perf_counter();p=fit_information_family(fam,X[T],Y[T],mode=mode,seed=seed,chronological=chrono);res.append(rmse(p.predict(X[H]),Y[H]));times.append(time.perf_counter()-st);cfg.append([p.source.radius,*p.config,p.weight])
            rec=dict(name=name,n=n,seed=seed,rows=len(H),source=len(S),prep=prep,nrmse=res,config=cfg,seconds=times);rows.append(rec);Path(path).write_text(json.dumps(rows,indent=2,allow_nan=False));print(rec,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
