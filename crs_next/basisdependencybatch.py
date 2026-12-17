"""Large query batches of real held-out rows, repeated for workload scaling.
Not additional independent observations. Compare already compiled dev36 path.
"""
import sys,time,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import learn_dependency_basis
from .invarianttabularbench import panel
from .basiscompilebench import source_bank

def run(path):
    rows=[]
    for name,X,Y,env,target in panel():
        if name not in ('wdbc_0','wdbc_1'):continue
        src=np.concatenate(env);m=X[src].mean(0);s=np.max(np.abs(X[src]-m),axis=0);X=(X-m)/np.where(s>1e-8,s,1.);Y=(Y-Y[src].mean(0))/np.where(Y[src].std(0)>1e-8,Y[src].std(0),1.)
        bank,*_=source_bank(X,Y,env,name,np.random.default_rng(4561),128);f=bank.snapshot();R=[1.5]*X.shape[1];old=bank.snapshot(radius=R,tolerance=.25);plans=[];plan_time=[]
        for frac in (0.,.5):
            t=time.perf_counter();plans.append(learn_dependency_basis(bank,X[src],radius=R,tolerance=.25,prune_fraction=frac));plan_time.append(time.perf_counter()-t)
        rng=np.random.default_rng(42);g=[int(s.guard(X[target],scope=name)[0].sum()) for s in plans];terms=[len(s.terms) for s in [f,old]+[p.reduced for p in plans]]
        for mult in (1,8,32,64):
            v=np.tile(X[target],(mult,1));fns=[lambda:f.predict(v,scope=name),lambda:old.predict_with_fallback(v,scope=name,full=f)]+[lambda p=p:p.predict(v,scope=name) for p in plans];ts=[[] for _ in fns];pred=[fn() for fn in fns]
            err=[float(np.max(np.abs(p-pred[0]))) for p in pred];assert max(err)<=.25+1e-10
            # Fixed, independently declared block sizes for all four methods.
            # Chunking keeps the dense feature matrix smaller, and is a strong baseline.
            def chunked(fn,block):return np.concatenate([fn(v[i:i+block]) for i in range(0,len(v),block)])
            query=[lambda x:f.predict(x,scope=name),lambda x:old.predict_with_fallback(x,scope=name,full=f)]+[lambda x,p=p:p.predict(x,scope=name) for p in plans]
            blocks=(512,2048);cfns=[lambda fn=fn,block=block:chunked(fn,block) for fn in query for block in blocks];cts=[[] for _ in cfns]
            for i,fn in enumerate(cfns):np.testing.assert_allclose(fn(),pred[i//len(blocks)],rtol=1e-11,atol=1e-11)
            for _ in range(7):
                for i in rng.permutation(len(fns)):
                    t=time.perf_counter();fns[i]();ts[i].append(time.perf_counter()-t)
            for _ in range(5):
                for i in rng.permutation(len(cfns)):
                    t=time.perf_counter();cfns[i]();cts[i].append(time.perf_counter()-t)
            rec=dict(name=name,n=len(v),unique_rows=len(target),mult=mult,terms=terms,accepted=g,plan_seconds=plan_time,seconds=[float(np.median(t)) for t in ts],maxdiff=err,chunk_blocks=blocks,chunk_seconds=np.median(cts,axis=1).reshape(len(fns),len(blocks)).tolist());rows.append(rec);Path(path).write_text(json.dumps(rows,indent=2));print(rec,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1])
