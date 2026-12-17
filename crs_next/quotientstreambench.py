"""Multiple disjoint source tasks followed by disjoint target tasks, same source
models in both stores. Includes admission/compilation and source discovery costs.
The target phase freezes memory, isolating reuse from online model quality.
"""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.datasets import load_digits,load_breast_cancer
import statsmodels.api as sm
from crs_v05 import solve,LawSpace,RelationSpace,QuotientLawSpace
from crs_v05.continual import _fit

def datasets():
    for name in ('fair','randhie'):
        d=getattr(sm.datasets,name).load_pandas(); x=np.asarray(d.exog,float); y=np.asarray(d.endog,float)
        yield name,x,[y]*8
    x=load_digits().data; ids=[9,10,11,12,17,18,19,20,25,26,27,28,33,34,35,36]
    yield 'digits',x[:,ids],[x[:,i] for i in [13,37,43,13,21,37,45,44]]
    x=load_breast_cancer().data; ids=[0,1,2,3,4,5,6,7,8,9]
    yield 'wdbc_measurements',x[:,ids],[x[:,i] for i in [20,21,24,20,25,21,26,24]]

def main(out):
    rows=[]
    with threadpool_limits(limits=1):
        for name,x,ys in datasets():
            for seed in (8831,8832,8833):
                rng=np.random.default_rng(seed); blocks=np.array_split(rng.permutation(len(x)),8)
                old=RelationSpace([f'x{i}' for i in range(x.shape[1])]); new=LawSpace(old.columns); res=QuotientLawSpace(old.columns)
                src_time=old_admit=new_admit=res_admit=0.; source=[]
                for i in range(3):
                    y=ys[i]; a,b,c=np.split(blocks[i],[int(.6*len(blocks[i])),int(.8*len(blocks[i]))]); t=time.perf_counter(); m=solve(x[a],y[a],x[b],y[b],mode='stable'); src_time+=time.perf_counter()-t
                    t=time.perf_counter(); ok=old.remember(m,x[c],y[c],max_error=1.); old_admit+=time.perf_counter()-t
                    t=time.perf_counter(); ok2=new.remember(m,x[c],y[c],max_error=1.); new_admit+=time.perf_counter()-t
                    t=time.perf_counter(); ok3=res.remember(m,x[c],y[c],max_error=1.); res_admit+=time.perf_counter()-t
                    assert ok==ok2==ok3 and old.nodes==new.nodes==res.nodes
                    source.append(bool(ok))
                t=time.perf_counter(); res.prepare(); res_admit+=time.perf_counter()-t
                row=dict(name=name,seed=seed,source_seconds=src_time,old_admission=old_admit,new_admission=new_admit,res_admission=res_admit,accepted=source,operands=len(old.nodes),laws=len(new.laws),targets=[])
                for i in range(3,8):
                    y=ys[i]; a,b,c=np.split(blocks[i],[int(.5*len(blocks[i])),int(.75*len(blocks[i]))])
                    if y[c].std()<=1e-12: continue
                    def raw(): return _fit(list(range(x.shape[1])),x[a],y[a]),None
                    def cold(): return solve(x[a],y[a],x[b],y[b],mode='stable'),None
                    def oldrun():
                        r=old.propose_innovation(x[a],y[a],x[b],y[b]);return r.model,r
                    def newrun():
                        r=new.propose_law(x[a],y[a],x[b],y[b]);return r.model,r
                    def residualrun():
                        r=res.propose_quotient(x[a],y[a],x[b],y[b]);return r.model,r
                    methods={'cold':cold,'raw':raw,'seca8':oldrun,'law':newrun,'quotient':residualrun}; rec=dict(task=i,same_target=any(ys[j] is ys[i] or np.shares_memory(ys[j],ys[i]) for j in range(3)),outcomes={})
                    for rep in range(3):
                        for k in rng.permutation(list(methods)):
                            t=time.perf_counter(); m,r=methods[k](); p=m.predict(x[c]); sec=time.perf_counter()-t
                            rec['outcomes'].setdefault(k,dict(nrmse=float(np.sqrt(np.mean((p-y[c])**2))/y[c].std()),route=getattr(r,'route',None),times=[]))['times'].append(sec)
                    for q in rec['outcomes'].values(): q['seconds']=median(q['times'])
                    row['targets'].append(rec)
                rows.append(row); Path(out).write_text(json.dumps(rows,indent=2,allow_nan=False));print(name,seed,source,len(old.nodes),len(new.laws),[(k,round(np.mean([t['outcomes'][k]['nrmse'] for t in row['targets']]),4),round(sum(t['outcomes'][k]['seconds'] for t in row['targets']),4)) for k in methods],flush=True)
if __name__=='__main__': main(*sys.argv[1:])
