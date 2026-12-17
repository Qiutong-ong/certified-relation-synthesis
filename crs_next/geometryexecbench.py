"""Isolated equal-output kernels on real feature rows, controlled relation banks.
The constructed laws are NOT discoveries and this is NOT a prediction-accuracy experiment.
"""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from sklearn.datasets import load_digits,load_breast_cancer,load_wine
from threadpoolctl import threadpool_limits
from crs_next.splitimagebench import tasks as photo_tasks
from crs_v05.synth import Model
from crs_v05.geometryexec import law_values,paired_parts
from .metricspace_reference28 import parts

def time_pair(fn,rng):
    out=[f() for f in fn];ts=[[],[]]
    for _ in range(11):
        for i in rng.permutation(2):
            t=time.perf_counter();fn[i]();ts[i].append(time.perf_counter()-t)
    return out,[median(t) for t in ts]

def run():
    panel=[('digits',load_digits().data),('wdbc',load_breast_cancer().data),('wine',load_wine().data)]+[(n,X) for n,X,*_ in photo_tasks() if n.endswith('cross')]
    rows=[];rng=np.random.default_rng(291)
    with threadpool_limits(limits=1):
        for name,X in panel:
            X=np.asarray(X,float);X=(X-X.mean(0))/np.maximum(X.std(0),1e-12)
            # Known shared subexpressions, intentionally control redundancy.
            for k in (2,8,24):
                terms=[('sin',('*',i, (i+1)%X.shape[1])) for i in range(min(8,X.shape[1]))]
                common=terms+[("cos",t) for t in terms]+[('exp',('*',.1,t)) for t in terms]
                laws=tuple(tuple((t,float((j+1)*(i+1)/100)) for i,t in enumerate(common))+((j%X.shape[1],.1),) for j in range(k))
                def old():return np.column_stack([Model([n for n,_ in law],np.array([w for _,w in law]),0.,np.inf).predict(X) for law in laws])
                out,t=time_pair((old,lambda:law_values(X,laws)),rng);np.testing.assert_array_equal(*out)
                rows.append(dict(kind='law_eval',name=name,n=len(X),p=X.shape[1],laws=k,unique_shared_expressions=len(common),old=t[0],new=t[1],maxdiff=float(np.max(abs(out[0]-out[1])))))
            for n in (16,64):
                x=X[:n];v=X[n:];out,t=time_pair((lambda:(parts(x,x),parts(v,x)),lambda:paired_parts(x,v)),rng)
                for a,b in zip(out[0],out[1]):
                    for c,d in zip(a,b):np.testing.assert_array_equal(c,d)
                rows.append(dict(kind='paired_parts',name=name,n=n,p=X.shape[1],queries=len(v),old=t[0],new=t[1],maxdiff=0.))
    return rows
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(),indent=2))
