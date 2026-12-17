"""A strong simple source-only comparator on the same frozen streams.

Recalibrate all independently assessed source directions jointly with ridge;
choose its penalty by target-only CV. No raw features unless the source library
is empty. Reconstruct streams using the same split and source-training rules.
"""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import AbstractRelationSpace,AccuracyLawSpace,solve,Model
from crs_v05.compactjoint import propose_compact_joint
from crs_v05.lawspace import _design
from crs_next.jointcompilebench import panels

def fit(A,y,V,lam):
    mu=A.mean(0);sd=np.maximum(A.std(0),1e-12);z=(A-mu)/sd; w=np.linalg.solve(z.T@z+len(y)*lam*np.eye(A.shape[1]),z.T@(y-y.mean()))/sd
    return w,float(y.mean()-mu@w)

def source_only(space,X,y,V,v,T):
    A,AV,laws,_=_design(space,X,V)
    if not laws: return propose_compact_joint(space,X,y,V,v,use_history=False).model.predict(T),'raw'
    folds=np.array_split(np.random.default_rng(431).permutation(len(y)),4);pen=(.001,.01,.1,1.,10.);loss=np.zeros(len(pen))
    for h in folds:
        tr=np.ones(len(y),bool);tr[h]=False
        for j,l in enumerate(pen):
            w,b=fit(A[tr],y[tr],A[h],l);loss[j]+=np.sum((A[h]@w+b-y[h])**2)
    w,b=fit(A,y,AV,pen[int(np.argmin(loss))]); ns=[]; cs=[]
    for law,weight in zip(laws,w):
        for node,q in law: ns.append(node);cs.append(float(weight*q))
    return Model(ns,np.asarray(cs),b,np.inf).predict(T),'source_only'

def run():
    rows=[]
    for name,x,ys in panels():
        if name=='engel':continue
        for seed in (82411,82412,82413):
            rng=np.random.default_rng(seed);idx=rng.permutation(len(x));src=idx[:len(x)//2];rest=idx[len(src):];space=AccuracyLawSpace([str(i) for i in range(x.shape[1])])
            for block,i in zip(np.array_split(src,2),range(2)):
                a,b,c=np.split(block,[int(.6*len(block)),int(.8*len(block))]);m=solve(x[a],ys[i][a],x[b],ys[i][b],mode='stable');space.remember(m,x[c],ys[i][c],max_error=1.)
            for j,block in enumerate(np.array_split(rest,4)):
                n=min(32,len(block)//2);a,b,c=np.split(block,[n,n+max(3,(len(block)-n)//4)])
                if len(a)<16 or len(c)<8 or np.std(ys[2][c])<=1e-12:continue
                args=x[a],ys[2][a],x[b],ys[2][b],x[c];ts=[]
                for _ in range(3):
                    t=time.perf_counter();p,route=source_only(space,*args);ts.append(time.perf_counter()-t)
                u=ys[2][c]; rows.append(dict(name=name,seed=seed,task=j,nrmse=float(np.sqrt(np.mean((p-u)**2))/np.std(u)),seconds=median(ts),route=route))
    return rows
if __name__=='__main__':
    with threadpool_limits(limits=1): r=run()
    Path(sys.argv[1]).write_text(json.dumps(r,indent=2,allow_nan=False));print(len(r),np.mean([x['nrmse'] for x in r]),sum(x['seconds'] for x in r))
