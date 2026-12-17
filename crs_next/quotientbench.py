"""Controlled redundant-law stress test on real covariates.

Source and target labels are constructed from reusable expressions; this is
not a benchmark of naturally occurring target relations.
"""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from sklearn.datasets import load_digits, load_breast_cancer
from crs_v05 import LawSpace,QuotientLawSpace,Model
from crs_v05.synth import value
from threadpoolctl import threadpool_limits


def main(out):
    records=[]
    with threadpool_limits(limits=1):
        for dataset,X in [('digits',load_digits().data[:,[9,10,11,12,17,18,19,20,25,26,27,28,33,34,35,36]]),('wdbc',load_breast_cancer().data[:,:16])]:
            # Normalize from a fixed independent calibration block.
            for seed in (9911,9912,9913):
                rng=np.random.default_rng(seed); X=X[rng.permutation(len(X))]; cal,assess,tr,val,te=np.array_split(X,5)
                mean=cal.mean(0); sd=np.maximum(cal.std(0),1e-9)
                assess,tr,val,te=[(z-mean)/sd for z in (assess,tr,val,te)]
                d=X.shape[1]; nodes=[('sin',i) for i in range(d)]+[('*',i,j) for i in range(d) for j in range(i+1,d)][:48]
                for k in (8,16,32):
                    old=LawSpace([f'x{i}' for i in range(d)],capacity=128,law_capacity=k); new=QuotientLawSpace(old.columns,capacity=128,law_capacity=k)
                    # Four independent sparse coefficient directions. Integer
                    # combinations and powers-of-two scaling keep dependency.
                    basis=np.zeros((len(nodes),4))
                    for j in range(4): basis[j::4,j]=rng.choice([-1.,1.],size=len(basis[j::4,j]))
                    D=lambda z: np.column_stack([value(n,z) for n in nodes])
                    A=D(assess); ts=[0.,0.]
                    for i in range(k):
                        c=rng.integers(-7,8,size=4).astype(float); c[i%4]=8.; w=basis@c
                        m=Model(nodes,w,0.,0.); y=m.predict(assess)
                        for j,s in enumerate((old,new)):
                            t=time.perf_counter(); assert s.remember(m,assess,y,max_error=1e-10); ts[j]+=time.perf_counter()-t
                    t=time.perf_counter(); rank=new.prepare(); ts[1]+=time.perf_counter()-t
                    assert rank==4
                    # Target remains in learned span.
                    target=rng.normal(size=4); yy=[D(z)@basis@target for z in (tr,val,te)]
                    times=[[],[]]; preds=[]; losses=[]; routes=[]; dims=[]
                    for rep in range(9):
                        for j in rng.permutation(2):
                            s=(old,new)[j]; t=time.perf_counter()
                            r=(s.propose_law if j==0 else s.propose_quotient)(tr,yy[0],val,yy[1]); p=r.model.predict(te); times[j].append(time.perf_counter()-t)
                            if rep==0:
                                preds.append((j,p)); losses.append((j,r.fold_sse)); routes.append((j,r.route)); dims.append((j,r.fitted_dimension))
                    p0,p1=[v for _,v in sorted(preds)]; l0,l1=[v for _,v in sorted(losses)]; route=[v for _,v in sorted(routes)]; dim=[v for _,v in sorted(dims)]
                    row=dict(dataset=dataset,seed=seed,laws=len(old.laws),rank=4,old_seconds=median(times[0]),new_seconds=median(times[1]),admission_old=ts[0],admission_new=ts[1],routes=route,dimensions=dim,max_prediction_diff=float(np.max(abs(p0-p1))),max_fold_loss_diff=float(np.max(abs(l0-l1))),nrmse=[float(np.sqrt(np.mean((p-yy[2])**2))/yy[2].std()) for p in (p0,p1)])
                    records.append(row); Path(out).write_text(json.dumps(records,indent=2)); print(row,flush=True)
if __name__=='__main__': main(*sys.argv[1:])
