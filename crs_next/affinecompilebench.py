"""Real learned source models and untouched target rows; separate hot/cold cost.
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m crs_next.affinecompilebench results/seca40/real.json
"""
import json,sys,time,pickle
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import (learn_historical_relations,MeanHistory,compile_affine_history,consensus_basis,source_basis,directional_family,fit_crossfit_policy)
from .invarianttabularbench import panel
from .crossfitnewbench import panel as new_panel

def timepair(f,g,rng,reps=7):
    ts=[[],[]];result=[None,None]
    for _ in range(reps):
        for j in rng.permutation(2):
            t=time.perf_counter();result[j]=(f,g)[j]();ts[j].append(time.perf_counter()-t)
    return [float(np.median(t)) for t in ts],result

def run(path):
    rng=np.random.default_rng(4040);out={'prediction':[],'pipeline':[],'scaling':[]}
    for name,X,Y,env,target in list(panel())+list(new_panel()):
        models=[];probes=[]
        for ids in env:
            ids=rng.permutation(ids);n=min(128,len(ids)*2//3);models.append(learn_historical_relations(X[ids[:n]],Y[ids[:n]],seed=4040));probes.append(X[ids[n:]][:24])
        hist=MeanHistory(tuple(models));ports=(tuple(f'x{i}' for i in range(X.shape[1])),tuple(f'y{i}' for i in range(Y.shape[1])));ids=tuple(f'source{i}' for i in range(len(models)))
        def comp(bounds=False):return compile_affine_history(hist,scope=name,ports=ports,source_ids=ids,bounds=bounds)
        ct,cs=timepair(lambda:comp(False),lambda:comp(True),rng);fast,cert=cs
        target=rng.permutation(target);v=X[target];z=Y[target]
        ts,ps=timepair(lambda:hist.predict(v),lambda:fast.predict(v),rng,21);p,q=ps
        cp,err=cert.predict_checked(v,scope=name);ob=cert.coefficient_obligation(np.max(np.abs(v),axis=0));np.testing.assert_allclose(p,q,rtol=1e-9,atol=1e-9);np.testing.assert_array_equal(cp,q)
        checked,_=timepair(lambda:cert.predict(v),lambda:cert.predict_checked(v,scope=name),rng,7)
        out['prediction'].append(dict(name=name,k=len(models),n=len(v),p=X.shape[1],q=Y.shape[1],seconds=ts,compile_seconds=ct,check_seconds=checked,maxdiff=float(np.max(np.abs(p-q))),bound=float(err.max()),box_bound=ob.bound,bytes=[len(pickle.dumps(h,protocol=5)) for h in (hist,fast,cert)],rmse=[float(np.sqrt(np.mean((a-z)**2))) for a in ps]))
        P=np.vstack(probes);A=np.array([m.predict(P) for m in models]);A=A-A.mean(axis=(0,1),keepdims=True);co=consensus_basis(A);sv=source_basis(A.mean(0))
        for n in (24,48):
            if len(target)<n+12:continue
            t,h=target[:n],target[n:];scope=f'{name}/{n}'
            def eval(his):
                a=fit_crossfit_policy(X[t],Y[t],lambda x,y:directional_family(his,sv,co,x,y,seed=4040),scope=scope,folds=4,seed=4040);return a,a.predict(X[h],scope=scope)
            tt,rr=timepair(lambda:eval(hist),lambda:eval(fast),rng,3);(a,p),(b,q)=rr
            same=[(m.audit.selected,m.audit.scale) for m in a.members]==[(m.audit.selected,m.audit.scale) for m in b.members]
            out['pipeline'].append(dict(name=name,n=n,test=len(h),seconds=tt,maxdiff=float(np.max(np.abs(p-q))),same_selection=same,rmse=[float(np.sqrt(np.mean((r-Y[h])**2))) for r in (p,q)]))
        # Scaling with distinct fitted histories from real source rows, not copied coefficients.
        if name in ('digits_0','wdbc_0','randhie_0'):
            allsrc=np.concatenate(env);ntrain=min(64,len(allsrc));library=[]
            for j in range(64):
                ii=rng.choice(allsrc,ntrain,replace=False);library.append(learn_historical_relations(X[ii],Y[ii],seed=4040+j))
            for k in (1,4,16,64):
                hh=MeanHistory(tuple(library[:k]));si=tuple(str(i) for i in range(k));t0=time.perf_counter();c=compile_affine_history(hh,scope=name,ports=ports,source_ids=si);cost=time.perf_counter()-t0
                ss,rr=timepair(lambda:hh.predict(v),lambda:c.predict(v),rng,31);np.testing.assert_allclose(*rr,rtol=1e-9,atol=1e-9)
                out['scaling'].append(dict(name=name,k=k,n=len(v),seconds=ss,compile_seconds=cost,maxdiff=float(np.max(np.abs(rr[0]-rr[1]))),bytes=[len(pickle.dumps(a,protocol=5)) for a in (hh,c)]))
        Path(path).write_text(json.dumps(out,indent=2,allow_nan=False));print(name,len(out['pipeline']),flush=True)
    return out
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1])
