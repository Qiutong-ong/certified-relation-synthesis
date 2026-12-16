"""Real-data fusion checks; no generated data used for timing claims.
Run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m crs_next.fusionbench.
Scikit-learn is needed only for this benchmark, not the core package.
"""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from sklearn.datasets import load_digits, load_breast_cancer, load_diabetes, load_linnerud
from crs_v05.synth import solve, Search
from .certified_argmax import CertifiedArgmax
from .adaptive_argmax import AdaptiveArgmax
from dataclasses import asdict


def elapsed(func,repeats=3):
    times=[]
    for _ in range(repeats):
        t=perf_counter();out=func();times.append(perf_counter()-t)
    return float(np.median(times)),out


def retrieval(name,raw,labels):
    rng=np.random.default_rng(24019)
    order=rng.permutation(len(raw)); cut=len(raw)//2
    weights=raw[order[:cut]].astype('f');x=raw[order[cut:]].astype('f')
    # Cosine nearest training observation, a real 1-neighbor classification task.
    # Normalize by L2 in binary64 before fixing the supplied binary32 operator.
    def norm(a):return (a.astype('d')/np.maximum(np.linalg.norm(a.astype('d'),axis=1,keepdims=True),1e-30)).astype('f')
    weights=norm(weights);x=norm(x)
    a,learn,v,test=np.split(x,[32,96,160]);n=len(test)
    old=CertifiedArgmax.from_queries(weights,a,rank=4)
    adaptive=AdaptiveArgmax(old,max_rank=12,max_examples=64,max_attempts=1)
    base_learn,_=elapsed(lambda:[old.predict(q) for q in learn])
    t=perf_counter();[adaptive.predict(q) for q in learn];collect=perf_counter()-t
    t=perf_counter();update=adaptive.adapt(v,horizon=n,add_rank=4);update_wall=perf_counter()-t
    m=adaptive.model
    expected=[old.full(q) for q in test]
    old_time,base=elapsed(lambda:[old.predict(q) for q in test],5)
    new_time,new=elapsed(lambda:[adaptive.predict(q) for q in test],5)
    full_time,full=elapsed(lambda:[old.predict_full(q) for q in test],5)
    blas_time,blas=elapsed(lambda:[int(np.argmax(weights@q)) for q in test],5)
    assert [i for i,_ in base]==[i for i,_ in new]==[i for i,_ in full]==expected
    # Independent incremental compiler comparison, same input, basis and operator.
    _,_,vv=np.linalg.svd((learn-old.anchor),full_matrices=False);extra=vv[:4].T.astype('f')
    grow_time,grown=elapsed(lambda:old.extend_basis(extra),5)
    rebuild_time,rebuild=elapsed(lambda:CertifiedArgmax(weights,old.anchor,basis=np.column_stack((old.basis,extra))),5)
    assert all(grown.predict(q)[0]==rebuild.predict(q)[0]==expected[i] for i,q in enumerate(test))
    y=np.asarray(labels);acc=float(np.mean(y[order[:cut]][expected]==y[order[cut:]][160:]))
    u=asdict(update); u['break_even_queries']=None if not np.isfinite(u['break_even_queries']) else u['break_even_queries']
    return dict(dataset=name,rows=len(weights),dimension=weights.shape[1],heldout_queries=n,classification_accuracy=acc,adaptation=u,base_learning_s=base_learn,collection_s=collect,adaptation_wall_s=update_wall,base_test_s=old_time,adaptive_test_s=new_time,base_total_s=base_learn+old_time,adaptive_total_s=collect+update_wall+new_time,exact_full_test_s=full_time,blas_test_s=blas_time,blas_agreement=sum(i==j for i,j in zip(blas,expected)),exact_matches=n,old_rows=float(np.mean([t.evaluated_rows for _,t in base])),new_rows=float(np.mean([t.evaluated_rows for _,t in new])),incremental_compile_s=grow_time,full_rebuild_s=rebuild_time,incremental_matches=n)


def regression(name,X,y):
    rng=np.random.default_rng(811);ix=rng.permutation(len(y));X=X[ix].astype(float);y=y[ix].astype(float)
    n=min(100,len(y)//2); k=n+max(3,min(40,(len(y)-n)//2)); x,t=X[:n],y[:n];v,u=X[n:k],y[n:k];z,target=X[k:],y[k:]
    result=[]
    for refine in (False,True):
        def run():
            m=solve(x,t,v,u,mode='symbolic',refinement=refine)
            return m,m.predict(z)
        seconds,(m,pred)=elapsed(run)
        with np.errstate(all='ignore'):
            search=Search(x,t,v,u,refinement=refine);search.seeds()
        result.append(dict(refinement=refine,seconds=seconds,nrmse=float(np.sqrt(np.mean((pred-target)**2))/np.std(target)),expression=m.expression,seed_candidates=len(search.nodes),observed_splits=0 if not refine else len(search.index.witnesses)))
    return dict(dataset=name,train=n,validation=k-n,test=len(z),methods=result)


def main():
    digits=load_digits();wdbc=load_breast_cancer();dia=load_diabetes();lin=load_linnerud()
    results={'protocol':'fixed RNG splits; single-threaded CPU; time includes candidate training/validation; historical initial base construction common to both paths', 'retrieval':[], 'regression':[]}
    for name,data in [('digits',digits),('WDBC',wdbc)]:
        rec=retrieval(name,data.data,data.target);results['retrieval'].append(rec);print(json.dumps(rec),flush=True)
    # Diabetes: actual progression target, the first three documented features.
    # Linnerud: actual pulse target and all three exercise measurements.
    for name,X,y in [('diabetes',dia.data[:,:3],dia.target),('linnerud',lin.data,lin.target[:,2])]:
        rec=regression(name,X,y);results['regression'].append(rec);print(json.dumps(rec),flush=True)
    Path('results/fusion_real.json').write_text(json.dumps(results,indent=2,allow_nan=False))

if __name__=='__main__':main()
