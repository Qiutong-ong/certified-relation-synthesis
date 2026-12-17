"""Real source histories, held-out target inputs; same compiled polynomials.
No target labels used in planning. Repeated rows only for workload scaling.
"""
import sys,time,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import learn_dependency_basis,compile_basis_execution,compile_dependency_execution
from .basisdependencybench import panel,new_panel,fresh_panel
from .basiscompilebench import source_bank,rmse


def timed(fns,rng,reps=9):
    ts=[[] for _ in fns]
    for fn in fns:fn()
    for _ in range(reps):
        for i in rng.permutation(len(fns)):
            t=time.perf_counter();fns[i]();ts[i].append(time.perf_counter()-t)
    return np.median(ts,axis=1).tolist()

def run(path,seed,batch=False):
    rows=[];rng=np.random.default_rng(seed)
    for name,X,Y,env,target in list(panel())+list(new_panel())+list(fresh_panel()):
        if batch and name not in ('wdbc_0','wdbc_1','digits_0','star98_0'):continue
        src=np.concatenate(env);m=X[src].mean(0);s=np.max(np.abs(X[src]-m),axis=0);X=(X-m)/np.where(s>1e-8,s,1.);Y=(Y-Y[src].mean(0))/np.where(Y[src].std(0)>1e-8,Y[src].std(0),1.)
        k=128 if batch else (64 if name in ('digits_0','wdbc_0','randhie_0') else 24)
        bank,*_=source_bank(X,Y,env,name,rng,k);f=bank.snapshot();R=[1.5]*X.shape[1];static=bank.snapshot(radius=R,tolerance=.25);dep=learn_dependency_basis(bank,X[src],radius=R,tolerance=.25,prune_fraction=.5)
        start=time.perf_counter();a,b=map(compile_basis_execution,(f,static));c=compile_dependency_execution(dep);plan_time=time.perf_counter()-start
        assert a.native_available
        # Warm the optional native library before all measured queries.
        g=dep.guard(X[target],scope=name)[0];np.testing.assert_array_equal(g,c.guard(X[target],scope=name));assert np.all(np.isfinite(g))
        for mult in ((1,8,32,64) if batch else (1,)):
            v=np.tile(X[target],(mult,1));q=[lambda x:f.predict(x,scope=name),lambda x:static.predict_with_fallback(x,scope=name,full=f),lambda x:dep.predict(x,scope=name),lambda x:a.predict(x,scope=name),lambda x:b.predict_with_fallback(x,scope=name,full=a),lambda x:c.predict(x,scope=name)]
            pred=[fn(v) for fn in q];err=[float(np.max(np.abs(pred[i]-pred[i-3]))) for i in (3,4,5)]
            for i in (3,4,5):np.testing.assert_allclose(pred[i],pred[i-3],rtol=1e-11,atol=1e-11)
            ids=np.r_[np.flatnonzero(g)[:8],np.flatnonzero(~g)[:8]];pp,ee=c.predict_checked(X[target][ids],scope=name);np.testing.assert_allclose(pp,pred[5][ids],rtol=1e-11,atol=1e-11);assert np.all(np.abs(pp-pred[0][ids])<=ee+1e-10)
            assert np.max(np.abs(pred[5]-pred[0]))<=.25+1e-10
            def chunk(fn,block):return np.concatenate([fn(v[i:i+block]) for i in range(0,len(v),block)])
            blocks=(512,2048) if batch else (len(v),)
            ts=timed([lambda fn=fn,block=block:chunk(fn,block) if block<len(v) else fn(v) for fn in q for block in blocks],rng,7 if batch else 11)
            row=dict(name=name,n=len(v),unique_rows=len(target),p=X.shape[1],q=Y.shape[1],k=k,mult=mult,terms=[len(t.terms) for t in (f,static,dep.reduced)],nodes=[a.nodes,b.nodes,c.reduced.nodes],accepted=int(g.sum()),plan_seconds=plan_time,blocks=blocks,seconds=np.array(ts).reshape(6,len(blocks)).tolist(),maxdiff=err,compression_error=float(np.max(np.abs(pred[5]-pred[0]))),checked_bound=float(ee.max()) if ee.size else 0.,nrmse=[rmse(p[:len(target)],Y[target]) for p in pred]);rows.append(row);Path(path).write_text(json.dumps(rows,indent=2));print(name,len(v),Y.shape[1],row['terms'],row['accepted'],np.round(np.min(row['seconds'],axis=1)*1000,3),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1],int(sys.argv[2]),'batch' in sys.argv[3:])
