"""Source-only dependency discovery; held-out real environments and matched budgets."""
import sys,json,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import learn_dependency_basis
from .basiscompilebench import source_bank,rmse
from .basiscompactbench import fresh_panel
from .invarianttabularbench import panel
from .crossfitnewbench import panel as new_panel

def run(path,seed,learner=learn_dependency_basis):
    rng=np.random.default_rng(seed);out=[]
    for name,X,Y,env,target in list(panel())+list(new_panel())+list(fresh_panel()):
        src=np.concatenate(env);m=X[src].mean(0);s=np.max(np.abs(X[src]-m),axis=0);X=(X-m)/np.where(s>1e-8,s,1.);Y=(Y-Y[src].mean(0))/np.where(Y[src].std(0)>1e-8,Y[src].std(0),1.)
        k=64 if name in ('digits_0','wdbc_0','randhie_0') else 24
        bank,_,_,fit,update=source_bank(X,Y,env,name,rng,k);full=bank.snapshot();v=X[target];y=Y[target];R=(1.5,)*X.shape[1];b=full.predict(v,scope=name);results=[]
        for tol in (.05,.25):
            t=time.perf_counter();s=learner(bank,X[src],radius=R,tolerance=tol);plan=time.perf_counter()-t
            old=bank.snapshot(radius=R,tolerance=tol);g,E=s.guard(v,scope=name);ig=np.all(np.abs(v)<=R,axis=1);p=s.predict(v,scope=name);z=old.predict_with_fallback(v,scope=name,full=full)
            # Strict checked only on first 16 accepted and 16 fallback rows, in addition to full output comparison.
            ids=np.r_[np.flatnonzero(g)[:16],np.flatnonzero(~g)[:16]];pp,ee=s.predict_checked(v[ids],scope=name);np.testing.assert_allclose(pp,p[ids],atol=1e-12,rtol=1e-12)
            assert np.all(np.abs(p-b)<=tol+1e-10)
            assert np.all(np.abs(pp-b[ids])<=ee+1e-10)
            times=[[],[],[]];fns=[lambda:full.predict(v,scope=name),lambda:old.predict_with_fallback(v,scope=name,full=full),lambda:s.predict(v,scope=name)]
            for fn in fns:fn()
            for _ in range(9):
                for i in rng.permutation(3):
                    t=time.perf_counter();fns[i]();times[i].append(time.perf_counter()-t)
            results.append(dict(tol=tol,terms=[len(full.terms),len(old.terms),len(s.reduced.terms)],steps=s.steps,accepted=int(g.sum()),in_box=int(ig.sum()),plan_seconds=plan,seconds=[float(np.median(t)) for t in times],maxdiff=float(np.max(np.abs(p-b))),old_maxdiff=float(np.max(np.abs(z-b))),bound=float(E[g].max()) if g.any() else 0.,checked_bound=float(ee.max()),rmse=[rmse(w,y) for w in (b,z,p)]))
        rec=dict(name=name,n=len(v),k=k,source_fit=fit,bank_update=update,results=results);out.append(rec);Path(path).write_text(json.dumps(out,indent=2,allow_nan=False));print(name,[(r['terms'],r['accepted'],len(r['steps'])) for r in results],flush=True)
if __name__=='__main__':
    if 'reference' in sys.argv[3:]:
        from crs_v05.basisdependency_reference37 import learn_dependency_basis as learner
    else:learner=learn_dependency_basis
    with threadpool_limits(limits=1):run(sys.argv[1],int(sys.argv[2]),learner)
