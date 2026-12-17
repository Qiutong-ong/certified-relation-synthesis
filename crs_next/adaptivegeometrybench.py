"""Real task paired comparison; no test labels in planner selection."""
import json,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_next.relationirbench import panel
from crs_v05 import solve,SplitLawSpace,propose_adaptive_geometry

def stream(name,x,ys,seed):
    rng=np.random.default_rng(seed);a,b,c,d=np.array_split(rng.permutation(len(x)),4)
    s=SplitLawSpace([str(i) for i in range(x.shape[1])]);start=time.perf_counter()
    for i,block in enumerate((a,b)):
        tr,va,te=np.array_split(block[:120],3)
        if len(tr)<8 or ys[i][te].std()==0:continue
        zz=x[tr]-x[tr].mean(0);r=ys[i][tr]-ys[i][tr].mean();score=np.abs(zz.T@r)/np.maximum(np.linalg.norm(zz,axis=0),1e-12)
        ports=tuple(map(int,np.sort(np.argsort(-score,kind='stable')[:min(12,x.shape[1])])))
        m=solve(x[tr][:,ports],ys[i][tr],x[va][:,ports],ys[i][va],mode='stable');s.remember_ports(m,ports,x[te],ys[i][te],max_error=1.)
    prep=time.perf_counter()-start;rows=[]
    for block in (c,d):
        for n in (16,32,64,128):
            tr,te=block[:n],block[n:]
            if len(tr)!=n or len(te)<8 or ys[2][te].std()==0:continue
            X,y,T,z=x[tr],ys[2][tr],x[te],ys[2][te];times=[[] for _ in range(3)];out=[None]*3
            for _ in range(3):
                for i in rng.permutation(3):
                    t=time.perf_counter();m=propose_adaptive_geometry(s,X,y,prune=i!=0,relative_tolerance=.05 if i==2 else 0.);p=m.model.predict(T);out[i]=(m,p);times[i].append(time.perf_counter()-t)
            a0,a1,a2=[o[0] for o in out]
            assert (a0.result.route,a0.result.config,a0.result.weight)==(a1.result.route,a1.result.config,a1.result.weight)
            np.testing.assert_array_equal(out[0][1],out[1][1]);assert a0.merit-a2.merit<=a2.tolerance+1e-8;assert a0.merit<=a2.upper_bound+1e-8
            for a_ in out:assert np.isfinite(a_[1]).all()
            err=lambda p:float(np.sqrt(np.mean((p-z)**2))/z.std())
            rows.append(dict(dataset=name,seed=seed,labels=n,laws=len(s.laws),seconds=[float(np.median(t)) for t in times],nrmse=[err(o[1]) for o in out],evals=[o[0].evaluations for o in out],full=a0.full_evaluations,pruned=[o[0].pruned for o in out],merit=[o[0].merit for o in out],upper=[o[0].upper_bound for o in out],tol=a2.tolerance,route=[o[0].result.route for o in out],maxdiff=float(np.max(np.abs(out[0][1]-out[1][1])))))
    return dict(name=name,seed=seed,prep=prep,rows=rows)
if __name__=='__main__':
    p=Path(sys.argv[1]);out=[]
    with threadpool_limits(limits=1):
        for name,x,ys in panel():
            for seed in map(int,sys.argv[2:] or ['3301','3302']):
                o=stream(name,x,ys,seed);out.append(o);p.write_text(json.dumps(out,indent=2,allow_nan=False));print(name,seed,len(o['rows']),flush=True)
