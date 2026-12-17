"""Paired SECA.31 vs SECA.32; the frozen refit behavior is replayed by an uncached adapter."""
import json,sys,time,tracemalloc
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_next.relationirbench import panel,timed
from crs_v05 import solve,propose_geometry_family,predict_geometry_family,splitspace as ss,relationir

new_refit=relationir._TaskGeometry.refit

def uncached(self,*args,**kwargs):
    self._fit_states.clear()
    return new_refit(self,*args,**kwargs)

def stream(name,x,ys,seed):
    rng=np.random.default_rng(seed);a,b,c,d=np.array_split(rng.permutation(len(x)),4)
    space=ss.SplitLawSpace([str(i) for i in range(x.shape[1])]);start=time.perf_counter()
    for i,block in enumerate((a,b)):
        tr,va,te=np.array_split(block[:120],3)
        if len(tr)<8 or ys[i][te].std()==0:continue
        zz=x[tr]-x[tr].mean(0);r=ys[i][tr]-ys[i][tr].mean();score=np.abs(zz.T@r)/np.maximum(np.linalg.norm(zz,axis=0),1e-12)
        ports=tuple(map(int,np.sort(np.argsort(-score,kind='stable')[:min(12,x.shape[1])])))
        m=solve(x[tr][:,ports],ys[i][tr],x[va][:,ports],ys[i][va],mode='stable');space.remember_ports(m,ports,x[te],ys[i][te],max_error=1.)
    prep=time.perf_counter()-start;rows=[]
    for block in (c,d):
        for n in (16,32,64,128):
            tr,te=block[:n],block[n:]
            if len(tr)!=n or len(te)<8 or ys[2][te].std()==0:continue
            X,y,T=x[tr],ys[2][tr],x[te]
            def execute(j):
                relationir._TaskGeometry.refit=uncached if j==0 else new_refit
                try:
                    o=propose_geometry_family(space,X,y)
                    return o,{k:v.model.predict(T) for k,v in o.items()} if j==0 else predict_geometry_family(o,T)
                finally:relationir._TaskGeometry.refit=new_refit
            (old,new),ts=timed(lambda:execute(0),lambda:execute(1),rng,7)
            for k in old[0]:
                u,v=old[0][k],new[0][k]
                assert (u.route,u.config,u.weight)==(v.route,v.config,v.weight)
                np.testing.assert_array_equal(old[1][k],new[1][k]);assert np.isfinite(new[1][k]).all()
            o=new[0]
            def q0():return {k:v.model.predict(T) for k,v in o.items()}
            def q1():return predict_geometry_family(o,T)
            _,qs=timed(q0,q1,rng,11)
            peaks=[]
            for f in (q0,q1):
                tracemalloc.start();z=f();peaks.append(tracemalloc.get_traced_memory()[1]);tracemalloc.stop()
            rows.append(dict(dataset=name,seed=seed,labels=n,dimension=x.shape[1],query_rows=len(T),laws=len(space.laws),old=ts[0],new=ts[1],query_old=qs[0],query_new=qs[1],peak_old=peaks[0],peak_new=peaks[1],maxdiff=0.,route={k:v.route for k,v in o.items()}))
    return dict(name=name,seed=seed,prep=prep,rows=rows)

if __name__=='__main__':
    p=Path(sys.argv[1]);out=[];seeds=list(map(int,sys.argv[2:])) or [3201,3202]
    with threadpool_limits(limits=1):
        for name,x,ys in panel():
            for seed in seeds:
                o=stream(name,x,ys,seed);out.append(o);p.write_text(json.dumps(out,indent=2,allow_nan=False));print(name,seed,len(o['rows']),sum(r['old'] for r in o['rows']),sum(r['new'] for r in o['rows']),flush=True)
