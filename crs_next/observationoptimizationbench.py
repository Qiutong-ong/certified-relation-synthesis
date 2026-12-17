"""SECA.28: paired replay and isolated timings against frozen SECA.27."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from . import observationbench as bench
from . import observation_reference27 as old
from crs_v05 import observationquotient as new

def paired(f,g,rng,reps=7):
    f();g();t=[[],[]]
    for _ in range(reps):
        for i in rng.permutation(2):
            s=time.perf_counter();(f,g)[i]();t[i].append(time.perf_counter()-s)
    return dict(old=median(t[0]),new=median(t[1]),old_samples=t[0],new_samples=t[1])

def run_panel():
    rows=[];rng=np.random.default_rng(28614)
    for name,x,T in bench.datasets():
        for seed in (51021,51077,51133,61829,61871,61903):
            out=[]
            for mod in (old,new):
                bench.compile_observations=mod.compile_observations
                bench.learned_relation_geometry=mod.learned_relation_geometry
                out.append(bench.run(name,x,T,seed))
            a,b=out
            same=all(a['models'][k]['order']==b['models'][k]['order'] for k in a['models'])
            diff=max(float(np.max(np.abs(np.array(a['models'][k]['rmse'])-b['models'][k]['rmse']))) for k in a['models'])
            cd=max(abs(a['models'][k]['joint_coverage']-b['models'][k]['joint_coverage']) for k in a['models'])
            ids=np.random.default_rng(seed).permutation(len(x));n=int(.45*len(x));src=x[ids[:n]];z=(src-src.mean(0))/np.where(src.std(0)>1e-10,src.std(0),1.)
            C0=old.learned_relation_geometry(z);C1=new.learned_relation_geometry(z)
            m=max(b['budgets']);t=paired(lambda:old.learned_relation_geometry(z),lambda:new.learned_relation_geometry(z),rng)
            u=paired(lambda:old.compile_observations(C0,T,m),lambda:new.compile_observations(C0,T,m),rng)
            p0=old.compile_observations(C0,T,m);p1=new.compile_observations(C1,T,m)
            pd=None
            if np.array_equal(p0.order,p1.order):
                v=(x[ids[n:]]-src.mean(0))/np.where(src.std(0)>1e-10,src.std(0),1.)
                pd=float(np.max(np.abs(p0.predict(v[:,p0.order],b['budgets'])-p1.predict(v[:,p1.order],b['budgets']))))
            rows.append(dict(name=name,seed=seed,old=a,new=b,same_orders=same,same_model=a['chosen']==b['chosen'],max_rmse_diff=diff,max_coverage_diff=cd,geometry_maxdiff=float(np.max(np.abs(C0-C1))),relation_path_predict_maxdiff=pd,geometry_timing=t,compile_timing=u))
            print(name,seed,same,diff,flush=True)
    bench.compile_observations=new.compile_observations;bench.learned_relation_geometry=new.learned_relation_geometry
    return rows

def scale_panel():
    rng=np.random.default_rng(1973);rows=[]
    for name,x,T in list(bench.datasets())[-2:]:
        src=x[:len(x)//2];z=(x-src.mean(0))/np.maximum(src.std(0),1e-9);C=z[:len(src)].T@z[:len(src)]/len(src)+.05*np.eye(z.shape[1]);T=np.arange(96,128)
        for budget in (32,64,128):
            a=old.compile_observations(C,T,budget);b=new.compile_observations(C,T,budget)
            t=paired(lambda:old.compile_observations(C,T,budget),lambda:new.compile_observations(C,T,budget),rng,9)
            O=z[len(src):][:,a.order];bs=tuple(range(1,budget+1));bs_sparse=(0,2,8)
            s=paired(lambda:a.predict(O,bs_sparse),lambda:b.predict(O,bs_sparse),rng,9)
            rows.append(dict(name=name,budget=budget,same_order=bool(np.array_equal(a.order,b.order)),maxdiff=float(np.max(np.abs(a.predict(O,bs)-b.predict(O,bs)))),sparse_diff=float(np.max(np.abs(a.predict(O,bs_sparse)-b.predict(O,bs_sparse)))),compile=t,sparse_predict=s))
    return rows

if __name__=='__main__':
    with threadpool_limits(limits=1):
        result=dict(panel=run_panel(),scale=scale_panel())
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2,allow_nan=False))
