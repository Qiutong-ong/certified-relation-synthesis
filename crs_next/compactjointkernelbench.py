"""Compare identical 25-configuration ridge paths, not different estimators."""
import json,sys,time
from statistics import median
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05.compactjoint import _paths,fold_predictions,CONFIGS

def run():
    rows=[]
    for seed in (82501,82502,82503):
        rng=np.random.default_rng(seed)
        for d,k in ((8,2),(16,6),(32,12),(32,24)):
            n=64; x=rng.normal(size=(n+24,d)); a=rng.normal(size=(n+24,k)); a[:,0]=x[:,0]; a[:,1]=a[:,0]+1e-7*a[:,1]; y=rng.normal(size=n)
            args=x[:n],a[:n],y,x[n:],a[n:],CONFIGS
            def explicit():
                # Independent per-anchor factorization and coefficient export,
                # followed by construction of prediction matrix.
                v=_paths(*args);return np.column_stack([v[c][0] for c in CONFIGS])
            funcs=[explicit,lambda:fold_predictions(*args)]; ts=[[],[]];out=[None,None]
            for _ in range(11):
                for j in rng.permutation(2):
                    t=time.perf_counter();out[j]=funcs[j]();ts[j].append(time.perf_counter()-t)
            np.testing.assert_allclose(*out,rtol=1e-9,atol=1e-10)
            # Direct fit of each config, including near-duplicate columns.
            b=(x[:n]-x[:n].mean(0))/x[:n].std(0);bv=(x[n:]-x[:n].mean(0))/x[:n].std(0);z=(a[:n]-a[:n].mean(0))/a[:n].std(0);zv=(a[n:]-a[:n].mean(0))/a[:n].std(0); yy=y-y.mean(); direct=[]
            for rb,rl in CONFIGS:
                B=b if np.isinf(rl) else np.column_stack((b,z));V=bv if np.isinf(rl) else np.column_stack((bv,zv)); l=np.full(d,rb) if np.isinf(rl) else np.r_[np.full(d,rb),np.full(k,rl)];w=np.linalg.solve(B.T@B+n*np.diag(l),B.T@yy);direct.append(y.mean()+V@w)
            direct=np.column_stack(direct);np.testing.assert_allclose(direct,out[1],rtol=1e-9,atol=1e-10)
            rows.append(dict(seed=seed,d=d,laws=k,n=n,explicit=median(ts[0]),compiled=median(ts[1]),max_abs_diff=float(np.max(abs(out[0]-out[1]))),max_direct_diff=float(np.max(abs(direct-out[1])))))
    return rows
if __name__=='__main__':
    with threadpool_limits(limits=1): r=run()
    Path(sys.argv[1]).write_text(json.dumps(r,indent=2));print(len(r),'cases',sum(x['explicit'] for x in r)/sum(x['compiled'] for x in r),max(x['max_direct_diff'] for x in r))
