"""Real source/target splits and identical-kernel independent spectral reference."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from crs_next.relationirbench import panel
from crs_v05 import solve,SplitLawSpace,propose_metric,propose_spectral_transfer
from crs_v05.lawspace import _design
from crs_v05.spectraltransfer import additive_paths

def timed(fns,rng,reps=3):
    ts=[[] for _ in fns];out=[None]*len(fns)
    for _ in range(reps):
        for j in rng.permutation(len(fns)):
            t=time.perf_counter();out[j]=fns[j]();ts[j].append(time.perf_counter()-t)
    return out,[median(t) for t in ts]

def stream(name,x,ys,seed):
    rng=np.random.default_rng(seed);a,b,c,d=np.array_split(rng.permutation(len(x)),4)
    s=SplitLawSpace([str(i) for i in range(x.shape[1])]);start=time.perf_counter()
    for i,block in enumerate((a,b)):
        tr,va,te=np.array_split(block[:120],3)
        if len(tr)<8 or ys[i][te].std()==0:continue
        zz=x[tr]-x[tr].mean(0);r=ys[i][tr]-ys[i][tr].mean();score=np.abs(zz.T@r)/np.maximum(np.linalg.norm(zz,axis=0),1e-12)
        ports=tuple(map(int,np.sort(np.argsort(-score,kind='stable')[:min(12,x.shape[1])])))
        m=solve(x[tr][:,ports],ys[i][tr],x[va][:,ports],ys[i][va],mode='stable');s.remember_ports(m,ports,x[te],ys[i][te],max_error=1.)
    prep=time.perf_counter()-start;rows=[];kernels=[]
    for block in (c,d):
        for n in (16,32,64,128,256):
            tr,te=block[:n],block[n:]
            if len(tr)!=n or len(te)<8 or ys[2][te].std()==0:continue
            X,y,T,z=x[tr],ys[2][tr],x[te],ys[2][te]
            def run(fn):
                m=fn();return m,m.model.predict(T)
            fns=[lambda:run(lambda:propose_spectral_transfer(s,X,y,transfer=False)),lambda:run(lambda:propose_spectral_transfer(s,X,y)),lambda:run(lambda:propose_metric(s,X,y)),lambda:run(lambda:propose_spectral_transfer(s,X,y,use_history=False))]
            out,ts=timed(fns,rng);p,q=out[:2]
            assert (p[0].route,p[0].config)==(q[0].route,q[0].config),(name,seed,n,p[0].config,q[0].config)
            np.testing.assert_allclose(p[1],q[1],atol=1e-8,rtol=1e-9)
            errs=[float(np.sqrt(np.mean((o[1]-z)**2))/z.std()) for o in out];assert np.isfinite(errs).all()
            rows.append(dict(dataset=name,seed=seed,labels=n,laws=len(s.laws),seconds=ts,nrmse=errs,route=[o[0].route for o in out],config=[o[0].config for o in out],maxdiff=float(np.max(abs(p[1]-q[1]))),weightdiff=abs(p[0].weight-q[0].weight)))
        n=min(384,len(block)-8)
        if n<24:continue
        tr,te=block[:n],block[n:];X,y,T=x[tr],ys[2][tr],x[te];A,W,laws,_=_design(s,X,T)
        if not laws:continue
        args=(X,A,y,T,W,laws)
        out,ts=timed([lambda:additive_paths(*args,transfer=False),lambda:additive_paths(*args,transfer=True)],rng,5)
        np.testing.assert_allclose(out[0][0],out[1][0],rtol=1e-9,atol=1e-8)
        kernels.append(dict(dataset=name,seed=seed,n=n,k=A.shape[1],seconds=ts,maxdiff=float(np.max(abs(out[0][0]-out[1][0]))),maxcoefbound=float(out[1][2].max()),fallback=out[1][3]))
    return dict(name=name,seed=seed,prep=prep,rows=rows,kernels=kernels)

if __name__=='__main__':
    p=Path(sys.argv[1]);out=json.loads(p.read_text()) if p.exists() else [];done={(o['name'],o['seed']) for o in out}
    with threadpool_limits(limits=1):
        for name,x,ys in panel():
            for seed in map(int,sys.argv[2:] or ['3401','3402']):
                if (name,seed) in done:continue
                o=stream(name,x,ys,seed);out.append(o);p.write_text(json.dumps(out,indent=2,allow_nan=False));print(name,seed,len(o['rows']),len(o['kernels']),flush=True)
