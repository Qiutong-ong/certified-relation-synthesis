"""Independent new-image panel. All learned predictions use identical clipping."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from skimage import data
from skimage.restoration import inpaint_biharmonic
from threadpoolctl import threadpool_limits
from crs_next.multirelationbench import patch,pooled_krr
from crs_v05.referencegeometry import compile_biharmonic,learn_reference_residual,propose_reference_geometry
from crs_v05.multirelation import propose_multi_relation

def run(src,tgt,seed):
    S,Z,_,_=patch(getattr(data,src)());X,Y,g,_=patch(getattr(data,tgt)());rng=np.random.default_rng(seed);ix=rng.permutation(len(S))[:256];S,Z=S[ix],Z[ix]
    mask=np.zeros((12,12),bool);mask[4:8,4:8]=True;start=time.perf_counter();H=compile_biharmonic(mask);compile_time=time.perf_counter()-start
    start=time.perf_counter();hist=learn_reference_residual(S,Z,H,seed=seed);prep=time.perf_counter()-start
    te=np.flatnonzero(g==seed%4);tr=rng.permutation(np.flatnonzero(g!=seed%4));v,z=X[te],Y[te];lo=v.min(1)[:,None];hi=v.max(1)[:,None]
    def clip(a):return np.clip(a,lo,hi)
    start=time.perf_counter();lib=[]
    for row in v:
        a=np.zeros(mask.shape);a[~mask]=row;lib.append(inpaint_biharmonic(a,mask)[mask])
    lib=np.array(lib);libtime=time.perf_counter()-start;np.testing.assert_allclose(clip(v@H),lib,atol=1e-12)
    rows=[]
    for n in (32,128):
        if len(tr)<n:continue
        t=tr[:n];x,y=X[t],Y[t];groups=g[t];names=['crs_guarded','crs_unguarded','compiled_biharmonic','source_residual','biharmonic_residual','target_krr','pooled_krr','source_only']
        def m(guard):return propose_reference_geometry(hist,x,y,reference=H,groups=groups,seed=seed,guard_reference=guard)
        fns=[lambda:clip(m(True).predict(v)),lambda:clip(m(False).predict(v)),lambda:clip(v@H),lambda:clip(propose_reference_geometry(hist,x,y,reference=H,groups=groups,seed=seed,mode='source_residual').predict(v)),lambda:clip(propose_reference_geometry(hist,x,y,reference=H,groups=groups,seed=seed,mode='reference_residual').predict(v)),lambda:clip(propose_multi_relation(None,x,y,groups=groups,mode='cold',seed=seed).predict(v)),lambda:clip(pooled_krr(S,Z,x,y,v,seed)),lambda:clip(hist.predict(v))]
        times=[[] for _ in fns];pred=[None]*len(fns)
        for rep in range(3):
            for j in rng.permutation(len(fns)):
                start=time.perf_counter();pred[j]=fns[j]();times[j].append(time.perf_counter()-start)
        model=m(True);scale=np.sqrt(np.mean((z-z.mean(0))**2));errs=[float(np.sqrt(np.mean((a-z)**2))/scale) for a in pred]
        rows.append(dict(name=src+'_to_'+tgt,seed=seed,n=n,test=len(te),outputs=y.shape[1],source=len(S),prep=prep,compile=compile_time,library_seconds=libtime,library_maxdiff=float(np.max(np.abs(pred[2]-lib))),methods=names,nrmse=errs,seconds=[median(a) for a in times],config=model.config,weights=model.weights.tolist()))
    return rows

if __name__=='__main__':
    p=Path(sys.argv[1]);out=[]
    with threadpool_limits(limits=1):
        for src,tgt in [('camera','clock'),('astronaut','hubble_deep_field'),('coffee','immunohistochemistry'),('grass','microaneurysms'),('chelsea','colorwheel')]:
            rows=run(src,tgt,3504);out.extend(rows);p.write_text(json.dumps(out,indent=2,allow_nan=False));print(src,tgt,[(r['n'],[round(e,4) for e in r['nrmse']],r['weights']) for r in rows],flush=True)
