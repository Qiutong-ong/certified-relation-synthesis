"""Fixed image inpainting tasks, source-only dictionaries, spatially disjoint targets."""
import sys,json,time
from pathlib import Path
import numpy as np
from skimage import data
from threadpoolctl import threadpool_limits
from crs_v05.patchrelations import learn_patch_basis,patch_weights
from crs_v05.referencegeometry import learn_reference_residual,propose_reference_geometry
from crs_v05.invarianttransfer import MeanHistory
from .invarianttransferbench import SOURCES,TARGETS
from .multirelationbench import patch
from .basiscompilebench import rmse

def run(path,seeds,k,h):
    rows=[]
    for seed in seeds:
        rng=np.random.default_rng(seed);X=[];Y=[];G=[];src=[]
        for j,name in enumerate(SOURCES):
            x,y,*_=patch(getattr(data,name)(),k,h);ids=rng.choice(len(x),min(192,len(x)),replace=False);X.append(x[ids]);Y.append(y[ids]);G.append(np.full(len(ids),j))
        st=time.perf_counter();model=learn_patch_basis(np.vstack(X),np.vstack(Y),np.concatenate(G),k=k,h=h,seed=seed);prep=time.perf_counter()-st
        hist=MeanHistory(tuple(learn_reference_residual(x,y,model.H,seed=seed) for x,y in zip(X,Y)))
        for name in TARGETS:
            x,y,g,_=patch(getattr(data,name)(),k,h);test=np.flatnonzero(g==seed%4);train=rng.permutation(np.flatnonzero(g!=seed%4));
            if len(test)<8:continue
            # Freeze all source models before seeing target labels.
            for n in (32,128):
                if len(train)<n:continue
                t=train[:n];v=x[test];z=y[test];st=time.perf_counter();base,a,b=model.candidates(x[t]);bb,aa,nn=model.candidates(v);wa=patch_weights(base,[a],y[t]);wn=patch_weights(base,[a,b],y[t]);pa=bb+(aa-bb)*wa[0];pn=bb+np.stack((aa-bb,nn-bb),axis=-1)@wn;sec=time.perf_counter()-st
                # Prior strongest historical approach with the same physical reference, source rows and labels.
                st=time.perf_counter();ref=propose_reference_geometry(hist,x[t],y[t],reference=model.H,seed=seed,guard_reference=True);old=np.clip(ref.predict(v),v.min(1)[:,None],v.max(1)[:,None]);oldsec=time.perf_counter()-st
                rec=dict(name=name,seed=seed,n=n,rows=len(v),prep=prep,source=len(np.vstack(X)),radius=model.radius,k=k,h=h,weights=[wa.tolist(),wn.tolist()],nrmse=[rmse(p,z) for p in (bb,aa,nn,pa,pn,old)],seconds=[sec,oldsec]);rows.append(rec);Path(path).write_text(json.dumps(rows,indent=2,allow_nan=False));print(rec,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1],list(map(int,sys.argv[4:])),int(sys.argv[2]),int(sys.argv[3]))
