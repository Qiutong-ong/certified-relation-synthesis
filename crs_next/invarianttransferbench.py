"""Multi-source transfer with spatially disjoint fitting, audit and test sets."""
import json,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from skimage import data
from sklearn.datasets import load_digits,load_wine,load_breast_cancer
from crs_next.multirelationbench import patch
from crs_v05 import (compile_biharmonic,learn_reference_residual,learn_historical_relations,propose_directional_geometry,source_basis,consensus_basis,MeanHistory,directional_weights,audit_transfer,apply_audit,propose_multi_relation)

def controlled():
    rows=[]
    for seed in range(30):
        rng=np.random.default_rng(3700+seed); p=12; V=np.linalg.qr(rng.normal(size=(p,p)))[0]; n=128
        a=rng.normal(size=(n,p)); F=rng.normal(size=(64,p)); C=rng.normal(size=(128,p)); T=rng.normal(size=(1024,p));
        for k in (0,3,6,12):
            # Changing source sign on nuisance directions, hidden rotated basis.
            signs=np.ones((4,p)); signs[2:,k:]=-1; signs[:2,k:]=1
            A=np.array([(a*s)@V.T for s in signs]); m=A.mean(0); co=consensus_basis(A); sv=source_basis(A[0]);
            theta=np.r_[np.ones(k),-np.ones(p-k)]; y=(F*theta)@V.T+rng.normal(scale=.35,size=F.shape); z=(C*theta)@V.T+rng.normal(scale=.35,size=C.shape); t=(T*theta)@V.T+rng.normal(scale=.35,size=T.shape)
            # Source 0 candidate vs mean of environments, both use same fit labels.
            d0=F@V.T; dc=(F*signs.mean(0))@V.T; cc=(C*signs.mean(0))@V.T; tc=(T*signs.mean(0))@V.T
            w0=directional_weights(y@sv,d0@sv,None,mode='hierarchical'); w=directional_weights(y@co.basis,dc@co.basis,None,mode='hierarchical')*co.stability
            f=lambda d:((d@co.basis)*w)@co.basis.T
            g=lambda d:((d@sv)*w0)@sv.T
            audit=audit_transfer(z,np.zeros_like(z),np.array([f(cc),g(C@V.T)]),scope=f'control-{seed}-{k}')
            preds=[np.zeros_like(t),T@V.T,g(T@V.T),tc,f(tc),apply_audit(np.zeros_like(t),[f(tc),g(T@V.T)],audit)]
            # Subspace precision against hidden true span; not individual basis alignment.
            if k:
                ids=np.argsort(-co.stability)[:k]; overlap=float(np.linalg.norm(V[:,:k].T@co.basis[:,ids])**2/k)
            else:overlap=None
            rows.append(dict(seed=seed,k=k,rmse=[float(np.sqrt(np.mean((t-q)**2))) for q in preds],overlap=overlap,audit=audit.__dict__))
    return rows

SOURCES=('astronaut','coffee','camera')
TARGETS=('coins','moon','chelsea','grass','gravel','hubble_deep_field','immunohistochemistry','microaneurysms','page','text','rocket','clock','brick','colorwheel')

def image(name,seed,k,h):
    rng=np.random.default_rng(seed); st=time.perf_counter(); sources=[]; probes=[]; mask=np.zeros((k,k),bool); i=(k-h)//2;mask[i:i+h,i:i+h]=1; H=compile_biharmonic(mask)
    for name0 in SOURCES:
        x,y,_,_=patch(getattr(data,name0)(),k,h); ids=rng.permutation(len(x)); fit=ids[:min(192,len(x)//2)]; probe=ids[min(192,len(x)//2):][:48]; sources.append(learn_reference_residual(x[fit],y[fit],H,seed=seed));probes.append(x[probe])
    P=np.vstack(probes); hist=MeanHistory(tuple(sources)); A=np.array([m.predict(P)-P@H for m in sources]); co=consensus_basis(A); sv=source_basis(A.mean(0)); single=source_basis(A[0]); prep=time.perf_counter()-st
    X,Y,g,_=patch(getattr(data,name)(),k,h); te=np.flatnonzero(g==seed%4); ca=np.flatnonzero(g==(seed+1)%4); tr=np.flatnonzero((g!=seed%4)&(g!=(seed+1)%4)); tr=rng.permutation(tr);ca=rng.permutation(ca)
    if min(len(tr),len(ca),len(te))<16:return []
    rows=[];v,z=X[te],Y[te];scale=max(np.sqrt(np.mean((z-z.mean(0))**2)),1e-12)
    for n in (32,128):
        # Equal target-label budgets for unaudited comparator and split audit policy.
        if len(tr)<n//2 or len(ca)<n//2:continue
        fit=tr[:n//2]; auditids=ca[:n//2]; both=np.r_[fit,auditids]; x,y=X[fit],Y[fit]; u,j=X[auditids],Y[auditids]; base=v@H; ref=x@H; d=hist.predict(x)-ref; d0=sources[0].predict(x)-ref; st=time.perf_counter()
        def weights(basis,d,mode,stability=None):
            w=directional_weights((y-ref)@basis,d@basis,g[fit],mode=mode,seed=seed)
            return w if stability is None else w*stability
        def transform(d,b,w):return ((d@b)*w)@b.T
        w=weights(co.basis,d,'hierarchical',co.stability); ws=weights(sv,d,'hierarchical'); w0=weights(single,d0,'hierarchical'); wg=weights(sv,d,'global')
        def clip(P,X):return np.clip(P,X.min(1)[:,None],X.max(1)[:,None])
        def candidates(X):
            B=X@H; D=hist.predict(X)-B; D0=sources[0].predict(X)-B
            return [clip(B+transform(D,b,q),X) for b,q in ((co.basis,w),(sv,ws),(sv,wg))]+[clip(B+transform(D0,single,w0),X)]
        Bc=clip(u@H,u); B=clip(base,v); pc=candidates(u); pt=candidates(v); aud=audit_transfer(j,Bc,pc,scope=f'{name}/{seed}/{k}/{n}'); stat=audit_transfer(j,Bc,pc,scope=f'{name}/{seed}/{k}/{n}/iid-counterfactual',alpha=.05,outcome_range=(0,1)); out=apply_audit(B,pt,aud)
        seconds=time.perf_counter()-st; xb,yb=X[both],Y[both]; rb=xb@H; db=hist.predict(xb)-rb; wb=directional_weights((yb-rb)@sv,db@sv,g[both],mode='hierarchical',seed=seed)
        preds=[B,clip(hist.predict(v),v),pt[3],pt[1],pt[0],pt[2],out,apply_audit(B,pt,stat),clip(base+transform(hist.predict(v)-base,sv,wb),v)]
        rows.append(dict(name=name,seed=seed,k=k,h=h,n=n,test=len(te),outputs=z.shape[1],nrmse=[float(np.sqrt(np.mean((z-a)**2))/scale) for a in preds],audit=aud.__dict__,stat=stat.__dict__,prep=prep,seconds=seconds,stability=co.stability.tolist()))
    return rows

if __name__=='__main__':
    p=Path(sys.argv[1]); p.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        (p/'controlled.json').write_text(json.dumps(controlled(),indent=2)); rows=[]
        for seed in map(int,sys.argv[2:]):
            for name in TARGETS:
                r=image(name,seed,16,6); rows.extend(r); (p/'images.json').write_text(json.dumps(rows,indent=2,allow_nan=False)); print(seed,name,[(a['n'],[round(x,4) for x in a['nrmse']],a['audit']['selected']) for a in r],flush=True)
