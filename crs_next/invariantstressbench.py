"""Noisy asymmetric environments; rotated directions are not provided to learner."""
import json,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import consensus_basis,source_basis,directional_weights,audit_transfer,apply_audit

def run():
    out=[]
    for seed in range(60):
        rng=np.random.default_rng(37100+seed);p=12;V=np.linalg.qr(rng.normal(size=(p,p)))[0];F=rng.normal(size=(128,p));X=rng.normal(size=(24,p));C=rng.normal(size=(24,p));T=rng.normal(size=(1024,p));
        for k in (3,6,9):
            # 3:1 source imbalance, finite noise, stable source slopes not identical.
            s=np.ones((4,p));s[-1,k:]=-1;s[:,:k]+=rng.normal(scale=.1,size=(4,k));s[:,k:]+=rng.normal(scale=.15,size=(4,p-k));mu=s.mean(0)
            A=np.array([(F*v)@V.T+rng.normal(scale=.25,size=F.shape) for v in s]);co=consensus_basis(A);sv=source_basis(A.mean(0));theta=np.r_[np.ones(k),-np.ones(p-k)]
            y=(X*theta)@V.T+rng.normal(scale=.65,size=X.shape);z=(C*theta)@V.T+rng.normal(scale=.65,size=C.shape);t=(T*theta)@V.T+rng.normal(scale=.65,size=T.shape);D=(X*mu)@V.T;Dc=(C*mu)@V.T;Dt=(T*mu)@V.T
            def model(b,mode,prior):
                w=directional_weights(y@b,D@b,None,mode=mode)*prior
                return lambda d:((d@b)*w)@b.T
            global_=model(sv,'global',1);var=model(sv,'hierarchical',1);inv=model(co.basis,'hierarchical',co.stability);unshrunk=model(co.basis,'hierarchical',1);f=[global_,var,inv,unshrunk];a=audit_transfer(z,np.zeros_like(z),[g(Dc) for g in f],scope=f'asym-{seed}-{k}');q=[g(Dt) for g in f];preds=[np.zeros_like(t),Dt,*q,apply_audit(np.zeros_like(t),q,a)];ids=np.argsort(-co.stability)[:k];overlap=float(np.linalg.norm(V[:,:k].T@co.basis[:,ids])**2/k)
            out.append(dict(seed=seed,k=k,overlap=overlap,rmse=[float(np.sqrt(np.mean((t-r)**2))) for r in preds],audit=a.__dict__))
    return out
if __name__=='__main__':
    with threadpool_limits(limits=1):Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,allow_nan=False))
