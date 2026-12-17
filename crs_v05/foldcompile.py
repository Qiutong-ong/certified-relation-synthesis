"""SECA.19: compile equal-sized independent CV folds into shared batched algebra.

No statistics are pooled across folds. Each fold retains its own scaling,
center, eigensystem, and holdout loss. Uneven folds use the reference path.
"""
import numpy as np
from .compactjoint import fold_predictions


def _reference(B,A,y,folds,configs):
    losses=[]
    for h in folds:
        tr=np.ones(len(y),bool);tr[h]=False
        p=fold_predictions(B[tr],A[tr],y[tr],B[h],A[h],configs)
        losses.append(np.sum((p-y[h,None])**2,axis=0))
    return np.asarray(losses)


def compiled_predictions(B,A,y,folds,configs):
    """Return batched holdout predictions, or None if reference required."""
    if len(set(map(len,folds)))!=1 or len(y)>4096:
        return None
    hi=np.stack(folds);ti=np.stack([np.flatnonzero(~np.isin(np.arange(len(y)),h)) for h in folds]);n=ti.shape[1]
    b=B[ti];bv=B[hi];a=A[ti];av=A[hi];r=y[ti];ym=r.mean(1);r=r-ym[:,None]
    bm=b.mean(1);bs=np.maximum(b.std(1),1e-12);am=a.mean(1);ass=np.maximum(a.std(1),1e-12)
    b=(b-bm[:,None,:])/bs[:,None,:];bv=(bv-bm[:,None,:])/bs[:,None,:];a=(a-am[:,None,:])/ass[:,None,:];av=(av-am[:,None,:])/ass[:,None,:]
    if not all(np.isfinite(q).all() for q in (b,bv,a,av,r)):
        return None
    bt=b.transpose(0,2,1);at=a.transpose(0,2,1);G=bt@b;C=bt@a;M=at@a;f=bt@r[:,:,None];g=at@r[:,:,None]
    bases=np.array(tuple(dict.fromkeys(c[0] for c in configs)));lookup={q:i for i,q in enumerate(bases)};ids=np.array([lookup[c[0]] for c in configs])
    e,U=np.linalg.eigh((G+G.transpose(0,2,1))*.5);e=np.maximum(e,0.)
    rhs=U.transpose(0,2,1)@np.concatenate((f,C),axis=2)
    sol=U[:,None,:,:]@(rhs[:,None,:,:]/(e[:,None,:,None]+n*bases[None,:,None,None]))
    raw=sol[:,:,:,0];H=sol[:,:,:,1:];p=ym[:,None,None]+bv@raw.transpose(0,2,1);pred=p[:,:,ids]
    if A.shape[1]:
        S=M[:,None,:,:]-C.transpose(0,2,1)[:,None,:,:]@H
        eig,Q=np.linalg.eigh((S+S.transpose(0,1,3,2))*.5);eig=np.maximum(eig,0.)
        t=g[:,None,:,:]-C.transpose(0,2,1)[:,None,:,:]@raw[:,:,:,None]
        proj=Q.transpose(0,1,3,2)@t
        lambdas=np.array([c[1] for c in configs]);w=Q[:,ids,:,:]@(proj[:,ids,:,:]/(eig[:,ids,:,None]+n*lambdas[None,:,None,None]))
        # The residualized held-out law space depends on the raw penalty,
        # not the law penalty. Build it once per base instead of per config.
        if A.shape[1]>=16 and len(y)>=128 and len(ids)>len(bases):
            v=av[:,None,:,:]-bv[:,None,:,:]@H
            v=v[:,ids,:,:]
        else:
            v=av[:,None,:,:]-bv[:,None,:,:]@H[:,ids,:,:]
        pred=pred+(v@w)[:,:,:,0].transpose(0,2,1)
    if not np.isfinite(pred).all():return None
    return pred


def compiled_fold_sse(B,A,y,folds,configs):
    pred=compiled_predictions(B,A,y,folds,configs)
    if pred is None:return _reference(B,A,y,folds,configs)
    loss=np.sum((pred-y[np.stack(folds)][:,:,None])**2,axis=1)
    if not np.isfinite(loss).all():return _reference(B,A,y,folds,configs)
    return loss
