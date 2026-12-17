"""SECA.18: compiled joint prior solver for low-label target tasks.

Complete source laws form a compact adaptive regularization space. Different
source laws can jointly contribute with different signs; source expressions are
never interpreted as target truth. Raw and prior paths share fold sufficient
statistics. All hyperparameters are selected on target training folds.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .synth import Search, Model
from .continual import _key
from .lawspace import _design

RAW=(.001,.01,.1,1.,10.)
# The raw penalty and law penalty are independent, allowing the learned
# direction to dominate when small labeled target samples support it.
BASE=(.01,.1,1.,10.)
LAW=(.001,.01,.1,1.,10.)
CONFIGS=tuple((r,np.inf) for r in RAW)+tuple((r,l) for r in BASE for l in LAW)

@dataclass
class CompactJointResult:
    model: Model
    route: str
    config: tuple
    fold_sse: np.ndarray
    laws: int


def _paths(B,A,y,V,W,configs):
    n=len(y); bm=B.mean(0); bs=np.maximum(B.std(0),1e-12); am=A.mean(0); ass=np.maximum(A.std(0),1e-12); ym=float(y.mean()); r=y-ym
    if not all(np.isfinite(q).all() for q in (bm,bs,am,ass,r)): raise ValueError("unsupported fold statistics")
    b=(B-bm)/bs; bv=(V-bm)/bs; a=(A-am)/ass; av=(W-am)/ass
    G=b.T@b; f=b.T@r; C=b.T@a; M=a.T@a; g=a.T@r
    out={}
    for base in dict.fromkeys(c[0] for c in configs):
        cc=[c for c in configs if c[0]==base]; fac=cho_factor(G+n*base*np.eye(b.shape[1])); w=cho_solve(fac,f)
        # A positive infinite law penalty fixes every law coefficient to zero.
        # Preserve the original path for unusual scales/nonfinite intermediates.
        if (a.shape[1] and all(c[1]==np.inf for c in cc)
                and .001<=base<=10. and np.isfinite(w).all()
                and np.max(np.abs(w),initial=0.)<1e100
                and np.max(np.abs(g),initial=0.)<1e100
                and all(np.isfinite(v).all() for v in (G,C,M,g))):
            weights=np.zeros((a.shape[1],len(cc)))
            raw=np.broadcast_to(w[:,None],(len(w),len(cc))).copy()
            pred=ym+bv@raw+av@weights
            for j,c in enumerate(cc):
                u=raw[:,j]/bs; v=weights[:,j]/ass; bias=float(ym-bm@u-am@v); out[c]=(pred[:,j],u,v,bias)
            continue
        H=cho_solve(fac,C)
        S=M-C.T@H; t=g-C.T@w
        if a.shape[1]:
            e,U=np.linalg.eigh((S+S.T)*.5); e=np.maximum(e,0.); proj=U.T@t
            weights=U@(proj[:,None]/(e[:,None]+n*np.array([c[1] for c in cc])[None,:]))
        else: weights=np.empty((0,len(cc)))
        raw=w[:,None]-H@weights; pred=ym+bv@raw+av@weights
        for j,c in enumerate(cc):
            u=raw[:,j]/bs; v=weights[:,j]/ass; bias=float(ym-bm@u-am@v); out[c]=(pred[:,j],u,v,bias)
    return out


def fold_predictions(B,A,y,V,W,configs):
    """Shared raw eigensystem, batched Schur eigensystems, predictions only.

    Equivalent to _paths for the same configs in exact arithmetic. No
    coefficients or Model instances are exported for internal folds.
    """
    n=len(y); bm=B.mean(0); bs=np.maximum(B.std(0),1e-12); am=A.mean(0); ass=np.maximum(A.std(0),1e-12); ym=float(y.mean()); r=y-ym
    if not all(np.isfinite(q).all() for q in (bm,bs,am,ass,r)): raise ValueError("unsupported fold statistics")
    b=(B-bm)/bs; bv=(V-bm)/bs; a=(A-am)/ass; av=(W-am)/ass
    bases=np.array(tuple(dict.fromkeys(c[0] for c in configs))); G=b.T@b
    e,U=np.linalg.eigh((G+G.T)*.5); e=np.maximum(e,0.)
    C=b.T@a; f=b.T@r; g=a.T@r; M=a.T@a
    # All raw anchor strengths share a single spectral basis.
    rhs=U.T@np.column_stack((f,C)); sol=U[None,:,:]@(rhs[None,:,:]/(e[None,:,None]+n*bases[:,None,None]))
    raw=sol[:,:,0]; H=sol[:,:,1:]; base_pred=ym+bv@raw.T
    pred=np.empty((len(V),len(configs))); lookup={q:i for i,q in enumerate(bases)}
    if a.shape[1]:
        S=M[None,:,:]-C.T[None,:,:]@H; eig,Q=np.linalg.eigh((S+S.transpose(0,2,1))*.5); eig=np.maximum(eig,0.)
        t=g[None,:]-raw@C; proj=(Q.transpose(0,2,1)@t[:,:,None])[:,:,0]
        for base,i in lookup.items():
            ids=[j for j,c in enumerate(configs) if c[0]==base]; lam=np.asarray([configs[j][1] for j in ids]); w=Q[i]@(proj[i,:,None]/(eig[i,:,None]+n*lam[None,:])); pred[:,ids]=base_pred[:,i,None]+(av-bv@H[i])@w
    else:
        for j,c in enumerate(configs): pred[:,j]=base_pred[:,lookup[c[0]]]
    return pred


def propose_compact_joint(space,X,y,V,v,*,seed=431,use_history=True,compiled_folds=False,guard_domains=False):
    """Four-fold target selection; no validation-label influence on predictions."""
    s=Search(X,y,V,v); X=s.X[:s.n]; V=s.X[s.n:]; y=s.y; v=s.v
    if s.d!=len(space.columns): raise ValueError('schema')
    A,AV,laws,_=_design(space,X,V) if use_history else (np.empty((len(X),0)),np.empty((len(V),0)),(),0)
    configs=CONFIGS if len(laws) else CONFIGS[:len(RAW)]
    folds=np.array_split(np.random.default_rng(seed).permutation(len(y)),4)
    if compiled_folds:
        from .foldcompile import compiled_fold_sse
        loss=compiled_fold_sse(X,A,y,folds,configs)
    else:
        losses=[]
        for h in folds:
            tr=np.ones(len(y),bool);tr[h]=False
            path=fold_predictions(X[tr],A[tr],y[tr],X[h],A[h],configs)
            losses.append(np.sum((path-y[h,None])**2,axis=0))
        loss=np.asarray(losses)
    totals=loss.sum(0); totals=np.where(np.isfinite(totals),totals,np.inf)
    # Only switch to transfer if its training-fold gain is both material and
    # present in at least half of the folds. Baseline grid is always included.
    if not np.isfinite(totals[:len(RAW)]).any(): raise ValueError("unsupported fold loss scale")
    raw=int(np.argmin(totals[:len(RAW)])); j=raw
    if len(laws):
        gain=loss[:,[raw]]-loss; merit=gain.sum(0)+.5*np.minimum(gain.min(0),0.)
        merit[:len(RAW)]=-np.inf; merit[(gain>0).sum(0)<2]=-np.inf; merit[~np.isfinite(merit)]=-np.inf
        k=int(np.argmax(merit))
        if merit[k]>.002*np.sum((y-y.mean())**2): j=k
    if compiled_folds:
        energy=float(np.sum((y-y.mean())**2)); tol=1e-9*max(energy,1e-30)
        raw_scores=np.sort(totals[:len(RAW)])
        ambiguous=raw_scores[1]-raw_scores[0]<=tol
        if len(laws):
            valid=np.sort(merit[np.isfinite(merit)])
            ambiguous=ambiguous or bool(np.any(np.abs(gain[:,len(RAW):])<=tol)) or bool(len(valid) and abs(valid[-1]-.002*energy)<=tol) or bool(len(valid)>1 and valid[-1]-valid[-2]<=tol)
        if ambiguous:
            return propose_compact_joint(space,X,y,V,v,seed=seed,use_history=use_history,compiled_folds=False,guard_domains=guard_domains)
    c=configs[j]; pred,u,w,bias=_paths(X,A,y,V,AV,(c,))[c]
    merged={_key(i):[i,float(u[i])] for i in range(s.d)}
    for law,weight in zip(laws,w):
        for node,q in law:
            key=_key(node)
            if key not in merged: merged[key]=[node,0.]
            merged[key][1]+=float(weight*q)
    m=Model([n for n,a in merged.values() if a!=0.],np.array([a for n,a in merged.values() if a!=0.]),bias,np.inf)
    p=m.predict(V)
    if not np.isfinite(p).all() or not np.allclose(p,pred,rtol=1e-8,atol=1e-8*s.scale):
        if not use_history: raise ValueError('cold model replay failed')
        m=space.propose_quotient(X,y,V,v,seed=seed).model
        if guard_domains:
            from .domainmodel import DomainGuardedModel
            rc=configs[raw];_,ru,_,rb=_paths(X,A,y,V,AV,(rc,))[rc]
            m=DomainGuardedModel(m.nodes,m.weights,m.bias,m.validation,Model(list(range(s.d)),ru,rb,np.inf))
        return CompactJointResult(m,'fallback',c,loss,len(laws))
    m.validation=float(np.sqrt(np.mean((p-v)**2))/s.scale)
    if guard_domains and np.isfinite(c[1]):
        from .domainmodel import DomainGuardedModel
        rc=configs[raw];_,ru,_,rb=_paths(X,A,y,V,AV,(rc,))[rc]
        fallback=Model(list(range(s.d)),ru,rb,np.inf)
        m=DomainGuardedModel(m.nodes,m.weights,m.bias,m.validation,fallback)
    return CompactJointResult(m,'prior' if np.isfinite(c[1]) else 'raw',c,loss,len(laws))
