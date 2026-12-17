"""Conditional spectral learning over persistent relation operands.

The raw-feature ridge fit is the anchor. Historical operands supply a joint
conditional innovation subspace, with a full regularization path evaluated
from one eigendecomposition per fold. Held-out fold labels select the path;
external validation labels only score the exported proposal. Empirical only.
"""
from dataclasses import dataclass
import numpy as np
from .continual import _Values, _fit
from .synth import Search, Model

# Precommitted grid, strongest regularization first; infinity = no transfer.
PENALTIES = (np.inf, 10., 1., .1, .01, .001)


def _path(B, A, y, BV, AV, penalties=PENALTIES, base_ridge=.01):
    """Return predictions, raw slopes, innovation slopes and intercepts.

    Minimizes ||y-Bw-Av||^2+n*base_ridge*||w||^2+n*lambda*||v||^2,
    with each block standardized on fit rows and unpenalized intercept.
    """
    n=len(y); ym=float(y.mean()); yr=y-ym
    bm=B.mean(0); bs=np.maximum(B.std(0),1e-12)
    b=(B-bm)/bs; bv=(BV-bm)/bs
    am=A.mean(0); ass=np.maximum(A.std(0),1e-12)
    a=(A-am)/ass; av=(AV-am)/ass
    gram=b.T@b+base_ridge*n*np.eye(b.shape[1])
    sol=np.linalg.solve(gram,b.T@np.column_stack((yr,a)))
    w=sol[:,0]; h=sol[:,1:]
    v=np.zeros((a.shape[1],len(penalties)))
    if a.shape[1]:
        schur=a.T@a-(a.T@b)@h
        eig,U=np.linalg.eigh((schur+schur.T)*.5)
        # Positive semidefinite in exact arithmetic; clip cancellation noise.
        eig=np.maximum(eig,0.)
        t=U.T@(a.T@(yr-b@w))
        lam=np.asarray(penalties)*n
        v=U@(t[:,None]/(eig[:,None]+lam[None,:]))
    wb=(w[:,None]-h@v); prediction=ym+bv@wb+av@v
    wb=wb/bs[:,None]; wa=v/ass[:,None]
    bias=ym-bm@wb-am@wa
    return prediction,wb,wa,bias


def _moment_cv(B,A,y,folds,penalties=PENALTIES,base_ridge=.01):
    """Exact-in-arithmetic fold loss from additive centered sufficient statistics.

    Each row contributes to just one held-out block. Fold training moments are
    sums of the other blocks. The common conditioning transform is inverted
    by fold-local centering/scaling, so it does not change the fitted models.
    The intercept is included in the held-out quadratic loss.
    """
    Z=np.column_stack((B,A)); mean=Z.mean(0); scale=np.maximum(Z.std(0),1e-12)
    # Center first to avoid catastrophic cancellation in raw moments.
    Z=(Z-mean)/scale; Y=y-y.mean(); P=np.column_stack((Z,Y)); d=B.shape[1]; k=Z.shape[1]
    blocks=[(len(h),P[h].sum(0),P[h].T@P[h]) for h in folds]
    losses=[]
    for i,(nh,sh,gh) in enumerate(blocks):
        n,st,gt=0,np.zeros(k+1),np.zeros((k+1,k+1))
        for j,(m,s,g) in enumerate(blocks):
            if i!=j: n+=m; st+=s; gt+=g
        mu=st/n; C=gt-n*np.outer(mu,mu)
        sd=np.maximum(np.sqrt(np.maximum(np.diag(C)[:k],0.)/n),1e-12/scale)
        G=C[:k,:k]/sd[:,None]/sd[None,:]; f=C[:k,k]/sd
        sol=np.linalg.solve(G[:d,:d]+base_ridge*n*np.eye(d),np.column_stack((f[:d],G[:d,d:])))
        w=sol[:,0]; H=sol[:,1:]
        Schur=G[d:,d:]-G[d:,:d]@H
        eig,U=np.linalg.eigh((Schur+Schur.T)*.5)
        t=U.T@(f[d:]-G[d:,:d]@w)
        a=U@(t[:,None]/(np.maximum(eig,0.)[:,None]+n*np.asarray(penalties)[None,:]))
        coef=np.vstack((w[:,None]-H@a,a))/sd[:,None]
        # Held-out centered moments about the fit-fold mean, not hold mean.
        M=gh-np.outer(sh,mu)-np.outer(mu,sh)+nh*np.outer(mu,mu)
        v=np.vstack((coef,-np.ones((1,len(penalties)))))
        loss=np.einsum('ij,ij->j',v,M@v)
        losses.append(loss)
    return np.asarray(losses)


@dataclass
class InnovationResult:
    model: Model
    penalty: float
    history_columns: int
    fold_sse: np.ndarray
    route: str


def propose_innovation(space,X,y,V,v,*,seed=431, moments=True):
    """Learn transfer strength, not a sequence of individually ranked operands.

    History may be ignored completely. No test or external validation labels
    are used for model/penalty selection. No claims of prospective coverage.
    """
    s=Search(X,y,V,v); X=s.X[:s.n]; V=s.X[s.n:]; y=s.y; v=s.v
    if s.d!=len(space.columns): raise ValueError('schema')
    nodes=[]; cols=[]; c=_Values(X); cv=_Values(V); val=[]
    for node in space.nodes:
        a=c.get(node); b=cv.get(node)
        if np.isfinite(a).all() and np.isfinite(b).all() and max(np.max(np.abs(a)),np.max(np.abs(b)))<1e15 and a.std()>1e-12:
            nodes.append(node); cols.append(a); val.append(b)
    A=np.column_stack(cols) if cols else np.empty((len(X),0))
    AV=np.column_stack(val) if val else np.empty((len(V),0))
    folds=np.array_split(np.random.default_rng(seed).permutation(len(y)),3)
    loss=[]
    if nodes:
        if moments:
            loss=_moment_cv(X,A,y,folds)
        # Near-zero losses can suffer cancellation in a quadratic form.
        # Direct fold prediction is the reference path in that case.
        if not moments or not np.isfinite(loss).all() or np.min(loss)<=1e-12*max(np.sum((y-y.mean())**2),1e-30):
            loss=[]
            for hold in folds:
                tr=np.ones(len(y),bool); tr[hold]=False
                pred,*_=_path(X[tr],A[tr],y[tr],X[hold],A[hold])
                loss.append(np.sum((pred-y[hold,None])**2,axis=0))
            loss=np.asarray(loss)
        improvement=loss[:,[0]]-loss
        # Require positive improvement in two folds and a small net margin.
        merit=improvement.sum(0)+np.minimum(0,improvement.min(0))
        merit[(improvement>0).sum(0)<2]=-np.inf
        merit[0]=0.
        j=int(np.argmax(merit))
        if merit[j]<=.002*np.sum((y-y.mean())**2): j=0
    else:
        loss=np.empty((0,len(PENALTIES))); j=0
    penalty=PENALTIES[j]
    if j==0:
        m=_fit(list(range(s.d)),X,y)
    else:
        _,w,a,bias=_path(X,A,y,V,AV,(penalty,))
        m=Model(list(range(s.d))+nodes,np.r_[w[:,0],a[:,0]],float(bias[0]),np.inf)
    p=m.predict(V); m.validation=float(np.linalg.norm(p-v)/np.sqrt(len(v))/s.scale) if np.isfinite(p).all() else np.inf
    return InnovationResult(m,penalty,len(nodes),loss,'raw' if j==0 else 'innovation')
