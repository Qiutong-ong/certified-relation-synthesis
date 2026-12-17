"""Residual-driven representation learning in the ordinary expression space.

Learn a new coordinate system from training data, not from validation labels.
This is empirical model selection, not a proof of generalization.
"""
import numpy as np
from .synth import Model, cost, value
from .stable import feature_matrix


def _axis(ids, mean, scale, direction):
    """Export a balanced expression tree for an affine learned coordinate."""
    w = direction / scale
    nodes = [("*", int(i), float(a)) for i, a in zip(ids,w) if a != 0]
    while len(nodes)>1:
        nodes = [("+", nodes[i], nodes[i+1]) if i+1<len(nodes) else nodes[i]
                 for i in range(0,len(nodes),2)]
    return ("-", nodes[0], float(w@mean))


def _directions(X, y, residual):
    """Whiten only supported directions; derive first/second-order contrasts."""
    U, d, Vt = np.linalg.svd(X, full_matrices=False)
    if not len(d) or d[0] == 0:
        return []
    keep = d > d[0]*1e-7
    # Regularized whitening retains weak directions without amplifying them.
    W = Vt[keep].T / np.sqrt(d[keep]**2/len(X) + .05)
    z = X@W
    axes = []
    targets = (y-y.mean(),) if np.array_equal(y, residual) else (y-y.mean(), residual-residual.mean())
    for target in targets:
        if np.linalg.norm(target) <= 1e-12:
            continue
        first = z.T@target
        if np.linalg.norm(first)>1e-12:
            axes.append(W@first)
        # A signed residual covariance proposes axes along which unresolved
        # curvature is concentrated. This creates a new feature, not merely
        # a coefficient on a pre-existing axis.
        cov = z.T@(z*target[:,None])
        ev, vec = np.linalg.eigh(cov)
        for k in np.argsort(-abs(ev))[:2]:
            axes.append(W@vec[:,k])
    out=[]
    for a in axes:
        norm=np.linalg.norm(X@a)/np.sqrt(len(X))
        if not np.isfinite(norm) or norm<=1e-12:
            continue
        a=a/norm
        a*=np.sign(a[np.argmax(abs(a))])
        if not any(np.linalg.norm(X@(a-b)) <= .05*np.sqrt(len(X)) for b in out):
            out.append(a)
    return out


def evolve(s):
    """Propose a few new coordinates; learn one residual correction.

    Candidate construction and ridge fit see training labels only. The incumbent
    was previously selected using validation, so the guard is descriptive.
    Retain the incumbent unless the actual exported predictor clears it.
    """
    base = s.best[1]
    if s.n < 24 or s.d < 2 or base.validation < 1e-9:
        return
    X=s.X[:s.n]; scale=X.std(0)
    ids=np.flatnonzero(np.isfinite(scale)&(scale>1e-12))
    if len(ids)<2:
        return
    mean=X[:,ids].mean(0); Z=(X[:,ids]-mean)/scale[ids]
    if not np.isfinite(Z).all():
        return
    pred=base.predict(s.X); r=s.y-pred[:s.n]
    if not np.isfinite(r).all() or np.linalg.norm(r)<1e-10*s.scale:
        return
    # Bound cost even when a stream contains many samples.
    idx=np.random.default_rng(7429).permutation(s.n)[:2048]
    directions=_directions(Z[idx],s.y[idx],r[idx])
    terms=[]
    for direction in directions:
        axis=_axis(ids,mean,scale[ids],direction)
        vals=value(axis,X)
        terms.extend([axis, ("^",axis,2.0)])
        for knot in np.unique(np.quantile(vals,[.2,.5,.8])):
            terms.append(("abs",("-",axis,float(knot))))
    if not terms:
        return
    F=feature_matrix(terms,s.X).T
    m=F[:s.n].mean(0); sd=F[:s.n].std(0)
    ok=np.isfinite(F).all(0)&(sd>1e-10)
    if not ok.any():
        return
    terms=[t for t,k in zip(terms,ok) if k]; m=m[ok]; sd=sd[ok]
    F=(F[:,ok]-m)/sd
    # Ridge correction is intentionally conservative: learned coordinates are
    # selected from training residuals and hence can overfit.
    U,D,Vt=np.linalg.svd(F[:s.n],full_matrices=False)
    target=U.T@(r-r.mean())
    old=((pred[s.n:]-s.v)/s.scale)**2
    best=None
    for lam in (.03,.3,3.):
        coef=Vt.T@(D*target/(D*D+s.n*lam))
        for step in (.5,1.):
            w=step*coef/sd
            bias=base.bias+float(step*r.mean()-w@m)
            model=Model(list(base.nodes)+terms,np.r_[base.weights,w],bias,0.)
            loss=((model.predict(s.X[s.n:])-s.v)/s.scale)**2
            if not np.isfinite(loss).all():
                continue
            diff=old-loss
            if diff.mean() <= max(.03*old.mean(),diff.std(ddof=1)/np.sqrt(len(diff))):
                continue
            e=float(np.sqrt(loss.mean()))
            if best is None or e<best.validation:
                model.validation=e; best=model
    if best is not None:
        s.best=((round(best.validation,10),sum(map(cost,best.nodes))+2*len(best.nodes),best.validation),best)
