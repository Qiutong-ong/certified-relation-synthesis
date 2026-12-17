"""Learn a compact residual relation, using disjoint train rows for transfer.

The incumbent has used all training rows and validation-based selection. The
transfer and validation gates are empirical regularizers, not certificates of
out-of-distribution prediction. No test data or test labels enter this module.
"""
import numpy as np
from .synth import Model, cost, value
from .structure import _axis, _directions


def _sparse_directions(z, residual):
    # Learn direction on the discovery rows only. Shrink its support before
    # building any expression. Re-normalize on the same discovery rows.
    result=[]
    for axis in _directions(z, residual, residual):
        order=np.argsort(-np.abs(axis), kind='stable')
        for k in sorted({min(len(axis),2),min(len(axis),4)}):
            a=np.zeros_like(axis); a[order[:k]]=axis[order[:k]]
            norm=np.linalg.norm(z@a)/np.sqrt(len(z))
            if not np.isfinite(norm) or norm<=1e-12: continue
            a/=norm
            if not any(np.linalg.norm(z@(a-b))<.05*np.sqrt(len(z)) for b in result):
                result.append(a)
    return result


def _transfer(z, r, a, b):
    """Train a centered single-term correction on one fold, score the other."""
    def fit(i):
        x=z[i]; y=r[i]; mx=x.mean(); my=y.mean(); v=x-mx
        energy=v@v
        if energy<=1e-14: return None
        # Ridge is scaled by the feature's own energy; no scale dependence.
        w=float(v@(y-my)/(1.05*energy))
        return w, float(my-w*mx)
    p,q=fit(a),fit(b)
    if p is None or q is None or p[0]*q[0]<=0: return -np.inf
    gains=[]
    for (w,c),i in ((p,b),(q,a)):
        # Score the complete correction, including the source-fold intercept,
        # on the opposite fold; require both directions to help.
        old=r[i]**2
        new=(r[i]-w*z[i]-c)**2
        gains.append(float((old-new).sum()))
    return min(gains)*2


def evolve_compact(s):
    base=s.best[1]
    if s.n<48 or s.d<2 or base.validation<1e-9: return
    X=s.X[:s.n]; scale=X.std(0)
    ids=np.flatnonzero(np.isfinite(scale)&(scale>1e-12))
    if len(ids)<2: return
    mean=X[:,ids].mean(0); Z=(X[:,ids]-mean)/scale[ids]
    pred=base.predict(s.X); r=s.y-pred[:s.n]
    if not np.isfinite(Z).all() or not np.isfinite(r).all(): return
    perm=np.random.default_rng(3817).permutation(s.n)[:2048]
    a,b=perm[::2],perm[1::2]
    if np.linalg.norm(r)<1e-10*s.scale: return
    # Two discovery views. Fit the direction from one view; demand a positive
    # two-way transfer of its slope, then compare candidates on training only.
    best=None
    for i in (a,b):
        for direction in _sparse_directions(Z[i],r[i]):
            axis=_axis(ids,mean,scale[ids],direction)
            x=Z@direction
            for node,z in ((axis,x),(('^',axis,2.0),x*x),
                           (('abs',('-',axis,float(np.median(x[i])))),abs(x-np.median(x[i])))):
                size=cost(node)+2
                if size>36 or not np.isfinite(z).all(): continue
                gain=_transfer(z,r,a,b)
                if not np.isfinite(gain) or gain<=0: continue
                # Rank by transferred gain per unit of added expression cost.
                key=(gain/np.sqrt(size),-size)
                if best is None or key>best[0]: best=(key,node)
    if best is None: return
    node=best[1]; z=value(node,s.X); x=z[:s.n]; m=x.mean(); v=x-m
    energy=v@v
    if not np.isfinite(z).all() or energy<=1e-14: return
    w=float(v@(r-r.mean())/(1.05*energy))
    # One train-selected candidate, no validation search over a large library.
    model=Model(list(base.nodes)+[node],np.r_[base.weights,w],
                base.bias+float(r.mean()-w*m),0.)
    old=((pred[s.n:]-s.v)/s.scale)**2
    loss=((model.predict(s.X[s.n:])-s.v)/s.scale)**2
    if not np.isfinite(loss).all(): return
    diff=old-loss
    if diff.mean()<=max(.03*old.mean(),diff.std(ddof=1)/np.sqrt(len(diff))): return
    model.validation=float(np.sqrt(loss.mean()))
    s.best=((round(model.validation,10),sum(map(cost,model.nodes))+2*len(model.nodes),model.validation),model)
