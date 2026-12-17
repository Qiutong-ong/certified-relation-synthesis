"""SECA.20: cross-task evidence and conditional correction contraction.

Source evidence must be measured on independent tasks, without the law's own
training labels. Target corrections are fitted only on out-of-fold predictions.
This is empirical transfer, not a proof of invariance.
"""
from dataclasses import dataclass
import numpy as np
from .compactjoint import CONFIGS, RAW, fold_predictions, _paths
from .lawspace import _design
from .evidencetransfer import _model
from .domainmodel import DomainGuardedModel

@dataclass
class ConditionalResult:
    model: object
    route: str
    weight: float
    config: tuple
    evidence: float


def splits(n, *, seed=431, groups=None, chronological=False):
    if n < 8: raise ValueError('at least eight labels')
    if chronological and groups is not None: raise ValueError('ambiguous split')
    if chronological:
        blocks=np.array_split(np.arange(n),5)
        return [(np.concatenate(blocks[:i]),blocks[i]) for i in range(1,5) if sum(map(len,blocks[:i]))>=4 and len(blocks[i])]
    if groups is not None:
        groups=np.asarray(groups)
        if groups.shape!=(n,): raise ValueError('group shape')
        units=np.random.default_rng(seed).permutation(np.unique(groups))
        if len(units)<2: raise ValueError('at least two groups')
        hs=[np.flatnonzero(np.isin(groups,g)) for g in np.array_split(units,min(4,len(units)))]
    else: hs=np.array_split(np.random.default_rng(seed).permutation(n),4)
    if not np.array_equal(np.sort(np.concatenate(hs)),np.arange(n)):raise ValueError('invalid group membership')
    out=[(np.setdiff1d(np.arange(n),h),h) for h in hs]
    if min(len(t) for t,h in out)<2:raise ValueError('insufficient training rows in fold')
    return out


def _contract(y, P, raw, evidence):
    """Minimize pooled cross-fitted risk plus evidence-scaled noise penalty.

    A single signed direction per candidate is contracted towards the raw
    solution. A worst-fold surcharge guards against heterogeneous gains.
    """
    d=[p-p[:,[raw]] for p in P]; r=[a-p[:,raw] for a,p in zip(y,P)]
    c=np.array([z.T@e for z,e in zip(d,r)]); q=np.array([np.sum(z*z,axis=0) for z in d]); n=sum(map(len,y))
    noise=sum(e@e for e in r)/n
    penalty=4.*np.exp(-4.*np.clip(evidence,-.5,.5))*noise
    with np.errstate(all='ignore'):
        w=np.clip(c.sum(0)/(q.sum(0)+penalty),0.,1.)
        gain=2*c*w-q*w*w
        merit=gain.sum(0)+.5*np.minimum(0.,gain.min(0))-penalty*w*w
    valid=np.isfinite(merit)&np.isfinite(w)&((gain>0).sum(0)>=max(2,(len(P)+1)//2))
    valid[:len(RAW)]=False;merit[~valid]=-np.inf
    return w,merit


def propose_conditional(space,X,y,*,evidence=0.,mode='conditional',seed=431,groups=None,chronological=False,use_history=True,compiled=True,observation_split=False,_trace=None):
    X=np.asarray(X,float); y=np.asarray(y,float)
    if X.ndim!=2 or X.shape!=(len(y),len(space.columns)) or y.ndim!=1 or not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isfinite(evidence):raise ValueError('invalid observations or evidence')
    if mode not in ('conditional','hard'):raise ValueError('mode')
    with np.errstate(all='ignore'): energy=float(np.sum((y-y.mean())**2))
    if not np.isfinite(energy):raise ValueError('unsupported target scale')
    # Evaluate laws on training rows only. Future covariates cannot change fit.
    L,_,laws,_=_design(space,X,X[:0]) if use_history else (np.empty((len(y),0)),None,(),0)
    cfg=CONFIGS if laws else CONFIGS[:len(RAW)]
    fs=splits(len(y),seed=seed,groups=groups,chronological=chronological)
    from .foldcompile import compiled_predictions
    # SECA.22: choose observation-side split only when it saves dimension.
    # If any fold qualifies, keep all other folds on their original primal path.
    from .splitspace import use_split
    dual=observation_split and any(use_split(X.shape[1],len(t)) for t,h in fs)
    if dual:
        from .splitspace import split_paths
        P=[(split_paths if use_split(X.shape[1],len(t)) else fold_predictions)(X[t],L[t],y[t],X[h],L[h],cfg) for t,h in fs]
    else:
        P=compiled_predictions(X,L,y,[h for _,h in fs],cfg) if compiled and not chronological else None
        if P is None:P=[fold_predictions(X[t],L[t],y[t],X[h],L[h],cfg) for t,h in fs]
    Y=[y[h] for t,h in fs]
    loss=np.array([np.sum((p-a[:,None])**2,axis=0) for p,a in zip(P,Y)]);tot=np.where(np.isfinite(loss.sum(0)),loss.sum(0),np.inf)
    if not np.isfinite(tot[:len(RAW)]).any():raise ValueError('invalid raw loss')
    raw=int(np.argmin(tot[:len(RAW)]));j=raw;t=0.
    if laws:
        if mode=='hard':
            gain=loss[:,[raw]]-loss;merit=gain.sum(0)+.5*np.minimum(gain.min(0),0.);merit[:len(RAW)]=-np.inf;merit[(gain>0).sum(0)<2]=-np.inf;merit[~np.isfinite(merit)]=-np.inf;w=np.ones(len(cfg))
        else:w,merit=_contract(Y,P,raw,evidence)
        k=int(np.argmax(merit))
        if merit[k]>.002*energy:j=k;t=float(w[k])
    if _trace is not None:
        _trace.update(folds=fs, predictions=P, labels=Y, raw=raw, selected=j, weight=t, laws=laws, design=L)
    c0,c=cfg[raw],cfg[j]
    cc=tuple(dict.fromkeys((c0,c)))
    if observation_split and use_split(X.shape[1],len(y)):
        from .splitspace import split_paths
        paths=split_paths(X,L,y,X[:0],L[:0],cc,coefficients=True)
    else:paths=_paths(X,L,y,X[:0],L[:0],cc)
    _,u0,a0,b0=paths[c0];_,u,a,b=paths[c]
    base=_model(u0,a0,b0,laws)
    if t==0:return ConditionalResult(base,'raw',0.,c0,float(evidence))
    m=_model(u0+t*(u-u0),a0+t*(a-a0),b0+t*(b-b0),laws)
    m=DomainGuardedModel(m.nodes,m.weights,m.bias,m.validation,base)
    return ConditionalResult(m,'contracted' if mode=='conditional' else 'prior',t,c,float(evidence))


def audit_gain(space,X,y,T,z,**kwargs):
    """Measure historical transfer on an independent assessment partition."""
    base=propose_conditional(space,X,y,use_history=False,mode='hard',**kwargs).model
    prior=propose_conditional(space,X,y,mode='hard',**kwargs).model
    a=np.sum((base.predict(T)-z)**2); b=np.sum((prior.predict(T)-z)**2)
    return float(np.clip((a-b)/max(a,1e-30),-.5,.5)) if np.isfinite([a,b]).all() else -.5
