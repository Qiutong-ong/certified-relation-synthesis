"""SECA.19: target-evidence calibrated relation corrections.

Fold-local selection determines candidate direction; a separate labeled target
calibration set controls its magnitude. The exported model is a sparse symbolic
linear combination of the raw and history-aware models. Final test labels are
never passed to this function. This is empirical, not an exactness certificate.
"""
from dataclasses import dataclass
import numpy as np
from .synth import Model, Search
from .continual import _key
from .lawspace import _design
from .compactjoint import CONFIGS, RAW, fold_predictions, _paths
from .atomtransfer import _atoms

@dataclass
class EvidenceTransferResult:
    model: Model
    route: str
    weight: float
    config: tuple
    laws: int
    atoms: int
    fold_sse: np.ndarray


def _model(u,w,bias,laws):
    merged={_key(i):[i,float(a)] for i,a in enumerate(u)}
    for law,weight in zip(laws,w):
        for node,q in law:
            key=_key(node)
            if key not in merged:merged[key]=[node,0.]
            merged[key][1]+=float(weight*q)
    terms=[(n,a) for n,a in merged.values() if a!=0.]
    return Model([n for n,a in terms],np.asarray([a for n,a in terms]),float(bias),np.inf)


def _weight(raw,prior,y):
    # One-dimensional ridge in prediction space, anchored to no transfer.
    # Noise-scaled pseudo observations damp unreliable low-label corrections.
    d=prior-raw;r=y-raw
    with np.errstate(all='ignore'):
        dd=float(d@d); cross=float(d@r); noise=float(r@r)/len(r); denom=dd+2.*noise
    if not np.isfinite([dd,cross,noise,denom]).all() or denom<=0:return 0.
    return float(np.clip(cross/denom,0.,1.))


def propose_evidence_transfer(space,X,y,V,v,*,seed=431,use_history=True,shared_atoms=True):
    s=Search(X,y,V,v);X=s.X[:s.n];V=s.X[s.n:];y=s.y;v=s.v
    if len(space.columns)!=s.d:raise ValueError('schema')
    L,LV,laws,_=_design(space,X,V) if use_history else (np.empty((len(X),0)),np.empty((len(V),0)),(),0)
    laws=list(laws);k=len(laws);atoms=0
    # An atom occurring in multiple accepted law directions is a candidate
    # for coefficient-independent reuse. Keep a small source-only budget.
    if shared_atoms and len(laws)>1:
        count={};mass={}
        for law in laws:
            den=sum(w*w for _,w in law)
            for node,w in law:
                if not isinstance(node,tuple):continue
                key=_key(node);count[key]=count.get(key,0)+1;mass[key]=mass.get(key,0.)+w*w/den
        A,AV,nodes,_=_atoms(laws,X,V)
        order=sorted((i for i,node in enumerate(nodes) if count[_key(node)]>=2),key=lambda i:(-mass[_key(nodes[i])],_key(nodes[i])))[:min(6,max(1,len(y)//8))]
        if order:
            L=np.column_stack((L,A[:,order]));LV=np.column_stack((LV,AV[:,order]));laws.extend(((nodes[i],1.),) for i in order);atoms=len(order)
    configs=CONFIGS if laws else CONFIGS[:len(RAW)];loss=[]
    folds=np.array_split(np.random.default_rng(seed).permutation(len(y)),4)
    for h in folds:
        tr=np.ones(len(y),bool);tr[h]=False
        p=fold_predictions(X[tr],L[tr],y[tr],X[h],L[h],configs)
        loss.append(np.sum((p-y[h,None])**2,axis=0))
    loss=np.asarray(loss);totals=np.where(np.isfinite(loss.sum(0)),loss.sum(0),np.inf)
    if not np.isfinite(totals[:len(RAW)]).any():raise ValueError('unsupported fold loss scale')
    raw=int(np.argmin(totals[:len(RAW)]));j=raw
    if laws:
        # Select the most promising correction on training folds only.
        gain=loss[:,[raw]]-loss;merit=gain.sum(0)+.5*np.minimum(gain.min(0),0.)
        merit[:len(RAW)]=-np.inf;merit[~np.isfinite(merit)]=-np.inf
        if np.isfinite(merit).any():j=int(np.argmax(merit))
    c0=configs[raw];c=configs[j];p=_paths(X,L,y,V,LV,tuple(dict.fromkeys((c0,c))))
    a,u0,w0,b0=p[c0];b,u,w,bias=p[c]
    t=_weight(a,b,v) if j!=raw else 0.
    m=_model(u0+t*(u-u0),w0+t*(w-w0),b0+t*(bias-b0),laws)
    pred=m.predict(V);expected=a+t*(b-a)
    if not np.isfinite(pred).all() or not np.allclose(pred,expected,rtol=1e-8,atol=1e-8*s.scale):
        m=_model(u0,w0,b0,laws);pred=m.predict(V);t=0.
    m.validation=float(np.sqrt(np.mean((pred-v)**2))/s.scale)
    return EvidenceTransferResult(m,'calibrated' if t>0 else 'raw',t,c,k,atoms,loss)
