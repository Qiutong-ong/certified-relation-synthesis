"""SECA.19: source-law decomposition and fold-local metric transfer.

Separate reusable nonlinear atoms from source-specific coefficient ratios.
The historical metric is a mixture of complete law directions and diagonal
atom directions, with strictly target-training-fold scaling and selection.
"""
from dataclasses import dataclass
import numpy as np
from .synth import Model, Search, value
from .continual import _key
from .lawspace import _design
from .compactjoint import CONFIGS, RAW, fold_predictions, _paths

RATIOS=(.1,1.,10.)
MIXES=(0., .5, 1.) # atom fraction; 1 is atom-only
PENALTIES=(.01,.1,1.)
ATOM_CONFIGS=tuple((m,r,l) for m in MIXES for r in RATIOS for l in PENALTIES if m>0)

@dataclass
class AtomTransferResult:
    model: Model
    route: str
    config: tuple
    fold_sse: np.ndarray
    laws: int
    atoms: int


def _atoms(laws,X,V):
    nodes={}; mass={}
    for law in laws:
        den=sum(w*w for _,w in law)
        if not np.isfinite(den) or den<=0: continue
        for node,w in law:
            if not isinstance(node,tuple): continue
            k=_key(node);nodes[k]=node;mass[k]=mass.get(k,0.)+w*w/den
    both=np.vstack((X,V));cols=[];chosen=[];weights=[]
    for k in sorted(nodes):
        with np.errstate(all='ignore'):
            z=value(nodes[k],both)
            if np.ndim(z)!=1 or not np.isfinite(z).all() or np.max(np.abs(z))>=1e15 or np.std(z[:len(X)])<=1e-12:continue
        cols.append(z);chosen.append(nodes[k]);weights.append(mass[k])
    Z=np.column_stack(cols) if cols else np.empty((len(both),0))
    w=np.array(weights)
    if len(w): w=np.sqrt(w/np.mean(w))
    return Z[:len(X)],Z[len(X):],chosen,w


def _standard(train,other):
    mean=train.mean(0);scale=np.maximum(train.std(0),1e-12)
    a=(train-mean)/scale; b=(other-mean)/scale
    if not all(np.isfinite(q).all() for q in (a,b,mean,scale)):raise ValueError('unsupported atom statistics')
    return a,b,mean,scale


def _metric_paths(B,L,A,y,V,W,T,weights,configs,export=False):
    b,bv,bm,bs=_standard(B,V);l,lv,lm,ls=_standard(L,W);a,av,am,ass=_standard(A,T)
    r=y-y.mean();n=len(y);out=[];lookup={}
    # A single spectrum serves all shrinkage strengths of a metric. Use the
    # smaller primal/dual space and transfer the solution back to atoms.
    for mix,ratio,alpha in configs:
        key=(mix,ratio)
        if key not in lookup:
            wl=np.sqrt(ratio*(1-mix)); wa=np.sqrt(ratio*mix)*weights
            Z=np.column_stack((b,wl*l,wa*a)); P=np.column_stack((bv,wl*lv,wa*av))
            dual=Z.shape[1]>n
            G=Z@Z.T if dual else Z.T@Z
            e,Q=np.linalg.eigh((G+G.T)*.5); e=np.maximum(e,0.)
            rhs=Q.T@(r if dual else Z.T@r)
            lookup[key]=(Z,P,dual,e,Q,rhs,wl,wa)
        Z,P,dual,e,Q,rhs,wl,wa=lookup[key]
        u=Q@(rhs/(e+n*alpha));u=Z.T@u if dual else u
        pred=y.mean()+P@u
        if export:
            d=B.shape[1]; k=L.shape[1]; w=u[:d]/bs; q=u[d:d+k]*wl/ls; h=u[d+k:]*wa/ass
            out.append((pred,w,q,h,float(y.mean()-bm@w-lm@q-am@h)))
        else:out.append(pred)
    return out if export else np.column_stack(out)


def propose_atom_transfer(space,X,y,V,v,*,seed=431,use_history=True):
    s=Search(X,y,V,v); X=s.X[:s.n];V=s.X[s.n:];y=s.y;v=s.v
    if s.d!=len(space.columns):raise ValueError('schema')
    L,LV,laws,_=_design(space,X,V) if use_history else (np.empty((len(X),0)),np.empty((len(V),0)),(),0)
    A,AV,nodes,weights=_atoms(laws,X,V)
    base=CONFIGS if len(laws) else CONFIGS[:len(RAW)]; extra=ATOM_CONFIGS if len(nodes) else ()
    folds=np.array_split(np.random.default_rng(seed).permutation(len(y)),4); losses=[]
    for h in folds:
        tr=np.ones(len(y),bool);tr[h]=False
        p=fold_predictions(X[tr],L[tr],y[tr],X[h],L[h],base)
        if extra:p=np.column_stack((p,_metric_paths(X[tr],L[tr],A[tr],y[tr],X[h],L[h],A[h],weights,extra)))
        losses.append(np.sum((p-y[h,None])**2,axis=0))
    loss=np.asarray(losses);totals=np.where(np.isfinite(loss.sum(0)),loss.sum(0),np.inf)
    if not np.isfinite(totals[:len(RAW)]).any():raise ValueError('unsupported fold loss scale')
    raw=int(np.argmin(totals[:len(RAW)]));j=raw;energy=np.sum((y-y.mean())**2)
    if len(laws):
        gain=loss[:,[raw]]-loss[:,:len(base)];merit=gain.sum(0)+.5*np.minimum(gain.min(0),0.)
        merit[:len(RAW)]=-np.inf;merit[(gain>0).sum(0)<2]=-np.inf;merit[~np.isfinite(merit)]=-np.inf
        k=int(np.argmax(merit))
        if merit[k]>.002*energy:j=k
    # New structural transfer is only preferred when it wins against the
    # selected complete-law/raw route on at least three training folds.
    if extra:
        gain=loss[:,[j]]-loss[:,len(base):];merit=gain.sum(0)+.5*np.minimum(gain.min(0),0.)
        merit[(gain>0).sum(0)<3]=-np.inf;merit[~np.isfinite(merit)]=-np.inf
        k=int(np.argmax(merit))
        if merit[k]>.005*energy:j=len(base)+k
    if j<len(base):
        c=base[j];pred,u,w,bias=_paths(X,L,y,V,LV,(c,))[c];a=np.zeros(len(nodes));route='prior' if np.isfinite(c[1]) else 'raw'
    else:
        c=extra[j-len(base)];pred,u,w,a,bias=_metric_paths(X,L,A,y,V,LV,AV,weights,(c,),export=True)[0];route='atom'
    merged={_key(i):[i,float(u[i])] for i in range(s.d)}
    def add(node,w):
        k=_key(node)
        if k not in merged:merged[k]=[node,0.]
        merged[k][1]+=float(w)
    for law,weight in zip(laws,w):
        for node,q in law:add(node,weight*q)
    for node,q in zip(nodes,a):add(node,q)
    model=Model([n for n,a in merged.values() if a!=0.],np.array([a for n,a in merged.values() if a!=0.]),bias,np.inf)
    p=model.predict(V)
    if not np.isfinite(p).all() or not np.allclose(p,pred,rtol=1e-8,atol=1e-8*s.scale):
        from .compactjoint import propose_compact_joint
        old=propose_compact_joint(space,X,y,V,v,seed=seed,use_history=use_history)
        return AtomTransferResult(old.model,'fallback',old.config,loss,len(laws),len(nodes))
    model.validation=float(np.sqrt(np.mean((p-v)**2))/s.scale)
    return AtomTransferResult(model,route,c,loss,len(laws),len(nodes))
