"""SECA.18: conditional pivot compilation for heterogeneous relation libraries.

The active relation set is grown by exact ridge Schur updates (in real
arithmetic), rather than independent marginal rankings. Source expressions and
abstract bindings are hypotheses, not guaranteed relations on target data.
All fitted statistics and model selection are local to the target training set.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .synth import Search, Model, cost
from .continual import _Values, _key
from .abstractcompile import compiled_candidates
from .innovation import _path

RAW=(.001,.01,.1,1.)
SIZES=(4,12,32)
PENALTIES=(.01,.1,1.)
CONFIGS=tuple(('raw',0,l) for l in RAW)+tuple(('prior',k,l) for k in (.1,1.) for l in (.001,.01,.1,1.))+tuple(('joint',k,l) for k in SIZES for l in PENALTIES)+tuple(('dense',0,l) for l in PENALTIES)

@dataclass
class JointCompileResult:
    model: Model
    route: str
    config: tuple
    fold_sse: np.ndarray
    candidates: int
    inherited: int
    selected_history: int


def pivot_path(b,a,r,limit,penalty=.05,base_penalty=.01):
    """Greedy exact conditional gain for a ridge objective; no p x p Gram.

    Inputs centered, standardized. At step j, diagonal and residual dot of
    the remaining Schur complement give the exact marginal objective gain.
    Memory O(n*p + p*k), work O(n*p*(d+k)+p*k^2), k <= limit.
    """
    n,p=a.shape
    if not p: return []
    K=b.T@b+base_penalty*n*np.eye(b.shape[1]); fac=cho_factor(K)
    cross=b.T@a; H=cho_solve(fac,cross); w=cho_solve(fac,b.T@r)
    g=a.T@(r-b@w); diag=np.sum(a*a,axis=0)-np.sum(cross*H,axis=0)+penalty*n
    L=np.zeros((p,min(limit,p))); chosen=[]; avail=np.ones(p,bool)
    for j in range(L.shape[1]):
        scores=np.where(avail,g*g/np.maximum(diag,penalty*n),-np.inf); i=int(np.argmax(scores))
        if not np.isfinite(scores[i]) or scores[i]<=1e-16: break
        # Ridge Schur complement is >= lambda I in exact arithmetic.
        if diag[i]<penalty*n*(1-1e-8): break
        root=np.sqrt(diag[i]); c=a.T@a[:,i]-cross.T@H[:,i]
        c[i]+=penalty*n
        if j: c-=L[:,:j]@L[i,:j]
        q=c/root; L[:,j]=q
        g-=q*(g[i]/root); diag-=q*q; avail[i]=False; chosen.append(i)
    return chosen


def law_nodes(space):
    """Turn assessed coefficient directions into executable candidate operands."""
    result=[]
    for law in space.laws:
        terms=[('*',float(w),n) for n,w in law]
        # Balanced tree rather than a long sum chain.
        while len(terms)>1:
            terms=[('+',terms[i],terms[i+1]) if i+1<len(terms) else terms[i] for i in range(0,len(terms),2)]
        if terms: result.append(terms[0])
    return result


def _dictionary(space,history,X,V):
    n,d=X.shape; z=np.vstack((X,V)); vals=_Values(z); nodes=[]; cols=[]; inherited=[]; seen=set()
    def add(node,source):
        key=_key(node)
        if key in seen: return
        seen.add(key)
        with np.errstate(all='ignore'): a=np.asarray(vals.get(node),float)
        if a.shape!=(len(z),) or not np.isfinite(a).all() or np.max(abs(a))>1e15 or a[:n].std()<=1e-12: return
        nodes.append(node); cols.append(a); inherited.append(source)
    # Source structures first, preserving attribution if duplicated by grammar.
    for node in history: add(node,True)
    # Training-local offsets and scales; no validation/test labels used.
    norm=[]
    for i in range(d):
        sd=float(X[:,i].std()); mu=float(X[:,i].mean())
        if not np.isfinite(sd) or sd<=1e-12: continue
        u=('/',('-',i,mu),sd); norm.append(u)
        for q in np.unique(np.quantile(X[:,i],[.2,.5,.8])): add(('abs',('/',('-',i,float(q)),sd)),False)
        add(('^',u,2.),False)
    for i,a in enumerate(norm):
        for b in norm[i+1:]: add(('*',a,b),False)
    A=np.column_stack(cols) if cols else np.empty((len(z),0))
    return nodes,np.asarray(inherited,bool),A[:n],A[n:]


def _dense(b,a,r,bv,av,penalty):
    """Dual/primal ridge chosen by the smaller dimension; raw anchor penalty .01."""
    n=len(r); z=np.column_stack((b,a)); zv=np.column_stack((bv,av)); scales=np.sqrt(np.r_[np.full(b.shape[1],.01),np.full(a.shape[1],penalty)])
    D=z/scales; DV=zv/scales
    if D.shape[1]>n:
        w=(D.T@cho_solve(cho_factor(D@D.T+n*np.eye(n)),r))/scales
    else:
        w=cho_solve(cho_factor(D.T@D+n*np.eye(D.shape[1])),D.T@r)/scales
    return np.column_stack((bv,av))@w,w


def _models(space,history,X,y,V,configs,*,export=True,priors=()):
    n,d=X.shape; bm=X.mean(0); bs=np.maximum(X.std(0),1e-12); ym=float(y.mean()); r=y-ym
    if not all(np.isfinite(q).all() for q in (bm,bs,r)): raise ValueError("unsupported fold statistics")
    b=(X-bm)/bs; bv=(V-bm)/bs; nodes,source,A,AV=_dictionary(space,history,X,V)
    am=A.mean(0); sd=np.maximum(A.std(0),1e-12); a=(A-am)/sd; av=(AV-am)/sd
    order=pivot_path(b,a,r,max(SIZES)) if any(c[0]=='joint' for c in configs) else []
    out={}
    prior_keys={_key(z) for z in priors}; prior_ids=np.array([i for i,node in enumerate(nodes) if _key(node) in prior_keys],int)
    def store(c,ids,w):
        ids=np.asarray(ids,int)
        if not export:
            out[c]=(ym+bv@w[:d]+av[:,ids]@w[d:],int(source[ids].sum())); return
        means=np.r_[bm,am[ids]]; scale=np.r_[bs,sd[ids]]; w=w/scale
        m=Model(list(range(d))+[nodes[i] for i in ids],w,float(ym-means@w),np.inf)
        out[c]=(m,int(source[ids].sum()))
    for c in configs:
        kind,k,lam=c
        if kind=='raw':
            w=cho_solve(cho_factor(b.T@b+n*lam*np.eye(d)),b.T@r); store(c,[],w)
        elif kind=='dense':
            _,w=_dense(b,a,r,bv,av,lam); store(c,np.arange(len(nodes)),w)
    for k in (.1,1.):
        cc=[c for c in configs if c[:2]==('prior',k)]
        if not cc: continue
        ids=prior_ids
        _,w,v,_=_path(X,A[:,ids],y,V,AV[:,ids],tuple(c[2] for c in cc),base_ridge=k)
        for j,c in enumerate(cc): store(c,ids,np.r_[w[:,j]*bs,v[:,j]*sd[ids]])
    for k in SIZES:
        cc=[c for c in configs if c[:2]==('joint',k)]
        if not cc: continue
        ids=order[:k]; _,w,v,_=_path(X,A[:,ids],y,V,AV[:,ids],tuple(c[2] for c in cc),base_ridge=.01)
        for j,c in enumerate(cc): store(c,ids,np.r_[w[:,j]*bs,v[:,j]*sd[ids]])
    return out,len(nodes),int(source.sum())


def propose_joint(library,space,X,y,V,v,*,seed=431,budget=512,use_history=True):
    """Optional multi-relation solver. Validation labels only score output.

    Four fit-local folds select raw, sparse joint, or dense joint regression.
    The historical dictionary is frozen before target fitting; no source rows
    are stored or accessed. A cold ablation excludes every inherited term.
    """
    if type(budget) is not int or not 1<=budget<=8192: raise ValueError('budget')
    s=Search(X,y,V,v); X=s.X[:s.n]; V=s.X[s.n:]; y=s.y; v=s.v
    if s.d!=len(space.columns): raise ValueError('schema')
    history=[]; priors=[]
    if use_history:
        priors=law_nodes(space); history=priors+list(space.nodes); extra,_=compiled_candidates(library,space,budget=budget); history+=list(extra)
    # Bound work before allocating the expanded design. For large jobs use
    # existing learner (including its own guards), not a partial dictionary.
    bound=len(history)+4*s.d+s.d*(s.d-1)//2
    if len(y)<16 or 8*(len(y)+len(V))*max(1,bound)*8>128*1024**2 or min(len(y),bound+s.d)>2048:
        old=(library.propose_separable(space,X,y,V,v,seed=seed) if use_history else library.propose_compact_joint(space,X,y,V,v,seed=seed,use_history=False))
        return JointCompileResult(old.model,'fallback',(),np.empty((0,0)),0,0,0)
    configs=tuple(c for c in CONFIGS if c[0]!='prior' or priors)
    folds=np.array_split(np.random.default_rng(seed).permutation(len(y)),4); loss=[]
    for h in folds:
        tr=np.ones(len(y),bool);tr[h]=False
        out,_,_=_models(space,history,X[tr],y[tr],X[h],configs,export=False,priors=priors)
        loss.append([np.sum((out[c][0]-y[h])**2) for c in configs])
    losses=np.asarray(loss); totals=losses.sum(0)
    totals=np.where(np.isfinite(totals),totals,np.inf)
    # Prefer simpler models within 0.2% of target energy; no test labels.
    if not np.isfinite(totals).any():
        old=(library.propose_separable(space,X,y,V,v,seed=seed) if use_history else library.propose_compact_joint(space,X,y,V,v,seed=seed,use_history=False))
        return JointCompileResult(old.model,'fallback',(),losses,0,0,0)
    best=int(np.argmin(totals)); threshold=totals[best]+.002*np.sum((y-y.mean())**2)
    best=int(np.flatnonzero(totals<=threshold)[0]); c=configs[best]
    out,count,nh=_models(space,history,X,y,V,(c,),priors=priors); m,selected=out[c]; p=m.predict(V)
    if not np.isfinite(p).all():
        old=(library.propose_separable(space,X,y,V,v,seed=seed) if use_history else library.propose_compact_joint(space,X,y,V,v,seed=seed,use_history=False))
        return JointCompileResult(old.model,'fallback',(),losses,count,nh,0)
    m.validation=float(np.sqrt(np.mean((p-v)**2))/s.scale)
    return JointCompileResult(m,c[0],c,losses,count,nh,selected)
