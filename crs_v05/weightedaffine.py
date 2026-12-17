"""Revocable weighted affine relation compiler and target-evidence group selection.

Positive binary64 weights are exact inputs to the algebraic contract. A balanced
sum tree retains archival leaves; a frozen root is a fixed-size execution object.
Scope is a declared domain, not inferred predictive applicability.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from .affinecompile import (_schema,_finite,_down,_up,CompiledAffine,AffineAccumulator)

@dataclass(frozen=True)
class _Node:
    n:int
    w:float
    total:np.ndarray
    wl:float
    wh:float
    lo:np.ndarray|None
    hi:np.ndarray|None
    digest:bytes

class WeightedAffineBank:
    """Append/reweight/revoke in O(p*q*log N) worst case, N lifetime IDs.
    O(N*p*q) archival tree; snapshots O(p*q), independent of N. No ID reuse.
    No subtraction from a running sum: revocation rebuilds affected ancestors.
    Single-writer object; snapshots immutable. Positive finite weights only.
    """
    def __init__(self,*,scope,ports,bounds=False):
        _schema(scope,ports);self._scope=scope;self._ports=ports;self._bounds=bool(bounds)
        self._nodes={};self._leaves={};self._next=0;self._height=0;self._snapshot=None
    @property
    def scope(self):return self._scope
    @property
    def ports(self):return self._ports
    @property
    def bounds(self):return self._bounds
    def _leaf(self,z,lo,hi,w,tag):
        w=float(w)
        if not np.isfinite(w) or w<=0:raise ValueError('positive finite weight required')
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):
            total=z*w;l=_down(lo*w) if self.bounds else None;h=_up(hi*w) if self.bounds else None
        _finite(total,*((l,h) if self.bounds else ()))
        digest=sha256(tag+np.float64(w).tobytes()+z.tobytes()+(lo.tobytes()+hi.tobytes() if self.bounds else b'')).digest()
        return _Node(1,w,total,w,w,l,h,digest)
    def _merge(self,a,b):
        if a is None:return b
        if b is None:return a
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):
            w=a.w+b.w;z=a.total+b.total
            if self.bounds:
                wl=float(_down(a.wl+b.wl));wh=float(_up(a.wh+b.wh));lo=_down(a.lo+b.lo);hi=_up(a.hi+b.hi)
                _finite(wl,wh,lo,hi)
                if wl<=0:raise ValueError('weight lower bound is nonpositive')
            else:wl=wh=w;lo=hi=None
        _finite(w,z)
        return _Node(a.n+b.n,w,z,wl,wh,lo,hi,sha256(a.digest+b.digest).digest())
    def _update(self,i,node,height):
        # Build a transaction without changing live tree until all checks succeed.
        changes={};j=i
        for level in range(height+1):
            changes[level,j]=node
            if level==height:break
            sibling=self._nodes.get((level,j^1))
            node=self._merge(sibling,node) if j%2 else self._merge(node,sibling)
            j//=2
        # Validate normalization as well, before committing.
        snapshot=None
        if node is not None:
            z,lo,hi=self._normalized(node)
            snapshot=CompiledAffine(self.scope,self.ports,node.n,node.digest.hex(),z.tobytes(),None if lo is None else lo.tobytes(),None if hi is None else hi.tobytes())
        for key,value in changes.items():
            if value is None:self._nodes.pop(key,None)
            else:self._nodes[key]=value
        self._height=height;self._snapshot=snapshot
    def _normalized(self,node):
        with np.errstate(over='ignore',under='ignore',invalid='ignore',divide='ignore'):
            z=node.total/node.w
            if self.bounds:
                lo=_down(np.minimum(node.lo/node.wl,node.lo/node.wh));hi=_up(np.maximum(node.hi/node.wl,node.hi/node.wh));_finite(lo,hi)
            else:lo=hi=None
        _finite(z);return z,lo,hi
    def append(self,A,b,*,source_id,scope,ports,weight=1.):
        if scope!=self.scope or ports!=self.ports:raise ValueError('incompatible scope or ports')
        A,b=np.asarray(A,float),np.asarray(b,float)
        if A.shape!=(len(ports[0]),len(ports[1])) or b.shape!=(len(ports[1]),):raise ValueError('affine shape')
        z=np.vstack((A,b));_finite(z)
        return self._append(z,z,z,source_id,weight,b'raw')
    def _append(self,z,lo,hi,source_id,weight,provenance):
        if not isinstance(source_id,str) or not source_id or source_id in self._leaves:raise ValueError('invalid or reused source identity')
        tag=sha256(json.dumps([source_id,self.scope,self.ports],separators=(',',':')).encode()+provenance).digest()
        z,lo,hi=(np.array(v,copy=True) for v in (z,lo,hi))
        i=self._next;node=self._leaf(z,lo,hi,weight,tag)
        self._update(i,node,max(self._height,i.bit_length()));self._leaves[source_id]=(i,z,lo,hi,tag,True);self._next+=1
        return self
    def append_history(self,model,*,source_id,scope,ports,weight=1.):
        a=AffineAccumulator(scope=self.scope,ports=self.ports,bounds=self.bounds)
        a.append_history(model,source_id=source_id,scope=scope,ports=ports)
        return self.append_snapshot(a.snapshot(),source_id=source_id,weight=weight)
    def append_snapshot(self,snapshot,*,source_id,weight=1.):
        if type(snapshot) is not CompiledAffine or snapshot.scope!=self.scope or snapshot.ports!=self.ports:raise ValueError('snapshot scope or ports')
        z=snapshot.matrix;lo,hi=snapshot._bounds() if self.bounds else (z,z)
        _finite(z,lo,hi)
        if np.any(lo>hi):raise ValueError('invalid coefficient interval')
        return self._append(z,lo,hi,source_id,weight,snapshot.provenance.encode())
    def reweight(self,source_id,weight):
        i,z,lo,hi,tag,active=self._leaves[source_id]
        if not active:raise ValueError('revoked source')
        self._update(i,self._leaf(z,lo,hi,weight,tag),self._height);return self
    def revoke(self,source_id):
        i,z,lo,hi,tag,active=self._leaves[source_id]
        if not active:raise ValueError('already revoked')
        self._update(i,None,self._height);self._leaves[source_id]=(i,z,lo,hi,tag,False);return self
    def snapshot(self):
        if self._snapshot is None:raise ValueError('empty weighted bank')
        return self._snapshot
    def is_current(self,snapshot):
        """Explicit active-state check. Historical snapshots remain reproducible;
        consumers requiring live revocation must call this or obtain a fresh snapshot.
        """
        return type(snapshot) is CompiledAffine and self._snapshot is not None and self._snapshot==snapshot

@dataclass(frozen=True)
class GroupCorrection:
    """Frozen shared-kernel correction; history collapsed after fitting weights."""
    state:tuple
    history:CompiledAffine|None
    strength:float
    def predict(self,X):
        from .metricspace import parts,kernel
        X=np.asarray(X,float);x,m,s,c,b,coef,mu,rad,p=self.state
        if X.ndim!=2 or X.shape[1]!=len(m):raise ValueError('query schema')
        _finite(X);T=kernel(parts((X-m)/s,x),None,(0.,rad));T=T-T.mean(1)[:,None]-c[None,:]+b;z=mu+T@coef
        return z[:,:p] if self.history is None else z[:,:p]+self.strength*(self.history.predict(X)-z[:,p:])

def _group_weights(D,r):
    """Small simplex-constrained ridge fit, shrink group contrasts, not mean."""
    from scipy.optimize import minimize
    k=D.shape[1];G=D.T@D;c=D.T@r;scale=max(float(np.trace(G))/k,1e-30);G=G/scale;c=c/scale
    H=G+.05*(np.eye(k)-np.ones((k,k))/k)
    res=minimize(lambda w:.5*w@H@w-c@w,np.zeros(k),jac=lambda w:H@w-c,bounds=[(0.,1.)]*k,constraints=[{'type':'ineq','fun':lambda w:1-w.sum(),'jac':lambda w:-np.ones(k)}],method='SLSQP',options={'ftol':1e-10,'maxiter':100})
    if not res.success or not np.isfinite(res.x).all():return np.zeros(k)
    w=np.maximum(res.x,0.);return w/max(1.,w.sum())

def fit_group_corrections(groups,X,Y,*,seed=431):
    """Same cold kernel and folds for global/group correction. All weights fit on
    target training rows only. Caller independently audits frozen candidates.
    Groups have equal global weight (not equal source count); all share declared scope.
    """
    from .multirelation import _xy,standard
    from .invariantspace import splits
    from .crossfitcertificate import _cold_paths
    from .metricspace import parts,kernel,center
    X,Y=_xy(X,Y);groups=tuple(groups);k=len(groups);p=Y.shape[1]
    if not k or any(type(g) is not CompiledAffine or g.scope!=groups[0].scope or g.ports!=groups[0].ports for g in groups):raise ValueError('aligned group snapshots required')
    A=np.concatenate([g.predict(X,scope=g.scope) for g in groups],axis=1);store={};loss={}
    for t,h in splits(len(X),seed=seed):
        for g,b,d,_ in _cold_paths(X[t],A[t],Y[t],X[h],A[h]):
            r=Y[h]-b;loss[g]=loss.get(g,0.)+np.sum(r*r)
            if g not in store:store[g]=(np.empty_like(Y),np.empty((len(X),k*p)))
            store[g][0][h]=r;store[g][1][h]=d
    g=min(loss,key=loss.get);r,d=store[g];D=d.reshape(len(X),k,p).transpose(0,2,1).reshape(-1,k);r=r.ravel();avg=D.mean(1);w0=float(np.clip(avg@r/max(avg@avg,1e-30),0,1));wg=_group_weights(D,r)
    x,_,m,s=standard(X,X[:0]);K=kernel(parts(x,x),None,(0.,g[1]));E,_=center(K,K[:0]);rhs=np.column_stack((Y,A));mu=rhs.mean(0);coef=np.linalg.solve((E+E.T)*.5+len(X)*g[2]*np.eye(len(X)),rhs-mu)
    def make(w):
        strength=float(w.sum());hist=None;cc=coef[:,:p];mm=mu[:p]
        if strength>0:
            ww=w/strength;bank=WeightedAffineBank(scope=groups[0].scope,ports=groups[0].ports,bounds=all(a.lower is not None for a in groups))
            for i,(a,v) in enumerate(zip(groups,ww)):
                if v>0:bank.append_snapshot(a,source_id=str(i),weight=v)
            hist=bank.snapshot();cc=np.column_stack((cc,np.einsum('nkp,k->np',coef[:,p:].reshape(len(X),k,p),ww)));mm=np.r_[mm,ww@mu[p:].reshape(k,p)]
        return GroupCorrection((x,m,s,K.mean(0),float(K.mean()),cc,mm,g[1],p),hist,strength)
    return make(np.zeros(k)),make(np.full(k,w0/k)),make(wg),wg


def audit_group_corrections(groups,X,Y,X_audit,Y_audit,*,scope,seed=431,alpha=None,outcome_range=None,method='betting'):
    """Freeze global and learned group candidates, then audit on independent rows.
    Statistical mode uses the existing simultaneous candidate-scale test; callers
    establish sampling assumptions and disjoint fitting/audit data. No certificate
    of transfer is inherited from coefficient equivalence.
    """
    from .crossfitcertificate import audit_member
    groups=tuple(groups)
    if not groups or any(g.scope!=scope for g in groups):raise ValueError('group audit scope')
    cold,glob,group,w=fit_group_corrections(groups,X,Y,seed=seed)
    return audit_member(cold,(glob,group),X_audit,Y_audit,scope=scope,alpha=alpha,outcome_range=outcome_range,method=method),w
