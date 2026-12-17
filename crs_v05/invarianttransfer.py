"""Source consensus directions and independently audited transfer policies.
Empirical certificates cover only supplied calibration rows (and mixtures of
those empirical group distributions). Statistical bounds require independent,
representative calibration rows and a declared bounded outcome range.
"""
from dataclasses import dataclass
import numpy as np
from .directiontransfer import source_basis, directional_weights

@dataclass(frozen=True)
class Consensus:
    basis: np.ndarray
    stability: np.ndarray
    signal: np.ndarray
    disagreement: np.ndarray

def consensus_basis(responses):
    """E source environments, N common source-only probes, P outputs.
    Diagonalize shared signal minus cross-environment disagreement. Orthogonal
    directions preserve additive squared error; stability is a descriptive prior.
    """
    A=np.asarray(responses,float)
    if A.ndim!=3 or A.shape[0]<2 or min(A.shape[1:])<1 or not np.isfinite(A).all():
        raise ValueError('source response schema')
    # Stable offset differences matter as well; no target-dependent centering.
    M=A.mean(0); D=A-M; n=len(M); e=len(A)
    S=M.T@M/n; C=np.einsum('enp,enq->pq',D,D)/(n*e)
    H=S-C; l,V=np.linalg.eigh((H+H.T)/2); V=V[:,::-1]
    s=np.maximum(np.einsum('pi,pq,qi->i',V,S,V),0)
    c=np.maximum(np.einsum('pi,pq,qi->i',V,C,V),0)
    keep=(s+c)>max(float(np.max(s+c))*1e-12,1e-30)
    s,c=s[keep],c[keep]; V=V[:,keep]
    # Continuous attenuation rather than discarding rare but useful directions.
    w=np.divide(s,s+c,out=np.zeros_like(s),where=(s+c)>0)
    return Consensus(V,w,s,c)

@dataclass(frozen=True)
class MeanHistory:
    models: tuple
    @property
    def mean(self):
        return self.models[0].mean  # input schema only, never used for averaging
    def predict(self,X):
        return np.mean([m.predict(X) for m in self.models],axis=0)

@dataclass(frozen=True)
class TransferAudit:
    selected: int  # -1 is exact baseline
    scale: float
    empirical_gain: float
    worst_group_gain: float
    lower_bound: float|None
    alpha: float|None
    n: int
    candidates: int
    scope: str
    kind: str
    assumptions: tuple

def audit_transfer(y,base,proposals,*,groups=None,scope,scales=(.25,.5,1.),
                   tolerance=0.,alpha=None,outcome_range=None):
    """Select among a frozen finite family using separate calibration labels.
    Candidate blends are fixed before audit. Empirical group guard is always
    applied. Optional simultaneous Hoeffding LCB for mean squared-error gain
    uses row as independent unit (not individual output coordinates).
    Caller establishes independent representative sampling and model freezing.
    """
    y,b=np.asarray(y,float),np.asarray(base,float); p=np.asarray(proposals,float)
    if y.ndim!=2 or y.shape!=b.shape or p.ndim!=3 or p.shape[1:]!=y.shape or len(y)<1 or not all(np.isfinite(a).all() for a in (y,b,p)) or not isinstance(scope,str) or not scope:
        raise ValueError('audit schema')
    scales=tuple(float(s) for s in scales)
    if not scales or not all(np.isfinite(s) and 0<s<=1 for s in scales) or not np.isfinite(tolerance) or tolerance<0:raise ValueError('audit policy')
    g=np.zeros(len(y),int) if groups is None else np.asarray(groups)
    if g.shape!=(len(y),):raise ValueError('audit groups')
    _,ids=np.unique(g,return_inverse=True); ids=ids.ravel(); counts=np.bincount(ids)
    K=len(p)*len(scales); margin=0.; assumptions=('frozen calibration predictions; empirical group mixtures only',)
    if alpha is not None:
        if not 0<alpha<1 or outcome_range is None:raise ValueError('statistical audit parameters')
        lo,hi=map(float,outcome_range)
        if not np.isfinite([lo,hi]).all() or not hi>lo or any(np.any((a<lo)|(a>hi)) for a in (y,b,p)):raise ValueError('bounded outcomes and predictions required')
        margin=(hi-lo)**2*np.sqrt(2*np.log(max(K,1)/alpha)/len(y))
        assumptions=('candidate family frozen before independent audit','iid representative calibration rows from deployment population','bounded outcomes and predictions; row-average squared loss','simultaneous one-sided Hoeffding union bound; nominal floating-point arithmetic')
    best=(-1,0.,0.,0.); score=0.
    r=y-b
    for j,v in enumerate(p):
        d=v-b
        for s in scales:
            # Direct paired squared losses, rather than cancelling global sums.
            gain=np.mean(2*s*r*d-s*s*d*d,axis=1)
            if not np.isfinite(gain).all():raise ValueError('nonfinite audit gain')
            avg=float(gain.mean()); worst=float(np.min(np.bincount(ids,weights=gain)/counts))
            if worst < -tolerance or avg-margin < -tolerance:continue
            if avg-margin>score:
                best=(j,s,avg,worst);score=avg-margin
    j,s,avg,worst=best
    return TransferAudit(j,s,avg,worst,(avg-margin if j>=0 else 0.) if alpha is not None else None,alpha,len(y),K,scope,'statistical' if alpha is not None else 'empirical',assumptions)

def apply_audit(base,proposals,audit):
    b=np.asarray(base,float)
    if audit.selected<0:return b.copy()
    p=np.asarray(proposals[audit.selected],float)
    if p.shape!=b.shape or not np.isfinite(p).all():raise ValueError('prediction schema')
    return b+audit.scale*(p-b)


def _model_digest(model):
    """Trusted local deterministic serializable predictors only; no unpickling."""
    from hashlib import sha256
    import pickle
    return sha256(pickle.dumps(model,protocol=5)).hexdigest()

@dataclass(frozen=True)
class AuditedTransferPolicy:
    baseline: object
    candidate: object|None
    audit: TransferAudit
    baseline_id: str
    candidate_id: str|None
    outcome_range: tuple|None
    def predict(self,X,*,scope):
        if scope!=self.audit.scope or _model_digest(self.baseline)!=self.baseline_id:
            raise ValueError('audit scope or baseline changed')
        b=np.asarray(self.baseline.predict(X),float)
        if not np.isfinite(b).all():raise ValueError('nonfinite baseline')
        if self.outcome_range is not None:b=np.clip(b,*self.outcome_range)
        if self.candidate is None:return b
        # A changed candidate invalidates the certificate, not the baseline.
        if _model_digest(self.candidate)!=self.candidate_id:return b
        p=np.asarray(self.candidate.predict(X),float)
        if p.shape!=b.shape or not np.isfinite(p).all():return b
        if self.outcome_range is not None:p=np.clip(p,*self.outcome_range)
        out=b+self.audit.scale*(p-b)
        return out if np.isfinite(out).all() else b
    def obligation(self):
        """Reuse the earlier typed ledger; empirical claims cannot grant a permit.
        Scope and ids are local identifiers, not a proof of deployment identity.
        """
        from crs_next.certificate import Evidence,Obligation
        if _model_digest(self.baseline)!=self.baseline_id or (self.candidate is not None and _model_digest(self.candidate)!=self.candidate_id):raise ValueError('audited model state changed')
        ref=self.baseline_id+':'+str(self.candidate_id)+':'+str(self.audit.scale)+':'+str(self.outcome_range)
        if self.candidate is None:return Obligation(ref,'excess_row_mse',self.audit.scope,Evidence.EXACT,0.)
        if self.audit.kind=='statistical':
            return Obligation(ref,'excess_row_mse',self.audit.scope,Evidence.STATISTICAL,max(0.,-self.audit.lower_bound),self.audit.alpha,self.audit.assumptions)
        return Obligation(ref,'excess_row_mse',self.audit.scope,Evidence.EMPIRICAL,max(0.,-self.audit.worst_group_gain),0.,self.audit.assumptions)


def audit_policy(baseline,candidates,X,y,*,scope,groups=None,scales=(.25,.5,1.),alpha=None,outcome_range=None):
    """Snapshot trusted predictors before auditing; never refit after admission.
    The caller must keep calibration independent, and uphold the scope and any
    statistical sampling assumptions. Serialization detects ordinary mutations,
    not hostile code, external mutable resources or environmental nondeterminism.
    """
    from copy import deepcopy
    b=deepcopy(baseline); models=tuple(deepcopy(m) for m in candidates)
    bounds=None if outcome_range is None else tuple(map(float,outcome_range))
    if bounds is not None and (len(bounds)!=2 or not np.isfinite(bounds).all() or not bounds[1]>bounds[0]):raise ValueError('outcome range')
    def pred(m):
        a=np.asarray(m.predict(X),float)
        if not np.isfinite(a).all():raise ValueError('nonfinite audit predictor')
        return np.clip(a,*bounds) if bounds is not None else a
    a=audit_transfer(y,pred(b),[pred(m) for m in models],scope=scope,groups=groups,scales=scales,alpha=alpha,outcome_range=bounds)
    p=None if a.selected<0 else models[a.selected]
    return AuditedTransferPolicy(b,p,a,_model_digest(b),None if p is None else _model_digest(p),bounds)
