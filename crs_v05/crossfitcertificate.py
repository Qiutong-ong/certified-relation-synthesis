"""Cross-fitted certificate reuse with paired bounded-gain betting tests.

Each member is frozen before its own disjoint audit. Union bounds do not require
independence between members. A randomized mixture and a deterministic mean
have different risk contracts; the latter needs a disagreement correction.
Trusted deterministic local predictors only; no claim under arbitrary shift.
"""
from dataclasses import dataclass
from copy import deepcopy
import numpy as np
from scipy.special import logsumexp
from .invarianttransfer import (TransferAudit, AuditedTransferPolicy, _model_digest,
                                audit_transfer)

BET_FRACTIONS = (.25, .5, .75, 1.)


def paired_gain_lcb(gain, bound, alpha, *, _positive_only=False):
    """Invert a fixed mixture of bounded-mean e-tests (one-sided).

    For g in [-B,B], under E[g]<=m each factor
    1+t*(g-m)/(B+m) is nonnegative and has expectation <=1.
    Independent rows imply the product has expectation <=1. A fixed mixture
    of products is still an e-value. Inversion is monotone in m. Nominal
    float64 implementation, not interval-certified arithmetic.
    """
    g=np.asarray(gain,float)
    if (g.ndim!=1 or not len(g) or not np.isfinite(g).all() or
        not np.isfinite(bound) or bound<=0 or not 0<alpha<1):
        raise ValueError('paired gain schema')
    z=g/bound
    if np.any(np.abs(z)>1+32*np.finfo(float).eps):raise ValueError('gain exceeds declared bound')
    # Clamp only round-off outside the analytical envelope.
    z=np.clip(z,-1.,1.); t=np.asarray(BET_FRACTIONS)[:,None]
    threshold=-np.log(alpha)+64*np.finfo(float).eps*max(len(z),1)
    def rejects(m):
        # Equivalent positive expression avoids subtracting almost equal terms.
        f=(1-t)+t*(1+z[None,:])/(1+m)
        with np.errstate(divide='ignore',over='ignore'):
            score=logsumexp(np.log(f).sum(1))-np.log(len(t))
        return bool(score>threshold)
    # Internal screening returns None, never a fabricated zero lower bound.
    if _positive_only and not rejects(0.):return None
    low=np.nextafter(-1.,0.); high=1.
    if not rejects(low):return -bound
    for _ in range(53):
        mid=(low+high)/2
        if mid==low or mid==high:break
        if rejects(mid):low=mid
        else:high=mid
    return max(-bound,float(np.nextafter(low*bound,-np.inf)))


def betting_audit(y,base,proposals,*,scope,alpha,outcome_range,scales=(.25,.5,1.)):
    """Frozen finite candidates; bounded paired improvement, independent rows.
    Union over candidates/scales, fixed mixture of bets within each candidate.
    No candidate is selected unless its simultaneous gain lower bound is positive.
    """
    y,b,p=np.asarray(y,float),np.asarray(base,float),np.asarray(proposals,float)
    lo,hi=map(float,outcome_range); scales=tuple(map(float,scales))
    if (y.ndim!=2 or y.shape!=b.shape or p.ndim!=3 or p.shape[1:]!=y.shape or not len(y)
        or not len(p) or not y.shape[1] or not 0<alpha<1 or not isinstance(scope,str) or not scope
        or not np.isfinite([lo,hi]).all() or not hi>lo or not np.isfinite((hi-lo)**2)
        or not scales or any(not 0<s<=1 for s in scales)
        or any(not np.isfinite(v).all() or np.any((v<lo)|(v>hi)) for v in (y,b,p))):
        raise ValueError('bounded betting audit schema')
    K=len(p)*len(scales); best=(-1,0.,0.,0.);R2=(hi-lo)**2
    for j,v in enumerate(p):
        d=v-b
        for s in scales:
            gain=np.mean(2*s*(y-b)*d-s*s*d*d,axis=1)
            # With both endpoints in [lo,hi], blend shift <=sR; maximum
            # absolute improvement = R²(2s-s²). Round envelope upwards.
            B=float(np.nextafter(R2*(2*s-s*s),np.inf))
            L=paired_gain_lcb(gain,B,alpha/K,_positive_only=True)
            if L is not None and L>best[3]:best=(j,s,float(gain.mean()),L)
    j,s,g,L=best
    return TransferAudit(j,s,g,g,L,alpha,len(y),K,scope,'statistical',(
        'candidate family frozen before independent audit',
        'iid representative calibration rows from deployment population',
        'bounded outcomes and predictions; row-average squared loss',
        'simultaneous fixed-mixture bounded-mean e-test inversion; nominal floating-point arithmetic'))


def _trusted_family(models):
    from .directiontransfer import DirectionalGeometryModel
    from .invarianttransfer import MeanHistory
    from .multirelation import HistoricalRelations
    from .affinecompile import CompiledAffine
    def linear(h):return type(h) is HistoricalRelations and 'predict' not in vars(h)
    def history(h):return linear(h) or (type(h) is CompiledAffine and 'predict' not in vars(h)) or (type(h) is MeanHistory and 'predict' not in vars(h) and all(linear(v) for v in h.models))
    return all(type(m) is DirectionalGeometryModel and 'predict' not in vars(m) and history(m.history) for m in models)


def _family_predictions(models,X):
    """Share a cold solve only for exact built-in class and identical state objects.

    Call-local cache, no content-based assumption about unrelated predictors.
    Preserve individual matrix operation order and zero-gate fast path.
    """
    from .directiontransfer import DirectionalGeometryModel
    from .metricspace import parts,kernel
    X=np.asarray(X,float); cache={}; histories={}; out=[]
    for model in models:
        if type(model) is not DirectionalGeometryModel or 'predict' in vars(model):
            out.append(np.asarray(model.predict(X),float));continue
        x,m,s,c,b,coef,mu=model.state
        if X.ndim!=2 or X.shape[1]!=len(m) or not np.isfinite(X).all():raise ValueError('query schema')
        key=(id(model.state),model.config[1]);P=cache.get(key)
        if P is None:
            K=kernel(parts((X-m)/s,x),None,(0.,model.config[1]));T=K-K.mean(1)[:,None]-c[None,:]+b;P=mu+T@coef;cache[key]=P
        p=model.basis.shape[0]
        if not np.any(model.weights):out.append(P[:,:p].copy());continue
        # Only the known deterministic history implementations can share calls.
        from .invarianttransfer import MeanHistory
        from .multirelation import HistoricalRelations
        from .affinecompile import CompiledAffine
        h=model.history
        trusted=(type(h) is CompiledAffine and 'predict' not in vars(h)) or (type(h) is HistoricalRelations and 'predict' not in vars(h)) or (type(h) is MeanHistory and 'predict' not in vars(h) and all(type(v) is HistoricalRelations and 'predict' not in vars(v) for v in h.models))
        if trusted:
            A=histories.get(id(h))
            if A is None:A=h.predict(X);histories[id(h)]=A
        else:A=h.predict(X)
        out.append(P[:,:p]+(((A-P[:,p:])@model.basis)*model.weights)@model.basis.T)
    return out


def audit_member(baseline,candidates,X,y,*,scope,alpha=None,outcome_range=None,method='betting'):
    if method not in ('betting','hoeffding'):raise ValueError('audit method')
    candidates=tuple(candidates); shared=_trusted_family((baseline,*candidates))
    if shared:
        b,*models=deepcopy((baseline,*candidates)); models=tuple(models)
    else:b=deepcopy(baseline); models=tuple(deepcopy(m) for m in candidates)
    bounds=None if outcome_range is None else tuple(map(float,outcome_range))
    if bounds is not None and (len(bounds)!=2 or not np.isfinite(bounds).all() or not bounds[1]>bounds[0]):raise ValueError('outcome range')
    if alpha is not None and bounds is None:raise ValueError('statistical range required')
    def pred(m):
        a=np.asarray(m.predict(X),float)
        if not np.isfinite(a).all():raise ValueError('nonfinite audit predictor')
        return np.clip(a,*bounds) if bounds is not None else a
    frozen=tuple(_model_digest(m) for m in (b,*models))
    if shared:
        values=_family_predictions((b,*models),X)
        if any(not np.isfinite(a).all() for a in values):raise ValueError('nonfinite audit predictor')
        B,*P=[np.clip(a,*bounds) if bounds is not None else a for a in values]
    else:B=pred(b); P=[pred(m) for m in models]
    if tuple(_model_digest(m) for m in (b,*models))!=frozen:
        raise ValueError('audit predictor changed during evaluation')
    if alpha is not None and method=='betting':a=betting_audit(y,B,P,scope=scope,alpha=alpha,outcome_range=bounds)
    else:a=audit_transfer(y,B,P,scope=scope,alpha=alpha,outcome_range=bounds)
    p=None if a.selected<0 else (deepcopy(models[a.selected]) if shared else models[a.selected])
    return AuditedTransferPolicy(b,p,a,_model_digest(b),None if p is None else _model_digest(p),bounds)


def variance_gap(B,P):
    """Per-row deterministic-mean gain minus average member gain."""
    B,P=np.asarray(B,float),np.asarray(P,float)
    if B.ndim!=3 or B.shape!=P.shape or not B.size or not np.isfinite(B).all() or not np.isfinite(P).all():raise ValueError('ensemble schema')
    return np.mean(np.var(P,axis=0)-np.var(B,axis=0),axis=1)


@dataclass(frozen=True)
class CrossfitCertificate:
    members: tuple
    member_ids: tuple
    scope: str
    alpha: float|None
    mixture_lower: float|None
    ensemble_lower: float|None
    ensemble_enabled: bool
    assumptions: tuple
    def _check(self,scope):
        if scope!=self.scope or tuple(_model_digest(m) for m in self.members)!=self.member_ids:
            raise ValueError('crossfit scope or member state changed')
    def _arrays(self,X,include_candidates=True):
        B=[];P=[];X=np.asarray(X,float)
        if X.ndim!=2 or not np.isfinite(X).all():raise ValueError('query schema')
        for m in self.members:
            b=np.asarray(m.baseline.predict(X),float)
            if b.ndim!=2 or len(b)!=len(X) or not np.isfinite(b).all():raise ValueError('nonfinite or malformed baseline')
            if m.outcome_range is not None:b=np.clip(b,*m.outcome_range)
            p=b
            if include_candidates and m.candidate is not None:
                p=np.asarray(m.candidate.predict(X),float)
                if p.shape!=b.shape or not np.isfinite(p).all():raise ValueError('nonfinite or malformed candidate')
                if m.outcome_range is not None:p=np.clip(p,*m.outcome_range)
                p=b+m.audit.scale*(p-b)
            if B and b.shape!=B[0].shape:raise ValueError('inconsistent member outputs')
            B.append(b);P.append(p)
        self._check(self.scope)
        return np.asarray(B),np.asarray(P)
    def predict(self,X,*,scope,baseline=False):
        self._check(scope);use=not baseline and self.ensemble_enabled;B,P=self._arrays(X,include_candidates=use)
        return (P if use else B).mean(0)
    def predict_randomized(self,X,*,scope,rng,baseline=False):
        """Uniform member selection per row; caller supplies independent RNG."""
        self._check(scope);B,P=self._arrays(X,include_candidates=not baseline);q=B if baseline else P
        j=rng.integers(len(q),size=q.shape[1]);return q[j,np.arange(len(j))]
    def obligation(self,*,randomized=False):
        from crs_next.certificate import Evidence,Obligation
        self._check(self.scope)
        ref=_model_digest((self.member_ids,self.scope,self.ensemble_enabled,randomized,self.alpha,self.mixture_lower,self.ensemble_lower))
        metric='excess_randomized_row_mse' if randomized else 'excess_row_mse'
        if all(m.candidate is None for m in self.members) or (not randomized and not self.ensemble_enabled):
            return Obligation(ref,metric,self.scope,Evidence.EXACT,0.)
        if self.alpha is None:
            # No estimate of deterministic ensemble risk is implied by fold audit.
            raise ValueError('empirical crossfit has no population risk obligation')
        L=self.mixture_lower if randomized else self.ensemble_lower
        return Obligation(ref,metric,self.scope,Evidence.STATISTICAL,max(0.,-L),self.alpha,self.assumptions)


def fit_crossfit_policy(X,Y,fit_family,*,scope,folds=4,seed=431,alpha=None,outcome_range=None,method='betting',unlabeled=None):
    """Train on complement of each independently preassigned audit fold.

    fit_family(X_train,Y_train) returns (baseline, frozen candidate family).
    It must not use held-out rows, external audit labels, or target-test data.
    unlabeled, if provided, is independent representative covariate-only data,
    withheld from ALL model fitting and selection. Never use test covariates.
    Statistical guarantees concern the paired frozen ensemble or randomized
    baseline, NOT a refit on all labels and not individual outcomes.
    """
    X,Y=np.asarray(X,float),np.asarray(Y,float)
    if (X.ndim!=2 or Y.ndim!=2 or len(X)!=len(Y) or not len(X) or not X.shape[1] or not Y.shape[1]
        or not np.isfinite(X).all() or not np.isfinite(Y).all() or not isinstance(folds,int) or not 2<=folds<=len(X)
        or len(X)-int(np.ceil(len(X)/folds))<8 or not isinstance(scope,str) or not scope):raise ValueError('crossfit schema')
    if alpha is not None and (not 0<alpha<1 or outcome_range is None):raise ValueError('statistical parameters')
    if unlabeled is not None and alpha is None:raise ValueError('unlabeled correction requires statistical audit')
    beta=alpha/2 if alpha is not None and unlabeled is not None else 0.
    member_alpha=None if alpha is None else (alpha-beta)/folds
    ids=np.random.default_rng(seed).permutation(len(X)); members=[]
    for h in np.array_split(ids,folds):
        t=np.setdiff1d(np.arange(len(X)),h)
        b,p=fit_family(X[t],Y[t]);members.append(audit_member(b,p,X[h],Y[h],scope=scope,alpha=member_alpha,outcome_range=outcome_range,method=method))
    members=tuple(members); dig=tuple(_model_digest(m) for m in members)
    if alpha is None:return CrossfitCertificate(members,dig,scope,None,None,None,True,('empirical fold audits only',))
    lo,hi=map(float,outcome_range);R2=(hi-lo)**2
    L=float(np.mean([m.audit.lower_bound for m in members])); G=-R2/4
    if all(m.candidate is None for m in members) or len({m.baseline_id for m in members})==1:
        # Identical frozen deterministic baseline: baseline variance is zero.
        G=0.
    elif unlabeled is not None:
        temp=CrossfitCertificate(members,dig,scope,alpha,L,None,True,())
        B,P=temp._arrays(np.asarray(unlabeled,float));gap=variance_gap(B,P)
        G=max(G,float(gap.mean()-R2/4*np.sqrt(2*np.log(1/beta)/len(gap))))
    E=L+G
    assumptions=tuple(sorted({a for m in members for a in m.audit.assumptions}|{
        'fold assignment fixed independently of iid target rows; each member trained without its own audit rows',
        'union bound across dependent fold claims; uniform randomized member chosen independently of query',
        'deterministic ensemble gain includes disagreement correction',
        'trusted deterministic row-wise predictors finite throughout deployment; immutable audited state',
        *(['independent representative unlabeled covariates withheld from all model fitting and selection'] if unlabeled is not None else [])}))
    return CrossfitCertificate(members,dig,scope,alpha,L,E,E>0,assumptions)


def _cold_paths(X,A,Y,V,B):
    """Zero relation mass: historical values are RHS, not kernel features."""
    from .multirelation import standard,SHIFTS,RADII
    from .metricspace import parts,kernel,center
    x,v,_,_=standard(X,V);raw=parts(x,x);query=parts(v,x)
    rhs=np.column_stack((Y,A));mu=rhs.mean(0);rhs=rhs-mu;p=Y.shape[1];n=len(X)
    for radius in RADII:
        K=kernel(raw,None,(0.,radius));T=kernel(query,None,(0.,radius));E,G=center(K,T)
        e,Q=np.linalg.eigh((E+E.T)*.5);e=np.maximum(e,0.);F=Q.T@rhs;H=G@Q
        for l in SHIFTS:
            D=F/(e[:,None]+n*l);pred=mu+H@D
            yield (0.,radius,l),pred[:,:p],B-pred[:,p:],None


def directional_family(history,sv,co,X,Y,*,seed=431):
    """One OOF geometry and final solve for all cold-geometry directional gates.
    Reuses the mathematical computations from propose_directional_geometry.
    """
    from .multirelation import _xy,standard
    from .metricspace import parts,kernel,center
    from .invariantspace import splits
    from .directiontransfer import DirectionalGeometryModel,directional_weights
    X,Y=_xy(X,Y);A=history.predict(X);fs=splits(len(X),seed=seed);store={};loss={}
    for t,h in fs:
        for g,p,d,_ in _cold_paths(X[t],A[t],Y[t],X[h],A[h]):
            r=Y[h]-p;loss[g]=loss.get(g,0)+np.sum(r*r)
            if g not in store:store[g]=(np.empty_like(Y),np.empty_like(Y))
            store[g][0][h]=r;store[g][1][h]=d
    g=min(loss,key=loss.get);r,d=store[g]
    x,_,m,s=standard(X,X[:0]);K=kernel(parts(x,x),None,(0.,g[1]));E,_=center(K,K[:0]);rhs=np.column_stack((Y,A));mu=rhs.mean(0);coef=np.linalg.solve((E+E.T)*.5+len(X)*g[2]*np.eye(len(X)),rhs-mu)
    state=(x,m,s,K.mean(0),float(K.mean()),coef,mu)
    def model(basis,mode,stability=1.):
        w=directional_weights(r@basis,d@basis,None,mode=mode,seed=seed)*stability
        return DirectionalGeometryModel(history,basis.copy(),w,g,state)
    return model(sv,'none'),(model(co.basis,'hierarchical',co.stability),model(sv,'hierarchical'),model(sv,'global'))
