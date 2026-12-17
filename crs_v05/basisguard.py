"""Source-domain taper for nonlinear historical correction (empirical transfer).
Input coordinates must already be normalized using source-only statistics.
The taper is a predictive policy, not a population-risk certificate. A
polynomial is never evaluated in rows outside the declared outer box.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve
from .basiscompile import CompiledBasis


def _ridge(X,Y,lam):
    m=X.mean(0);b=Y.mean(0);z=X-m
    if z.shape[1]>len(z):a=z.T@solve(z@z.T+lam*np.eye(len(z)),Y-b,assume_a='pos')
    else:a=solve(z.T@z+lam*np.eye(z.shape[1]),z.T@(Y-b),assume_a='pos')
    return a,b-m@a


def _gate(X,inner,outer):
    # Shared source-normalized box; 1 on inner box, 0 outside outer box.
    return np.clip((outer-np.max(np.abs(X),axis=1))/(outer-inner),0.,1.)


def _simplex(D,r):
    # Convex quadratic over two weights >=0, sum <=1; check edges + interior.
    d=D.reshape(-1,2);r=r.ravel();cand=[np.zeros(2)]
    for i in range(2):
        z=d[:,i];q=z@z;w=np.zeros(2);w[i]=np.clip((z@r)/q,0,1) if q>0 else 0.;cand.append(w)
    z=d[:,0]-d[:,1];q=z@z;t=np.clip(z@(r-d[:,1])/q,0,1) if q>0 else 1.;cand.append(np.array([t,1-t]))
    w=np.linalg.lstsq(d,r,rcond=None)[0]
    if np.all(w>=0) and w.sum()<=1:cand.append(w)
    return min(cand,key=lambda w:np.sum((r-d@w)**2))


def _frozen(a):
    a=np.ascontiguousarray(a,dtype=float);return np.frombuffer(a.tobytes(),dtype=float).reshape(a.shape)


@dataclass(frozen=True)
class GuardedBasisTransfer:
    reference:CompiledBasis
    affine:tuple
    cold:tuple
    affine_fit:tuple
    delta_fit:tuple|None
    weights:tuple
    inner:float
    outer:float

    def _query(self,X,scope):return self.reference._query(X,scope)

    def corrections(self,X,*,scope):
        X=self._query(X,scope);a,b=self.affine;d,e=self.affine_fit
        da=X@(a-d)+(b-e);dp=da.copy();g=_gate(X,self.inner,self.outer);good=g>0
        if self.delta_fit is not None and good.any():
            xx=X[good];f,h=self.delta_fit
            delta=self.reference.predict(xx,scope=scope)-(xx@a+b)-(xx@f+h)
            dp[good]+=g[good,None]*delta
        return np.stack((da,dp),axis=-1)

    def predict(self,X,*,scope):
        X=self._query(X,scope);a,b=self.cold;p=X@a+b
        if any(self.weights):p+=self.corrections(X,scope=scope)@np.asarray(self.weights)
        if not np.all(np.isfinite(p)):raise ValueError('nonfinite prediction')
        return p


def fit_guarded_basis_transfer(reference,affine,X,Y,X_audit,Y_audit,*,scope,inner=1.,outer=1.5,lam=1.):
    """Frozen source reference, disjoint fit/audit supplied by caller.
    Fits nonlinear departure only on training rows inside the outer source box.
    Outside that box the historical correction reduces to the affine correction.
    No statistical certificate is issued by this empirical selection procedure.
    """
    if type(reference) is not CompiledBasis or reference.radius is not None or any(reference.residual):raise ValueError('full reference required')
    if not np.isfinite([inner,outer,lam]).all() or not 0<=inner<outer or lam<=0:raise ValueError('invalid gate/ridge')
    X=reference._query(X,scope);V=reference._query(X_audit,scope);Y=np.asarray(Y,float);Z=np.asarray(Y_audit,float);a,b=map(lambda t:np.asarray(t,float),affine);q=len(reference.ports[1])
    if len(X)<2 or len(V)<1 or Y.shape!=(len(X),q) or Z.shape!=(len(V),q) or a.shape!=(X.shape[1],q) or b.shape!=(q,) or not all(np.isfinite(v).all() for v in (Y,Z,a,b)):raise ValueError('invalid training data')
    cold=_ridge(X,Y,lam);af=_ridge(X,X@a+b,lam);g=_gate(X,inner,outer);good=g>0;delta=None
    if good.sum()>=8:
        xx=X[good];delta=_ridge(xx,reference.predict(xx,scope=scope)-(xx@a+b),lam)
    freeze=lambda pair:tuple(_frozen(v) for v in pair)
    args=(reference,freeze((a,b)),freeze(cold),freeze(af),None if delta is None else freeze(delta));model=GuardedBasisTransfer(*args,(0.,0.),inner,outer)
    w=_simplex(model.corrections(V,scope=scope),Z-model.predict(V,scope=scope))
    return GuardedBasisTransfer(*args,tuple(map(float,w)),inner,outer)
