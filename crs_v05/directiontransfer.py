"""Evidence-gated directional transfer from a frozen source relation.
A source-only orthonormal response basis separates transferable degrees of
freedom. No target test inputs or labels are used in admission.
"""
from dataclasses import dataclass
import numpy as np
from .multirelation import _xy
from .invariantspace import splits


def source_basis(correction):
    D=np.asarray(correction,float)
    if D.ndim!=2 or not D.size or not np.isfinite(D).all():raise ValueError('source corrections')
    _,s,V=np.linalg.svd(D,full_matrices=False)
    keep=s>max(s[0]*1e-10,1e-14)
    return V[keep].T.copy()


def directional_weights(R,D,groups,*,mode='robust',seed=431):
    """Fit bounded gates in orthonormal response coordinates.
    robust: each group must support a positive slope; cap at its minimizer,
    shrink with a four-observation residual-energy penalty and require gain.
    This is a finite-sample empirical safeguard, not a population certificate.
    """
    R,D=np.asarray(R,float),np.asarray(D,float)
    if R.ndim!=2 or R.shape!=D.shape or len(R)<8 or not np.isfinite(R).all() or not np.isfinite(D).all():raise ValueError('direction moments')
    if mode not in ('robust','hierarchical','diagonal','global','full','none'):raise ValueError('mode')
    k=R.shape[1]
    if not k:return np.empty(0)
    if mode=='none':return np.zeros(k)
    if mode=='full':return np.ones(k)
    C=np.sum(R*D,axis=0);Q=np.sum(D*D,axis=0)
    if mode=='global':return np.full(k,np.clip(C.sum()/max(Q.sum(),1e-30),0,1))
    w=np.clip(np.divide(C,Q,out=np.zeros_like(C),where=Q>1e-30),0,1)
    if mode=='diagonal':return w
    fs=splits(len(R),groups=groups,seed=seed)
    c=np.array([np.sum(R[h]*D[h],axis=0) for _,h in fs]);q=np.array([np.sum(D[h]**2,axis=0) for _,h in fs]);e=np.sum(R**2,axis=0)
    if mode=='hierarchical':
        # First retain a common transferable component, then identify only
        # signed direction deviations with consistent group evidence.
        cg=c.sum(1);qg=q.sum(1);okg=qg>max(1e-30,float(Q.sum())*1e-12)
        ratios=np.divide(cg,qg,out=np.full_like(cg,np.inf),where=okg)
        w0=float(np.clip(min(C.sum()/max(Q.sum(),1e-30),1.8*np.min(ratios)),0,1)) if okg.sum()>=2 else 0.
        z=c-w0*q;total=z.sum(0);sgn=np.sign(total);signed=z*sgn
        usable=q>np.maximum(1e-30,Q[None,:]*1e-12)
        slope=np.divide(signed,q,out=np.full_like(q,np.inf),where=usable)
        rem=np.sum((R-w0*D)**2,axis=0)
        a=np.minimum(np.maximum(0,np.min(slope,axis=0)),np.abs(total)/np.maximum(Q+4*rem/len(R),1e-30))
        delta=np.clip(sgn*a,-w0,1-w0);gain=2*z*delta-q*delta**2
        ok=(usable.sum(0)>=2)&np.all((gain>=0)|~usable,axis=0)&(gain.sum(0)>.01*rem)&(Q>64*np.finfo(float).eps*np.maximum(e,1e-30))
        return w0+np.where(ok,delta,0.)
    # Orthogonal directions are independently additive in squared-error risk.
    # A near-zero direction or an unsupported group is not an admissible gate.
    usable=q>np.maximum(1e-30,Q[None,:]*1e-12)
    slope=np.divide(c,q,out=np.full_like(c,np.inf),where=usable)
    floor=np.min(slope,axis=0)
    w=np.minimum(np.clip(floor,0,1),np.clip(C/np.maximum(Q+4*e/len(R),1e-30),0,1))
    gain=2*c*w-q*w*w
    # Require gain in every group containing correction energy, and at least 1% pooled directional gain.
    ok=(usable.sum(0)>=2)&np.all((gain>=0)|~usable,axis=0)&(gain.sum(0)>.01*e)&(Q>64*np.finfo(float).eps*np.maximum(e,1e-30))
    return np.where(ok,w,0.)

@dataclass
class DirectionalModel:
    history:object
    reference:np.ndarray
    basis:np.ndarray
    weights:np.ndarray
    def predict(self,X):
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]!=self.reference.shape[0] or not np.isfinite(X).all():raise ValueError('query schema')
        base=X@self.reference
        if not np.any(self.weights):return base
        return base+(((self.history.predict(X)-base)@self.basis)*self.weights)@self.basis.T


def propose_directional_transfer(history,reference,basis,X,Y,*,groups=None,seed=431,mode='robust'):
    X,Y=_xy(X,Y);reference=np.asarray(reference,float);basis=np.asarray(basis,float)
    if reference.shape!=(X.shape[1],Y.shape[1]) or basis.ndim!=2 or basis.shape[0]!=Y.shape[1] or not np.isfinite(reference).all() or not np.isfinite(basis).all() or not np.allclose(basis.T@basis,np.eye(basis.shape[1]),atol=1e-10,rtol=0):raise ValueError('reference/basis schema')
    B=X@reference;R=(Y-B)@basis;D=(history.predict(X)-B)@basis
    w=directional_weights(R,D,groups,mode=mode,seed=seed)
    return DirectionalModel(history,reference.copy(),basis.copy(),w)

@dataclass
class DirectionalGeometryModel:
    history:object
    basis:np.ndarray
    weights:np.ndarray
    config:tuple
    state:tuple
    def predict(self,X):
        from .metricspace import parts,kernel
        X=np.asarray(X,float);x,m,s,c,b,coef,mu=self.state
        if X.ndim!=2 or X.shape[1]!=len(m) or not np.isfinite(X).all():raise ValueError('query schema')
        K=kernel(parts((X-m)/s,x),None,(0.,self.config[1]));T=K-K.mean(1)[:,None]-c[None,:]+b;P=mu+T@coef;p=self.basis.shape[0]
        if not np.any(self.weights):return P[:,:p]
        return P[:,:p]+(((self.history.predict(X)-P[:,p:])@self.basis)*self.weights)@self.basis.T


def propose_directional_geometry(history,basis,X,Y,*,groups=None,seed=431,mode='robust'):
    """Cold geometry with source-only directional corrections.
    Select the cold kernel using only cold OOF losses, then estimate direction
    gates from OOF residuals. Internal OOF estimates are selection-dependent;
    use independent target holdouts for evaluation.
    """
    from .multirelation import _candidates,standard
    from .metricspace import parts,kernel,center
    X,Y=_xy(X,Y);A=history.predict(X);basis=np.asarray(basis,float)
    if A.shape!=Y.shape or basis.ndim!=2 or basis.shape[0]!=Y.shape[1] or not np.isfinite(basis).all() or not np.allclose(basis.T@basis,np.eye(basis.shape[1]),atol=1e-10,rtol=0):raise ValueError('basis schema')
    fs=splits(len(X),seed=seed,groups=groups);store={};loss={}
    for t,h in fs:
        for g,p,d,_ in _candidates(X[t],A[t],Y[t],X[h],A[h],masses=(0.,)):
            r=Y[h]-p;loss[g]=loss.get(g,0)+np.sum(r*r)
            if g not in store:store[g]=(np.empty((len(X),basis.shape[1])),np.empty((len(X),basis.shape[1])))
            store[g][0][h]=r@basis;store[g][1][h]=d@basis
    g=min(loss,key=loss.get);r,d=store[g];w=directional_weights(r,d,groups,mode=mode,seed=seed)
    x,_,m,s=standard(X,X[:0]);K=kernel(parts(x,x),None,(0.,g[1]));E,_=center(K,K[:0]);rhs=np.column_stack((Y,A));mu=rhs.mean(0);coef=np.linalg.solve((E+E.T)*.5+len(X)*g[2]*np.eye(len(X)),rhs-mu)
    return DirectionalGeometryModel(history,basis.copy(),w,g,(x,m,s,K.mean(0),float(K.mean()),coef,mu))
