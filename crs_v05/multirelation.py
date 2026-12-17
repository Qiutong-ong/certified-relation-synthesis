"""Shared multi-output relation adaptation (SECA.35).
Historical predictors are frozen. Fit a source-conditioned kernel and a
calibrated historical prior using target-training folds only.
"""
from dataclasses import dataclass
import numpy as np
from .metricspace import parts, center, kernel

def standard(X,V):
    m=X.mean(0);s=X.std(0);s=np.where(s>1e-10*np.maximum(1.,np.abs(m)),s,np.inf)
    return (X-m)/s,(V-m)/s,m,s
from .invariantspace import splits

SHIFTS=(.0001,.001,.01,.1,1.)
RADII=(.5,2.)
MASSES=(0.,1.,4.)


def _xy(X,Y):
    X,Y=np.asarray(X,float),np.asarray(Y,float)
    if X.ndim!=2 or Y.ndim!=2 or len(X)!=len(Y) or len(X)<8 or not X.shape[1] or not Y.shape[1] or not np.isfinite(X).all() or not np.isfinite(Y).all():raise ValueError('invalid multi-output observations')
    return X,Y

@dataclass
class HistoricalRelations:
    mean:np.ndarray
    scale:np.ndarray
    coef:np.ndarray
    offset:np.ndarray
    def predict(self,X):
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]!=len(self.mean) or not np.isfinite(X).all():raise ValueError('invalid historical query')
        return (X-self.mean)/self.scale@self.coef+self.offset


def learn_historical_relations(X,Y,*,seed=431):
    X,Y=_xy(X,Y);err=np.zeros(len(SHIFTS))
    def fit(t,h):
        x,v,m,s=standard(X[t],X[h]);ym=Y[t].mean(0);e,u=np.linalg.eigh(x@x.T/x.shape[1]);e=np.maximum(e,0);b=u.T@(Y[t]-ym)
        return v@x.T/x.shape[1],u,e,b,ym,m,s,x
    for t,h in splits(len(X),seed=seed):
        T,u,e,b,ym,*_=fit(t,h);T=T@u
        for j,l in enumerate(SHIFTS):err[j]+=np.sum((ym+T@(b/(e[:,None]+len(t)*l))-Y[h])**2)
    j=int(np.argmin(err));_,u,e,b,ym,m,s,x=fit(np.arange(len(X)),np.arange(0));coef=x.T@ (u@(b/(e[:,None]+len(X)*SHIFTS[j])))/x.shape[1]
    return HistoricalRelations(m,s,coef,ym)


def _candidates(X,A,Y,V,B,*,masses=MASSES,radii=RADII,prior=True,fit=False):
    """All outputs and both right-hand sides share each spectral factorization."""
    x,v,m,s=standard(X,V);a,b,am,ass=standard(A,B);raw=parts(x,x);query=parts(v,x)
    L=parts(a,a)[0];Tlaw=parts(b,a)[0];Lc,Tlc=center(L,Tlaw)
    rhs=np.column_stack((Y,A)) if prior else Y;mu=rhs.mean(0);rhs=rhs-mu;p=Y.shape[1];n=len(X)
    for radius in radii:
        K=kernel(raw,None,(0.,radius));T=kernel(query,None,(0.,radius));Kc,Tc=center(K,T)
        for mass in masses:
            E=Kc+mass*Lc;G=Tc+mass*Tlc;e,Q=np.linalg.eigh((E+E.T)*.5);e=np.maximum(e,0.);F=Q.T@rhs;H=G@Q
            for l in SHIFTS:
                D=F/(e[:,None]+n*l)
                pred=mu+H@D;p0=pred[:,:p];delta=B-pred[:,p:] if prior else np.zeros_like(p0)
                state=None
                if fit:
                    full=K+mass*L
                    state=(x,a,m,s,am,ass,mass,radius,full.mean(0),float(full.mean()),Q@D,mu)
                yield (mass,radius,l),p0,delta,state

@dataclass
class MultiRelationModel:
    history:HistoricalRelations|None
    state:tuple
    weight:float
    config:tuple
    def predict(self,X):
        X=np.asarray(X,float);x,a,m,s,am,ass,mass,radius,c,b,coef,mu=self.state
        if X.ndim!=2 or X.shape[1]!=len(m) or not np.isfinite(X).all():raise ValueError('invalid query')
        A=self.history.predict(X) if self.history is not None else np.empty((len(X),0));T=kernel(parts((X-m)/s,x),None,(0.,radius))
        if mass:T+=mass*parts((A-am)/ass,a)[0]
        T=T-T.mean(1)[:,None]-c[None,:]+b;pred=mu+T@coef;p=pred.shape[1] if self.history is None else A.shape[1]
        return pred[:,:p]+self.weight*(A-pred[:,p:]) if self.history is not None else pred


def propose_multi_relation(history,X,Y,*,seed=431,groups=None,mode='adaptive'):
    """Mode cold, residual, relation, adaptive. Validation chooses one common
    geometry/shift and one bounded source-prior coefficient for all outputs.
    """
    X,Y=_xy(X,Y)
    if mode not in ('cold','residual','relation','adaptive'):raise ValueError('mode')
    if mode=='cold':history=None
    if history is None and mode!='cold':raise ValueError('history required')
    A=history.predict(X) if history is not None else np.empty((len(X),0))
    if history is not None and (A.shape!=Y.shape or not np.isfinite(A).all()):raise ValueError('invalid source predictions')
    masses=MASSES if mode in ('relation','adaptive') else (0.,)
    stats={}
    for t,h in splits(len(X),seed=seed,groups=groups):
        # One fold-local common scaling: each output's error is in original units.
        for g,p,d,_ in _candidates(X[t],A[t],Y[t],X[h],A[h],masses=masses,prior=history is not None):
            r=Y[h]-p;v=np.array([np.sum(r*r),np.sum(d*r),np.sum(d*d)])
            stats[g]=stats.get(g,0)+v
    best=None
    for g,(e,c,q) in stats.items():
        w=1. if mode=='residual' else float(np.clip(c/max(q,1e-30),0.,1.)) if mode=='adaptive' else 0.
        score=e-2*w*c+w*w*q
        if best is None or score<best[0]:best=(score,g,w)
    if best is None:raise ValueError('no validation folds')
    _,g,w=best
    # Only one final factorization, no computation of other shifts.
    mass,radius,l=g;x,_,m,s=standard(X,X[:0]);a,_,am,ass=standard(A,A[:0]);K=kernel(parts(x,x),None,(0.,radius))+mass*parts(a,a)[0];E,_=center(K,K[:0]);rhs=np.column_stack((Y,A)) if history is not None else Y;mu=rhs.mean(0)
    coef=np.linalg.solve((E+E.T)*.5+len(X)*l*np.eye(len(X)),rhs-mu)
    state=(x,a,m,s,am,ass,mass,radius,K.mean(0),float(K.mean()),coef,mu)
    return MultiRelationModel(history,state,w,g)
