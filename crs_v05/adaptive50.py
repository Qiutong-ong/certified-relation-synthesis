"""Empirical convex transfer with out-of-fold evidence. No risk certificate."""
import numpy as np
from scipy.optimize import minimize
from .invariantspace import splits
from .localtransfer import pooled,transfer
from .multirelation import learn_historical_relations,_xy
from .referencegeometry import propose_reference_geometry
from .relationatlas import fit_relation_atlas

def weights(P,Y,prior):
    prior=np.asarray(prior,float)
    if P.shape!=(*Y.shape,len(prior)) or not np.isfinite(P).all() or not np.isfinite(Y).all() or np.min(prior)<0 or not np.isclose(prior.sum(),1):raise ValueError('invalid predictions')
    R=(P-Y[...,None]).reshape(-1,len(prior))
    G=R.T@R
    scale=max(float(prior@G@prior),1e-15)
    G=G/scale
    penalty=2/len(Y)
    fit=minimize(lambda w:w@G@w+penalty*np.sum((w-prior)**2),prior,
        jac=lambda w:2*(G@w+penalty*(w-prior)),bounds=[(0,1)]*len(prior),
        constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)},
        method='SLSQP',options={'ftol':1e-10})
    w=np.maximum(fit.x,0)
    return w/w.sum() if fit.success and np.isfinite(w).all() and w.sum()>0 else prior

def predict(S,A,X,Y,V,seed=431):
    S,A=_xy(S,A)
    X,Y=_xy(X,Y)
    V=np.asarray(V,float)
    if len(X)<16 or A.shape[1]!=Y.shape[1] or X.shape[1]!=S.shape[1]:raise ValueError('incompatible training rows')
    hist=learn_historical_relations(S,A,seed=seed)
    def candidates(t,v):
        x,y=X[t],Y[t]
        g=propose_reference_geometry(hist,x,y,seed=seed).predict(v)
        l=transfer(S,A,x,y,v,False)
        r=pooled(S,A,x,y,np.vstack((x,v)))
        shift=r[len(t):]+(y-r[:len(t)]).mean(0)
        cold=fit_relation_atlas(None,x,y,mode='cold',seed=seed).predict(v)
        return np.stack([g,l,r[len(t):],shift,cold,np.broadcast_to(y.mean(0),g.shape)],-1)
    prior=[.125,.125,.75,0,0,0] if Y.shape[1]==1 else [.5,.5,0,0,0,0]
    P=np.empty((*Y.shape,6))
    for t,h in splits(len(X),seed=seed):P[h]=candidates(t,X[h])
    w=weights(P,Y,prior)
    return candidates(np.arange(len(X)),V)@w,w
