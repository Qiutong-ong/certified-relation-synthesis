"""Learn a constant-preserving stencil and a local residual on square gaps."""
import numpy as np
from scipy.spatial.distance import cdist
from .referencegeometry import compile_biharmonic
from .adaptive50 import weights
from .invariantspace import splits

def operators(k):
    if k<5:raise ValueError('need two border layers')
    mask=np.zeros((k,k),bool)
    mask[2:-2,2:-2]=True
    d=cdist(np.argwhere(~mask),np.argwhere(mask))
    W=d**-2
    return mask,compile_biharmonic(mask),W/W.sum(0)

def candidates(S,A,V,mask,H):
    # Augment only fitting blocks. Center and scale by observed pixels.
    def transform(X):
        m=X.mean(1,keepdims=True)
        s=np.maximum(X.std(1,keepdims=True),1e-8)
        return (X-m)/s,m,s
    Z,m,s=transform(S)
    U,b,t=transform(V)
    B=np.empty((len(S),*mask.shape))
    B[:,~mask]=Z
    B[:,mask]=(A-m)/s
    B=np.concatenate([np.rot90(y,i,(1,2)) for y in (B,B[:,:,::-1]) for i in range(4)])
    x=B[:,~mask]
    r=B[:,mask]-x@H
    coef=np.linalg.solve(x.T@x+.01*len(x)*np.eye(x.shape[1]),x.T@r)
    linear=U@coef
    # Compare both orientations of the centered height profile.
    residual=r-x@coef
    similarity=U@x.T/x.shape[1]
    j=np.argpartition(-abs(similarity),15,axis=1)[:,:16]
    a=np.take_along_axis(similarity,j,axis=1)
    w=np.sign(a)*np.exp(16*(abs(a)-abs(a).max(1,keepdims=True)))
    local=np.einsum('ij,ijk->ik',w,residual[j])/np.maximum(abs(w).sum(1,keepdims=True),1e-12)
    return np.stack([V@H,V@H+t*linear,V@H+t*(linear+local)],-1)

def fill(S,A,X,Y,V,k,seed=5011):
    mask,H,_=operators(k)
    if len(X)<8 or len(X)!=len(Y) or len(S)!=len(A):raise ValueError('training rows')
    P=np.empty((*Y.shape,3))
    for t,h in splits(len(X),seed=seed):
        P[h]=candidates(np.vstack((S,X[t])),np.vstack((A,Y[t])),X[h],mask,H)
    w=weights(P,Y,[.25,.5,.25])
    Q=candidates(np.vstack((S,X)),np.vstack((A,Y)),V,mask,H)
    return Q@w,w,Q

def spatial_predict(S,A,X,Y,V,k,seed=5011):
    """Allow the target to reject the entire external source bank."""
    from scipy.interpolate import RBFInterpolator
    mask,H,_=operators(k)
    T=RBFInterpolator(np.argwhere(~mask),np.eye(H.shape[0]),kernel='thin_plate_spline')(np.argwhere(mask)).T
    X,Y,V,S,A=[np.asarray(v,float) for v in (X,Y,V,S,A)]
    if any(v.ndim!=2 or v.shape[1]!=n or not np.isfinite(v).all() for v,n in zip((X,Y,V,S,A),(len(H),H.shape[1],len(H),len(H),H.shape[1]))) or len(X)!=len(Y) or len(S)!=len(A) or len(X)<8:
        raise ValueError('invalid spatial observations')
    def bank(t,v):
        joint=candidates(np.vstack([S,X[t]]),np.vstack([A,Y[t]]),v,mask,H)
        target=candidates(X[t],Y[t],v,mask,H)
        return np.concatenate((joint,target[:,:,1:],(v@T)[:,:,None]),axis=2)
    P=np.empty((*Y.shape,6))
    for t,h in splits(len(X),seed=seed):P[h]=bank(t,X[h])
    w=weights(P,Y,[.25,.05,.15,.10,.15,.30])
    Q=bank(np.arange(len(X)),V)
    return Q@w,w,Q
