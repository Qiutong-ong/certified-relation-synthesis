"""Local transfer by source-relative similarity and target residual fitting."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import binomtest
from .multirelation import _xy

def smooth(X,Y,V):
    # Average over fixed length scales and regularizations, no test tuning.
    D=cdist(X,X,'sqeuclidean')/X.shape[1]
    J=cdist(V,X,'sqeuclidean')/X.shape[1]
    mu=Y.mean(0)
    predictions=[]
    for r,l in ((.45,.25),(1.5,.5),(4.,.15)):
        K=np.exp(-D/r)+X@X.T/X.shape[1]
        L=np.exp(-J/r)+V@X.T/X.shape[1]
        predictions.append(mu+L@np.linalg.solve(K+l*np.eye(len(X)),Y-mu))
    return np.mean(predictions,0)

def transfer(S,A,X,Y,V,local=True):
    S,A=_xy(S,A)
    X,Y=_xy(X,Y)
    V=np.asarray(V,float)
    if not np.isfinite(V).all() or A.shape[1]!=Y.shape[1]:raise ValueError('schema')
    mu=S.mean(0)
    scale=np.where(S.std(0)>1e-7,S.std(0),1.)
    S,X,V=[(z-mu)/scale for z in (S,X,V)]
    q=Y.shape[1]
    # Source ridge and radial references. Local weighting compares
    # distance to source with the typical nearest neighbour within the source.
    U=np.vstack([X,V])
    d=S.shape[1]
    D=cdist(S,S,'sqeuclidean')/d
    J=cdist(U,S,'sqeuclidean')/d
    K=S@S.T/d
    L=U@S.T/d
    a=A.mean(0)
    linear=a+L@np.linalg.solve(K+1.5*np.eye(len(S)),A-a)
    radial=a+(L+np.exp(-J/2))@np.linalg.solve(K+np.exp(-D/2)+.6*np.eye(len(S)),A-a)
    if local:
        radius=max(np.median(np.partition(D,5,axis=1)[:,5]),1e-8)
        w=1/(1+np.partition(J,4,axis=1)[:,4:5]/radius)
    else:w=.5
    R=linear+w*(radial-linear)
    # Fit a varying offset and a smooth residual around the source relation.
    residual=Y-R[:len(X)]
    center=X.mean(0)
    z=(X-center)
    v=(V-center)
    pred=smooth(z,residual,v)
    return R[len(X):]+.65*pred+.20*residual.mean(0)

def certify(y,b,p,alpha=.05):
    y,b,p=[np.asarray(z,float) for z in (y,b,p)]
    if y.ndim!=2 or not y.size or y.shape!=b.shape or b.shape!=p.shape or not 0<alpha<1 or any(not np.isfinite(z).all() or z.min()<0 or z.max()>1 for z in (y,b,p)):raise ValueError('bounded predictions required')
    g=((y-b)**2-(y-p)**2).mean(1)
    wins=int((g>0).sum())
    sign=float(binomtest(wins,len(y),.5,alternative='greater').pvalue)
    # Lower bound over ALL bounded outcomes. For iid rows a fixed bound
    # must hold before seeing audit inputs. Enforce it via a displacement cap.
    return sign,wins,g

def bounded_step(b,p,limit):
    if not 0<limit<=1:raise ValueError('limit')
    worst=np.maximum(p*p-b*b,(1-p)**2-(1-b)**2).mean(1)
    return b+(p-b)*np.minimum(1.,limit/np.maximum(worst,1e-15))[:,None]

def audit(y,b,p,limit=.05,alpha=.05):
    sign,wins,g=certify(y,b,bounded_step(b,p,limit),alpha)
    # Under E[g]<=0, nonnegative product has expectation <=1.
    log_e=np.log1p(.95*g/limit).sum()
    return dict(wins=wins,sign_p=sign,log_e=float(log_e),mse_pass=bool(log_e>=-np.log(alpha)),sign_pass=bool(sign<=alpha))

def predict49(S,A,X,Y,V,seed=431,local=True):
    from .multirelation import learn_historical_relations
    from .referencegeometry import propose_reference_geometry
    hist=learn_historical_relations(S,A,seed=seed)
    ref=propose_reference_geometry(hist,X,Y,seed=seed)
    return .5*(ref.predict(V)+transfer(S,A,X,Y,V,local))

def pooled(S,A,X,Y,V):
    Z=np.vstack([S,X])
    B=np.vstack([A,Y])
    m=Z.mean(0)
    s=np.maximum(Z.std(0),1e-8)
    Z=(Z-m)/s
    W=np.linalg.solve(Z.T@Z+.05*len(Z)*np.eye(Z.shape[1]),Z.T@(B-B.mean(0)))
    return B.mean(0)+(V-m)/s@W

def predict_scalar(S,A,X,Y,V,seed=431):
    return .75*pooled(S,A,X,Y,V)+.25*predict49(S,A,X,Y,V,seed)

def predict(S,A,X,Y,V,seed=431):
    """Experimental regression rule. Responses are 2-D, aligned across domains."""
    S,A=_xy(S,A)
    X,Y=_xy(X,Y)
    if A.shape[1]!=Y.shape[1] or S.shape[1]!=X.shape[1]:raise ValueError('schema')
    if Y.shape[1]==1:return predict_scalar(S,A,X,Y,V,seed)
    return predict49(S,A,X,Y,V,seed,False)

def approve(log_e,alpha=.05):
    """Equal audit counts per stratum within each fold. One budget at a time.
    Each entry sums independent row log factors for one frozen fold.
    Returns a decision for the entire uniform mixture, never a single class.
    """
    e=np.asarray(log_e,float)
    if e.ndim!=2 or not e.size or not np.isfinite(e).all() or not 0<alpha<1:
        raise ValueError('strata by folds required')
    return bool(np.all(e.sum(axis=0)>=np.log(e.shape[1]/alpha)))
