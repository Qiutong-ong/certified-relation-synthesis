"""Reference-calibrated multi-output relation geometry.
Frozen reference relations may be learned or exact domain operators. Every
candidate uses one matrix factorization for all outputs and reference RHS.
"""
from dataclasses import dataclass
import numpy as np
from .multirelation import _xy,standard,SHIFTS,RADII,MASSES,HistoricalRelations
from .metricspace import parts,kernel,center
from .invariantspace import splits


def simplex_fit(c,G):
    """Exact small convex quadratic over w>=0, sum(w)<=1; 1 or 2 refs."""
    c=np.asarray(c,float);G=np.asarray(G,float);k=len(c)
    if k not in (1,2) or G.shape!=(k,k):raise ValueError('one or two references')
    ws=[np.zeros(k)]
    for j in range(k):
        w=np.zeros(k);w[j]=np.clip(c[j]/max(G[j,j],1e-30),0.,1.);ws.append(w)
    if k==2:
        d=np.array([1.,-1.]);e=np.array([0.,1.]);t=np.clip(d@(c-G@e)/max(d@G@d,1e-30),0.,1.);ws.append(e+t*d)
        w=np.linalg.lstsq(G,c,rcond=1e-12)[0]
        if np.min(w)>=0 and w.sum()<=1:ws.append(w)
    return min(ws,key=lambda w:w@G@w-2*c@w)


def _refs(history,X,reference):
    A=history.predict(X);refs=[A]
    if reference is not None:refs.append(X@reference)
    return A,np.stack(refs,axis=-1)


def _paths(X,A,Y,R,V,B,S,*,masses=MASSES,transfer=True):
    x,v,*_=standard(X,V);a,b,*_=standard(A,B);raw=parts(x,x);query=parts(v,x)
    U=(a-a.mean(0))/np.sqrt(a.shape[1]);L=U@U.T;Tl=(b-a.mean(0))@U.T/np.sqrt(a.shape[1]);n,p=Y.shape;k=R.shape[-1]
    rhs=np.column_stack((Y,R.reshape(n,p*k)));mu=rhs.mean(0);rhs-=mu
    for radius in RADII:
        K,T=center(kernel(raw,None,(0.,radius)),kernel(query,None,(0.,radius)))
        use=transfer and n>=24 and U.shape[1]<=n//4
        if use:
            e,Q=np.linalg.eigh((K+K.T)*.5);e=np.maximum(e,0.);F=Q.T@rhs;J=Q.T@U
        for mass in masses:
            if not use:
                e,Q=np.linalg.eigh((K+mass*L+(K+mass*L).T)*.5);e=np.maximum(e,0.);F=Q.T@rhs
            TQ=(T+mass*Tl)@Q
            for l in SHIFTS:
                inv=1/(e+n*l);D=F*inv[:,None]
                if use and mass:
                    Z=J*inv[:,None];D-=mass*Z@np.linalg.solve(np.eye(U.shape[1])+mass*J.T@Z,J.T@D)
                    # Check the shifted system in its orthogonal basis.
                    r=(e+n*l)[:,None]*D+mass*J@(J.T@D)-F
                    if not np.isfinite(D).all() or np.linalg.norm(r)>1e-9*max(np.linalg.norm(F),1.):
                        full=K+mass*L;D0=np.linalg.solve((full+full.T)*.5+n*l*np.eye(n),rhs);pred=mu+(T+mass*Tl)@D0
                    else:pred=mu+TQ@D
                else:pred=mu+TQ@D
                yield (mass,radius,l),pred[:,:p],S-pred[:,p:].reshape(len(V),p,k)

@dataclass
class ReferenceGeometryModel:
    history:HistoricalRelations
    reference:np.ndarray|None
    config:tuple|None
    weights:np.ndarray
    state:tuple|None
    def predict(self,X):
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]!=len(self.history.mean) or not np.isfinite(X).all():raise ValueError('query schema')
        A,R=_refs(self.history,X,self.reference);p=A.shape[1]
        if self.config is None:return R@self.weights+self.state[0]*(1-self.weights.sum())
        x,a,m,s,am,ass,c,b,coef,mu=self.state;mass,rad,_=self.config
        K=kernel(parts((X-m)/s,x),None,(0.,rad))
        if mass:K+=mass*parts((A-am)/ass,a)[0]
        T=K-K.mean(1)[:,None]-c[None,:]+b;pred=mu+T@coef
        return pred[:,:p]+(R-pred[:,p:].reshape(len(X),p,len(self.weights)))@self.weights


def propose_reference_geometry(history,X,Y,*,reference=None,seed=431,groups=None,transfer=True,mode='adaptive',guard_reference=False):
    """Fit one shared geometry, calibrate source/domain reference weights OOF.
    'reference_residual' fixes the supplied physical reference at weight one;
    'source_residual' fixes the learned source at one; both restrict mass zero.
    """
    X,Y=_xy(X,Y)
    if reference is not None:
        reference=np.asarray(reference,float)
        if reference.shape!=(X.shape[1],Y.shape[1]) or not np.isfinite(reference).all():raise ValueError('reference schema')
    A,R=_refs(history,X,reference);k=R.shape[-1];p=Y.shape[1]
    if A.shape!=Y.shape or not np.isfinite(R).all():raise ValueError('reference shape')
    if mode not in ('adaptive','reference_residual','source_residual') or mode=='reference_residual' and k!=2:raise ValueError('mode')
    if guard_reference and (reference is None or mode!='adaptive'):raise ValueError('guard requires fixed reference and adaptive mode')
    stats={};foldstats={};baseline=[];masses=MASSES if mode=='adaptive' else (0.,)
    for t,h in splits(len(X),seed=seed,groups=groups):
        if guard_reference:baseline.append(float(np.sum((Y[h]-R[h,:,-1])**2)))
        seq=_paths(X[t],A[t],Y[t],R[t],X[h],A[h],R[h],masses=masses,transfer=transfer)
        if mode=='adaptive':
            from itertools import chain
            b=np.broadcast_to(Y[t].mean(0),Y[h].shape);seq=chain([(None,b,R[h]-b[:,:,None])],seq)
        for g,b,d in seq:
            r=(Y[h]-b).ravel();d=d.reshape(-1,k);e,c,G=stats.get(g,(0.,np.zeros(k),np.zeros((k,k))));f=(r@r,d.T@r,d.T@d);stats[g]=(e+f[0],c+f[1],G+f[2]);foldstats.setdefault(g,[]).append(f) if guard_reference else None
    best=None
    for g,(e,c,G) in stats.items():
        w=simplex_fit(c,G) if mode=='adaptive' else np.eye(k)[-1 if mode=='reference_residual' else 0]
        score=e-2*c@w+w@G@w
        if best is None or score<best[0]:best=(score,g,w)
    score,g,w=best
    if guard_reference:
        gains=[b-(e-2*c@w+w@G@w) for b,(e,c,G) in zip(baseline,foldstats[g])]
        if sum(baseline)<=64*np.finfo(float).eps*max(float(np.sum(Y*Y)),1e-30) or score>=.98*sum(baseline) or sum(v>0 for v in gains)<(len(baseline)//2+1):g=None;w=np.eye(k)[-1]
    if g is None:return ReferenceGeometryModel(history,reference,g,w,(Y.mean(0),))
    mass,rad,l=g;x,_,m,s=standard(X,X[:0]);a,_,am,ass=standard(A,A[:0]);K=kernel(parts(x,x),None,(0.,rad))+mass*parts(a,a)[0];E,_=center(K,K[:0]);rhs=np.column_stack((Y,R.reshape(len(X),p*k)));mu=rhs.mean(0);coef=np.linalg.solve((E+E.T)*.5+len(X)*l*np.eye(len(X)),rhs-mu)
    return ReferenceGeometryModel(history,reference,g,w,(x,a,m,s,am,ass,K.mean(0),float(K.mean()),coef,mu))


def compile_biharmonic(mask):
    """Eliminate interior missing pixels of the discrete bilaplacian.
    All missing pixels require two known boundary layers. Returned matrix maps
    row-major known pixels to row-major unknown pixels (unclipped).
    """
    mask=np.asarray(mask,bool)
    if mask.ndim!=2 or min(mask.shape)<5 or not mask.any() or mask[:2].any() or mask[-2:].any() or mask[:,:2].any() or mask[:,-2:].any():raise ValueError('interior mask requires two-pixel boundary')
    miss=np.flatnonzero(mask.ravel());obs=np.flatnonzero(~mask.ravel());mi={j:i for i,j in enumerate(miss)};oi={j:i for i,j in enumerate(obs)};n=mask.shape[1];M=np.zeros((len(miss),len(miss)));B=np.zeros((len(miss),len(obs)))
    stencil=[(0,0,20),(1,0,-8),(-1,0,-8),(0,1,-8),(0,-1,-8),(1,1,2),(1,-1,2),(-1,1,2),(-1,-1,2),(2,0,1),(-2,0,1),(0,2,1),(0,-2,1)]
    for i,j in enumerate(miss):
        for r,c,w in stencil:
            q=j+r*n+c
            if q in mi:M[i,mi[q]]=w
            else:B[i,oi[q]]=-w
    return np.linalg.solve(M,B).T


def learn_reference_residual(X,Y,reference,*,seed=431):
    """Learn historical corrections to a fixed known relation; freeze both."""
    from .multirelation import learn_historical_relations
    X,Y=_xy(X,Y);reference=np.asarray(reference,float)
    if reference.shape!=(X.shape[1],Y.shape[1]) or not np.isfinite(reference).all():raise ValueError('reference schema')
    h=learn_historical_relations(X,Y-X@reference,seed=seed)
    # For constant source features, the known relation must still act on new
    # values. Replace infinite scales only on the corresponding zero coeffs.
    s=np.where(np.isfinite(h.scale),h.scale,1.)
    return HistoricalRelations(h.mean,s,h.coef+s[:,None]*reference,h.offset+h.mean@reference)
