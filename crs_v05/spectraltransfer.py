"""SECA.34: transfer a base kernel resolvent across low-rank relation updates.
An optional additive relation kernel, not an approximation to changing an RBF
lengthscale or metric. Mathematical residual bounds are in exact arithmetic.
"""
from dataclasses import dataclass
import numpy as np
from .metricspace import standard, center, kernel, PENALTIES, MetricResult
from .geometryexec import paired_parts, linear, law_values
from .metricspace import parts
from .invariantspace import propose_conditional
from .adaptivegeometry import _score

MASSES=(0.,.25,1.,4.)
RADII=(.5,2.)


def resolvent_family(K,U,y,shifts,masses=MASSES,*,transfer=True):
    """Solve (K + m U U.T + s I) alpha=y for every m,s.

    K is symmetric PSD (up to roundoff), shifts positive, masses nonnegative.
    Use a shared eigenspace with small Woodbury corrections, checking the
    original-system residual. Fall back to an independent spectral solve.
    Returned bounds are residual/shift, not rigorous floating-point intervals.
    """
    K,U,y,shifts=map(lambda v:np.asarray(v,float),(K,U,y,shifts));masses=np.asarray(masses,float)
    n=len(y)
    if K.shape!=(n,n) or U.ndim!=2 or len(U)!=n or y.shape!=(n,) or not n or shifts.ndim!=1 or masses.ndim!=1 or not len(shifts) or not len(masses) or not all(np.isfinite(v).all() for v in (K,U,y,shifts,masses)) or np.any(shifts<=0) or np.any(masses<0):raise ValueError('invalid resolvent family')
    K=(K+K.T)*.5
    # Small or single-configuration problems have little amortization.
    transfer=bool(transfer and len(masses)>1 and n>=24 and 0<U.shape[1]<=n//4)
    gram=None
    def direct(m):
        nonlocal gram
        if gram is None:gram=U@U.T
        e,Q=np.linalg.eigh(K+m*gram)
        if np.min(e)+np.min(shifts)<=0:raise np.linalg.LinAlgError("nonpositive shifted kernel")
        return Q@((Q.T@y)[:,None]/(e[:,None]+shifts))
    def residual(a,m):return np.linalg.norm(K@a+m*(U@(U.T@a))+a*shifts-y[:,None],axis=0)
    result=[];bounds=[];fallback=0
    if transfer:
        e,Q=np.linalg.eigh(K)
        if np.min(e)+np.min(shifts)<=0:raise np.linalg.LinAlgError("nonpositive shifted kernel")
        F=Q.T@U;b=Q.T@y;inv=1./(e[:,None]+shifts);base=b[:,None]*inv
        # Each shift gets its own low-dimensional relation resolvent.
        Z=inv.T[:,:,None]*F[None,:,:];G=F.T[None,:,:]@Z;h=base.T@F
    for m in masses:
        if transfer:
            try:
                if m and U.shape[1]:
                    c=np.linalg.solve(np.eye(U.shape[1])[None,:,:]+m*G,h[:,:,None])[:,:,0]
                    a=Q@(base-m*(Z@c[:,:,None])[:,:,0].T)
                else:a=Q@base
                r=residual(a,m)
                if not np.isfinite(r).all() or np.any(r>1e-9*max(np.linalg.norm(y),1.)):raise FloatingPointError('residual')
            except (np.linalg.LinAlgError,FloatingPointError):
                a=direct(m);r=residual(a,m);fallback+=1
        else:a=direct(m);r=residual(a,m)
        if not np.isfinite(a).all() or not np.isfinite(r).all() or np.any(r>1e-8*max(np.linalg.norm(y),1.)):raise FloatingPointError('unresolved kernel residual')
        result.append(a);bounds.append(r/shifts)
    return result,np.array(bounds),fallback


def additive_paths(X,A,y,V,W,laws,*,radii=RADII,masses=MASSES,transfer=True,fit=False):
    x,v,m,s=standard(X,V);a,w,am,ass=standard(A,W)
    raw,vr=paired_parts(x,v);n=len(y);ym=float(y.mean());yc=y-ym
    U=(a-a.mean(0))/np.sqrt(max(a.shape[1],1));L=linear(a,a);Tlaw=linear(w,a)
    out=[];states=[];bounds=[];fallback=0
    for radius in radii:
        K=kernel(raw,None,(0.,radius));T=kernel(vr,None,(0.,radius));Kc,Tc=center(K,T);_,Tl=center(L,Tlaw)
        co,bd,fb=resolvent_family(Kc,U,yc,n*np.array(PENALTIES),masses,transfer=transfer)
        bounds.append(bd);fallback+=fb
        for mass,alpha in zip(masses,co):
            out.append(ym+(Tc+mass*Tl)@alpha)
            if fit:
                full=K+mass*L
                states.append((x,a,m,s,am,ass,laws,(mass,radius),full.mean(0),float(full.mean()),alpha,ym))
    return np.column_stack(out),states,np.array(bounds),fallback

@dataclass
class AdditiveRelationModel:
    anchor:object
    state:tuple
    index:int
    weight:float
    def predict(self,X):
        X=np.asarray(X,float);base=self.anchor.predict(X)
        x,a,m,s,am,ass,laws,g,c,b,coef,ym=self.state
        if X.ndim!=2 or X.shape[1]!=len(m):raise ValueError('schema')
        with np.errstate(all='ignore'):
            T=kernel(parts((X-m)/s,x),None,(0.,g[1]))
            if g[0]:T+=g[0]*linear((law_values(X,laws)-am)/ass,a)
            T=T-T.mean(1)[:,None]-c[None,:]+b
            pred=ym+T@coef[:,self.index];out=base+self.weight*(pred-base)
        return np.where(np.isfinite(out),out,base)


def propose_spectral_transfer(space,X,y,*,seed=431,groups=None,chronological=False,use_history=True,transfer=True):
    """Optional additive relation geometry; same conservative OOF admission."""
    X=np.asarray(X,float);y=np.asarray(y,float);tr={}
    anchor=propose_conditional(space,X,y,seed=seed,groups=groups,chronological=chronological,use_history=use_history,observation_split=True,_trace=tr)
    A,laws=tr['design'],tr['laws'];masses=MASSES if laws else (0.,)
    raw,j=tr['raw'],tr['selected'];R=[p[:,raw]+anchor.weight*(p[:,j]-p[:,raw]) for p in tr['predictions']]
    residual=[v-b for v,b in zip(tr['labels'],R)]
    try:
        D=[additive_paths(X[t],A[t],y[t],X[h],A[h],laws,masses=masses,transfer=transfer)[0]-r[:,None] for (t,h),r in zip(tr['folds'],R)]
        c=np.array([d.T@r for d,r in zip(D,residual)]);q=np.array([np.sum(d*d,0) for d in D]);penalty=4.*sum(r@r for r in residual)/sum(map(len,residual))
        merit,w=_score(c,q,penalty);k=int(np.argmax(merit))
        if merit[k]<=.002*np.sum((y-y.mean())**2):return MetricResult(anchor.model,'anchor',0.,(),anchor)
        g,j=divmod(k,len(PENALTIES));i,m=divmod(g,len(masses));radius,mass=RADII[i],masses[m]
        _,states,_,_=additive_paths(X,A,y,X[:0],A[:0],laws,radii=(radius,),masses=(mass,),transfer=transfer,fit=True)
        return MetricResult(AdditiveRelationModel(anchor.model,states[0],j,float(w[k])),'spectral_transfer',float(w[k]),(mass,radius,PENALTIES[j]),anchor)
    except (FloatingPointError,np.linalg.LinAlgError):return MetricResult(anchor.model,'anchor',0.,(),anchor)
