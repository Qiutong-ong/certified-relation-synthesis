"""SECA.25 experimental relation-conditioned tensor product kernels.
All gate scales are fitted within each training fold. PSD is an exact-arithmetic
property, not an interval floating-point certificate.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from .metricspace import standard, parts, kernel, center, paths, MetricModel, MetricResult, GEOMETRIES, PENALTIES
from .invariantspace import propose_conditional
from .synth import Model
from .geometryexec import law_values,linear,paired_parts

PLACED=((1.,.5),(1.,2.))

def gates(a):
    """Soft two-port partition per law. Each law has unit squared gate norm."""
    if a.shape[1]==0: raise ValueError('at least one relation')
    return np.concatenate((np.sqrt(expit(a)),np.sqrt(expit(-a))),axis=1)/np.sqrt(a.shape[1])

def placed_kernel(raw,law,a,b,radius,localized=True,*,overlap=None):
    l,d=raw; h,_=law
    if not np.isfinite(radius) or radius<=0:raise ValueError("positive finite radius required")
    if overlap is None:overlap=gates(a)@gates(b).T if localized else 1.
    r=np.exp(-d/radius)
    return l+h+r+overlap*(1.+l+r)

def placed_paths(X,A,y,V,W,laws,geoms=PLACED,fit=False,shared=None,localized=True,_standardized=None):
    (x,v,m,s),(a,w,am,ass)=_standardized if _standardized is not None else (standard(X,V),standard(A,W))
    if shared is None:
        raw,vr=paired_parts(x,v);law,vl=(linear(a,a),None),(linear(w,a),None)
    else:raw,law,vr,vl=shared
    out=[];states=[];n=len(y);ym=float(y.mean())
    if localized:
        G,H=gates(a),gates(w);oo,vo=G@G.T,H@G.T
    else:oo=vo=1.
    for g in geoms:
        K=placed_kernel(raw,law,a,a,g[1],localized,overlap=oo);T=placed_kernel(vr,vl,w,a,g[1],localized,overlap=vo);Kc,Tc=center(K,T)
        if not np.isfinite(Kc).all() or not np.isfinite(Tc).all():raise FloatingPointError('nonfinite placed kernel')
        e,U=np.linalg.eigh((Kc+Kc.T)*.5);e=np.maximum(e,0.)
        coef=U@((U.T@(y-ym))[:,None]/(e[:,None]+n*np.array(PENALTIES)[None,:]));out.append(ym+Tc@coef)
        if fit:states.append((x,a,m,s,am,ass,laws,g,K.mean(0),float(K.mean()),coef,ym))
    return (np.column_stack(out),states) if fit else np.column_stack(out)

def joint_paths(X,A,y,V,W,laws,gs,localized=True):
    """Share standardized distance matrices for both kernel families."""
    xs,aas=standard(X,V),standard(A,W);x,v=xs[:2];a,w=aas[:2]
    raw,vr=paired_parts(x,v);law,vl=paired_parts(a,w)
    n=len(y);ym=float(y.mean());out=[]
    for g in gs:
        K,T=center(kernel(raw,law,g),kernel(vr,vl,g))
        if not np.isfinite(K).all() or not np.isfinite(T).all():raise FloatingPointError('nonfinite metric')
        e,U=np.linalg.eigh((K+K.T)*.5);e=np.maximum(e,0.)
        coef=U@((U.T@(y-ym))[:,None]/(e[:,None]+n*np.array(PENALTIES)[None,:]));out.append(ym+T@coef)
    out.append(placed_paths(X,A,y,V,W,laws,shared=(raw,law,vr,vl),localized=localized,_standardized=(xs,aas)))
    return np.column_stack(out)

@dataclass
class PlacedModel:
    anchor: object
    state: tuple
    index: int
    weight: float
    localized: bool = True
    def predict(self,X,*,_base=None):
        X=np.asarray(X,float);base=self.anchor.predict(X) if _base is None else _base
        x,a,m,s,am,ass,laws,g,c,b,coef,ym=self.state
        if X.ndim!=2 or X.shape[1]!=len(m):raise ValueError('schema')
        with np.errstate(all='ignore'):
            A=law_values(X,laws);z=(X-m)/s;w=(A-am)/ass
            T=placed_kernel(parts(z,x),(linear(w,a),None),w,a,g[1],self.localized);T=T-T.mean(1)[:,None]-c[None,:]+b
            pred=ym+T@coef[:,self.index];out=base+self.weight*(pred-base)
        return np.where(np.isfinite(out),out,base)

def propose_placed(space,X,y,*,seed=431,groups=None,chronological=False,use_history=True,include_placed=True,localized=True,_prepared=None):
    """Extend SECA.23 candidate set, preserving its admission objective."""
    X=np.asarray(X,float);y=np.asarray(y,float);trace={}
    if _prepared is None:
        anchor=propose_conditional(space,X,y,seed=seed,groups=groups,chronological=chronological,use_history=use_history,observation_split=True,_trace=trace)
    else:anchor,trace=_prepared.anchor,_prepared.trace
    A,laws=trace['design'],trace['laws'];gs=GEOMETRIES if laws else GEOMETRIES[:2];new=bool(laws and include_placed)
    Y,P=trace['labels'],trace['predictions'];M=[]
    try:
        if _prepared is not None:M=_prepared.placed(localized) if new else _prepared.metric()
        else:
            for t,h in trace['folds']:
                args=(X[t],A[t],y[t],X[h],A[h],laws)
                M.append(joint_paths(*args,gs,localized=localized) if new else paths(*args,gs))
    except (FloatingPointError,np.linalg.LinAlgError):return MetricResult(anchor.model,'anchor',0.,(),anchor)
    raw,j=trace['raw'],trace['selected'];R=[p[:,raw]+anchor.weight*(p[:,j]-p[:,raw]) for p in P]
    D=[v-b[:,None] for v,b in zip(M,R)];r=[v-b for v,b in zip(Y,R)]
    c=np.array([d.T@v for d,v in zip(D,r)]);q=np.array([np.sum(d*d,0) for d in D]);noise=sum(v@v for v in r)/sum(map(len,r));penalty=4.*noise
    with np.errstate(all='ignore'):
        w=np.clip(c.sum(0)/(q.sum(0)+max(penalty,1e-30)),0.,1.);gain=2*c*w-q*w*w;merit=gain.sum(0)+.5*np.minimum(0.,gain.min(0))-penalty*w*w
    merit[~np.isfinite(merit)|((gain>0).sum(0)<max(2,(len(Y)+1)//2))]=-np.inf
    k=int(np.argmax(merit));energy=np.sum((y-y.mean())**2)
    if merit[k]<=.002*energy:return MetricResult(anchor.model,'anchor',0.,(),anchor)
    g,j=divmod(k,len(PENALTIES));local=g>=len(gs);cfg=PLACED[g-len(gs)] if local else gs[g]
    try:
        if _prepared is not None:states=[_prepared.refit("placed",cfg,localized=localized) if local else _prepared.refit("metric",cfg)]
        elif local:_,states=placed_paths(X,A,y,X[:0],A[:0],laws,(cfg,),fit=True,localized=localized)
        else:_,states=paths(X,A,y,X[:0],A[:0],laws,(cfg,),fit=True)
    except (FloatingPointError,np.linalg.LinAlgError):return MetricResult(anchor.model,'anchor',0.,(),anchor)
    model=PlacedModel(anchor.model,states[0],j,float(w[k]),localized) if local else MetricModel(anchor.model,states[0],j,float(w[k]))
    return MetricResult(model,('placed' if localized else 'constant_gate') if local else 'metric',float(w[k]),(*cfg,PENALTIES[j]),anchor)
