"""SECA.23: relation-induced observation geometry, with empirical admission."""
from dataclasses import dataclass
import numpy as np
from .invariantspace import propose_conditional
from .synth import Model
from .geometryexec import law_values, linear, norm, distance, paired_parts
PENALTIES=(.0001,.001,.01,.1,1.)
GEOMETRIES=((0.,.5),(0.,2.),(1.,.5),(1.,2.))

def standard(X,V):
    m=X.mean(0);s=np.maximum(X.std(0),1e-12)
    return (X-m)/s,(V-m)/s,m,s

def parts(z,r):
    if not r.shape[1]:
        return np.zeros((len(z),len(r))),np.zeros((len(z),len(r)))
    l=linear(z,r);rn=norm(r);zn=rn if z is r else norm(z)
    return l,distance(l,zn,rn)

def kernel(raw,law,g):
    l,d=raw;mass,rad=g
    if not mass:return l+np.exp(-d/rad)
    a,e=law
    return l+mass*a+np.exp(-(d+mass*e)/rad)

def center(K,T):
    c=K.mean(0);b=float(c.mean())
    return K-c[None,:]-c[:,None]+b,T-T.mean(1)[:,None]-c[None,:]+b

def paths(X,A,y,V,W,laws,geoms,fit=False,*,_standardized=None,shared=None):
    geoms=tuple(geoms)
    (x,v,m,s),(a,w,am,ass)=_standardized if _standardized is not None else (standard(X,V),standard(A,W))
    if shared is None:
        raw,vr=paired_parts(x,v)
        law,vl=paired_parts(a,w) if any(g[0] for g in geoms) else (None,None)
    else:raw,law,vr,vl=shared
    out=[];states=[];n=len(y);ym=float(y.mean())
    for g in geoms:
        K=kernel(raw,law,g);T=kernel(vr,vl,g);Kc,Tc=center(K,T)
        if not np.isfinite(Kc).all() or not np.isfinite(Tc).all():raise FloatingPointError("nonfinite metric")
        e,U=np.linalg.eigh((Kc+Kc.T)*.5);e=np.maximum(e,0.)
        coef=U@((U.T@(y-ym))[:,None]/(e[:,None]+n*np.array(PENALTIES)[None,:]));out.append(ym+Tc@coef)
        if fit:states.append((x,a,m,s,am,ass,laws,g,K.mean(0),float(K.mean()),coef,ym))
    return (np.column_stack(out),states) if fit else np.column_stack(out)

@dataclass
class MetricModel:
    anchor: object
    state: tuple
    index: int
    weight: float
    def predict(self,X):
        X=np.asarray(X,float);base=self.anchor.predict(X)
        x,a,m,s,am,ass,laws,g,c,b,coef,ym=self.state
        if X.ndim!=2 or X.shape[1]!=len(m):raise ValueError('schema')
        with np.errstate(all='ignore'):
            law=parts((law_values(X,laws)-am)/ass,a) if g[0] else None
            T=kernel(parts((X-m)/s,x),law,g);T=T-T.mean(1)[:,None]-c[None,:]+b
            pred=ym+T@coef[:,self.index];out=base+self.weight*(pred-base)
        return np.where(np.isfinite(out),out,base)

@dataclass
class MetricResult:
    model: object
    route: str
    weight: float
    config: tuple
    anchor: object

def propose_metric(space,X,y,*,seed=431,groups=None,chronological=False,use_history=True,_prepared=None):
    X=np.asarray(X,float);y=np.asarray(y,float)
    trace={}
    if _prepared is None:
        anchor=propose_conditional(space,X,y,seed=seed,groups=groups,chronological=chronological,use_history=use_history,observation_split=True,_trace=trace)
    else:anchor,trace=_prepared.anchor,_prepared.trace
    A,laws=trace['design'],trace['laws'];gs=GEOMETRIES if laws else GEOMETRIES[:2]
    Y,P=trace['labels'],trace['predictions'];M=[]
    try:
        if _prepared is not None:M=_prepared.metric()
        else:
            for t,h in trace['folds']:
                M.append(paths(X[t],A[t],y[t],X[h],A[h],laws,gs))
    except (FloatingPointError,np.linalg.LinAlgError):
        return MetricResult(anchor.model,'anchor',0.,(),anchor)
    raw,j=trace['raw'],trace['selected'];R=[p[:,raw]+anchor.weight*(p[:,j]-p[:,raw]) for p in P]
    D=[v-b[:,None] for v,b in zip(M,R)];r=[v-b for v,b in zip(Y,R)]
    c=np.array([d.T@v for d,v in zip(D,r)]);q=np.array([np.sum(d*d,0) for d in D]);noise=sum(v@v for v in r)/sum(map(len,r));penalty=4.*noise
    with np.errstate(all='ignore'):
        w=np.clip(c.sum(0)/(q.sum(0)+max(penalty,1e-30)),0.,1.);gain=2*c*w-q*w*w;merit=gain.sum(0)+.5*np.minimum(0.,gain.min(0))-penalty*w*w
    merit[~np.isfinite(merit)|((gain>0).sum(0)<max(2,(len(Y)+1)//2))]=-np.inf
    k=int(np.argmax(merit));energy=np.sum((y-y.mean())**2)
    if merit[k]<=.002*energy:return MetricResult(anchor.model,'anchor',0.,(),anchor)
    g,j=divmod(k,len(PENALTIES))
    try:
        if _prepared is None:_,states=paths(X,A,y,X[:0],A[:0],laws,(gs[g],),fit=True)
        else:states=[_prepared.refit("metric",gs[g])]
    except (FloatingPointError,np.linalg.LinAlgError):
        return MetricResult(anchor.model,'anchor',0.,(),anchor)
    return MetricResult(MetricModel(anchor.model,states[0],j,float(w[k])),'metric',float(w[k]),(*gs[g],PENALTIES[j]),anchor)
