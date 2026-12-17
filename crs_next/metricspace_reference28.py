"""SECA.23: relation-induced observation geometry, with empirical admission."""
from dataclasses import dataclass
import numpy as np
from crs_v05.invariantspace import propose_conditional
from crs_v05.synth import Model
PENALTIES=(.0001,.001,.01,.1,1.)
GEOMETRIES=((0.,.5),(0.,2.),(1.,.5),(1.,2.))

def standard(X,V):
    m=X.mean(0);s=np.maximum(X.std(0),1e-12)
    return (X-m)/s,(V-m)/s,m,s

def parts(z,r):
    if not r.shape[1]:
        return np.zeros((len(z),len(r))),np.zeros((len(z),len(r)))
    l=z@r.T/r.shape[1]
    return l,np.maximum(0.,np.sum(z*z,1)[:,None]/r.shape[1]+np.sum(r*r,1)[None,:]/r.shape[1]-2*l)

def kernel(raw,law,g):
    l,d=raw;a,e=law;mass,rad=g
    return l+np.exp(-d/rad) if not mass else l+mass*a+np.exp(-(d+mass*e)/rad)

def center(K,T):
    c=K.mean(0);b=float(c.mean())
    return K-c[None,:]-c[:,None]+b,T-T.mean(1)[:,None]-c[None,:]+b

def paths(X,A,y,V,W,laws,geoms,fit=False):
    x,v,m,s=standard(X,V);a,w,am,ass=standard(A,W)
    raw,law=parts(x,x),parts(a,a);vr,vl=parts(v,x),parts(w,a)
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
            A=np.column_stack([Model([node for node,_ in law],np.array([v for _,v in law]),0.,np.inf).predict(X) for law in laws]) if g[0] and laws else np.zeros((len(X),len(laws)))
            T=kernel(parts((X-m)/s,x),parts((A-am)/ass,a),g);T=T-T.mean(1)[:,None]-c[None,:]+b
            pred=ym+T@coef[:,self.index];out=base+self.weight*(pred-base)
        return np.where(np.isfinite(out),out,base)

@dataclass
class MetricResult:
    model: object
    route: str
    weight: float
    config: tuple
    anchor: object

def propose_metric(space,X,y,*,seed=431,groups=None,chronological=False,use_history=True):
    X=np.asarray(X,float);y=np.asarray(y,float)
    trace={}
    anchor=propose_conditional(space,X,y,seed=seed,groups=groups,chronological=chronological,use_history=use_history,observation_split=True,_trace=trace)
    A,laws=trace['design'],trace['laws'];gs=GEOMETRIES if laws else GEOMETRIES[:2]
    Y,P=trace['labels'],trace['predictions'];M=[]
    try:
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
        _,states=paths(X,A,y,X[:0],A[:0],laws,(gs[g],),fit=True)
    except (FloatingPointError,np.linalg.LinAlgError):
        return MetricResult(anchor.model,'anchor',0.,(),anchor)
    return MetricResult(MetricModel(anchor.model,states[0],j,float(w[k])),'metric',float(w[k]),(*gs[g],PENALTIES[j]),anchor)
