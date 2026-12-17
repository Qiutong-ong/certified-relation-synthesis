"""SECA.26: fold-local evidence-conditioned relation tensor kernels.

One entropy-regularized step in the simplex of PSD relation-port kernels.
No validation or query labels enter the port update. This is a surrogate
optimization, not a certificate of generalization or of exact optimality.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit, softmax
from .metricspace import standard,parts,kernel,center,paths,MetricModel,MetricResult,GEOMETRIES,PENALTIES
from .invariantspace import propose_conditional
from .placedkernel import PLACED
from .synth import Model
from .geometryexec import law_values,linear,paired_parts

OFFSETS=(-1.,0.,1.)

def port_bank(a):
    a=np.asarray(a,float)
    if a.ndim!=2 or not a.shape[1]:raise ValueError('nonempty relation matrix required')
    t=(a[:,:,None]-np.array(OFFSETS)[None,None,:]).reshape(len(a),3*a.shape[1])
    return np.concatenate((np.ones((len(a),1)),np.stack((np.sqrt(expit(t)),np.sqrt(expit(-t))),axis=2).reshape(len(a),2*t.shape[1])),axis=1)

def prior_weights(k):
    if k<1:raise ValueError('nonempty relation space required')
    return np.r_[.25,np.tile([.125,.5,.125],k)/k]

def expanded(w):return np.r_[w[0],np.repeat(w[1:],2)]

def overlap(G,H,w):
    return (G*expanded(w))@H.T

def port_weights(P,B,G,y,learned=True):
    """P=1+raw kernel; B=raw+law kernel. All arrays are training-only."""
    n=len(y);w=prior_weights((G.shape[1]-1)//6)
    if not learned:return w
    K=B+P*overlap(G,G,w);Kc,_=center(K,K)
    alpha=np.linalg.solve((Kc+Kc.T)*.5+.1*n*np.eye(n),y-y.mean())
    V=alpha[:,None]*G
    q=np.sum(V*(P@V),axis=0)
    q=np.r_[q[0],q[1:].reshape(-1,2).sum(1)]
    # Closed-form entropy update for the clipped linearized scores.
    scale=max(float(np.dot(w,np.abs(q))),1e-30)
    return softmax(np.log(w)+np.clip((q-np.dot(w,q))/scale,-10.,10.))

def conditioned_paths(X,A,y,V,W,laws,*,geoms=PLACED,learned=True,fit=False,include_base=False,shared=None,_standardized=None):
    (x,v,m,s),(a,w,am,ass)=_standardized if _standardized is not None else (standard(X,V),standard(A,W))
    if shared is None:
        raw,vr=paired_parts(x,v)
        law,vl=paired_parts(a,w) if include_base else ((linear(a,a),None),(linear(w,a),None))
    else:raw,law,vr,vl=shared
    G,H=port_bank(a),port_bank(w);out=[];states=[];n=len(y);ym=float(y.mean())
    def solve(K,T):
        Kc,Tc=center(K,T)
        if not np.isfinite(Kc).all() or not np.isfinite(Tc).all():raise FloatingPointError('nonfinite kernel')
        e,U=np.linalg.eigh((Kc+Kc.T)*.5);e=np.maximum(e,0.)
        coef=U@((U.T@(y-ym))[:,None]/(e[:,None]+n*np.array(PENALTIES)[None,:]))
        out.append(ym+Tc@coef);return coef
    if include_base:
        for g in GEOMETRIES:solve(kernel(raw,law,g),kernel(vr,vl,g))
    for g in geoms:
        h=g[1];r=raw[0]+np.exp(-raw[1]/h);vraw=vr[0]+np.exp(-vr[1]/h)
        B=r+law[0];P=1.+r;weights=port_weights(P,B,G,y,learned)
        K=B+P*overlap(G,G,weights);T=vraw+vl[0]+(1.+vraw)*overlap(H,G,weights)
        coef=solve(K,T)
        if fit:states.append((x,a,m,s,am,ass,laws,g,K.mean(0),float(K.mean()),coef,ym,weights,G))
    return (np.column_stack(out),states) if fit else np.column_stack(out)

@dataclass
class ConditionedModel:
    anchor: object
    state: tuple
    index: int
    weight: float
    def predict(self,X,*,_base=None):
        X=np.asarray(X,float)
        x,a,m,s,am,ass,laws,g,c,b,coef,ym,weights,G=self.state
        if X.ndim!=2 or X.shape[1]!=len(m):raise ValueError('schema')
        base=self.anchor.predict(X) if _base is None else _base
        with np.errstate(all='ignore'):
            A=law_values(X,laws);z=(X-m)/s;w=(A-am)/ass
            l,d=parts(z,x);r=l+np.exp(-d/g[1]);T=r+linear(w,a)+(1.+r)*overlap(port_bank(w),G,weights)
            T=T-T.mean(1)[:,None]-c[None,:]+b
            pred=ym+T@coef[:,self.index];out=base+self.weight*(pred-base)
        return np.where(np.isfinite(out),out,base)

def propose_conditioned(space,X,y,*,seed=431,groups=None,chronological=False,use_history=True,learned=True,_prepared=None):
    """Same candidate count and admission rule as SECA.25; optional new path."""
    X=np.asarray(X,float);y=np.asarray(y,float);trace={}
    if _prepared is None:
        anchor=propose_conditional(space,X,y,seed=seed,groups=groups,chronological=chronological,use_history=use_history,observation_split=True,_trace=trace)
    else:anchor,trace=_prepared.anchor,_prepared.trace
    A,laws=trace['design'],trace['laws'];gs=GEOMETRIES if laws else GEOMETRIES[:2];Y,P=trace['labels'],trace['predictions'];M=[]
    try:
        if _prepared is not None:M=_prepared.conditioned(learned) if laws else _prepared.metric()
        else:
            for t,h in trace['folds']:
                args=(X[t],A[t],y[t],X[h],A[h],laws)
                M.append(conditioned_paths(*args,learned=learned,include_base=True) if laws else paths(*args,gs))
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
        if _prepared is not None:states=[_prepared.refit("conditioned",cfg,learned=learned) if local else _prepared.refit("metric",cfg)]
        elif local:_,states=conditioned_paths(X,A,y,X[:0],A[:0],laws,geoms=(cfg,),fit=True,learned=learned)
        else:_,states=paths(X,A,y,X[:0],A[:0],laws,(cfg,),fit=True)
    except (FloatingPointError,np.linalg.LinAlgError):return MetricResult(anchor.model,'anchor',0.,(),anchor)
    model=ConditionedModel(anchor.model,states[0],j,float(w[k])) if local else MetricModel(anchor.model,states[0],j,float(w[k]))
    return MetricResult(model,('conditioned' if learned else 'fixed_bank') if local else 'metric',float(w[k]),(*cfg,PENALTIES[j]),anchor)
