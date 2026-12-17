"""SECA.24: position-conditioned relation correction (experimental).
OOF residual sufficient statistics are transported to a query with a positive
local kernel. The prediction kernel remains PSD. Gate checks exclude a whole
fold (only earlier folds for ordered tasks). This is not nested CV: base OOF
fits may share observations across folds. External test stays held out.
"""
from dataclasses import dataclass
import numpy as np
from .metricspace import standard,parts,kernel,paths,MetricModel,MetricResult,GEOMETRIES,PENALTIES
from .invariantspace import propose_conditional
from .synth import Model
from .geometryexec import law_values


def local_weight(distance,c,q,prior=4.,global_weight=None):
    """Bounded locally weighted least squares, with global pseudocount."""
    distance=np.asarray(distance,float);c=np.asarray(c,float);q=np.asarray(q,float)
    if not len(c):return np.zeros((len(distance),q.shape[1]))
    n=len(c); k=min(8,n)
    radius=np.maximum(np.partition(distance,k-1,axis=1)[:,k-1],1e-12)
    v=-(distance-distance.min(1)[:,None])/radius[:,None]
    W=np.exp(np.maximum(v,-745.)); W*=min(8,n)/W.sum(1)[:,None]
    cq=c.sum(0);qq=q.sum(0);meanq=qq/n
    glob=np.clip(np.divide(cq,qq,out=np.zeros_like(cq),where=qq>0),0,1)
    if global_weight is not None:glob=global_weight
    num=W@c+prior*meanq*glob;den=W@q+prior*meanq
    return np.clip(np.divide(num,den,out=np.zeros_like(num),where=den>0),0,1)


def cross_gate(dist,c,q,fold,chronological=False):
    local=np.zeros_like(c);global_=np.zeros_like(c)
    for f in np.unique(fold):
        h=fold==f;t=fold<f if chronological else fold!=f
        if not t.any():continue
        local[h]=local_weight(dist[np.ix_(h,t)],c[t],q[t]);a=c[t].sum(0);b=q[t].sum(0)
        global_[h]=np.clip(np.divide(a,b,out=np.zeros_like(a),where=b>0),0,1)
    return local,global_


def fold_distances(X,A,fold,mass,chronological=False):
    """Fit meta-distance scales on evidence rows only, never query fold rows.

    Only entries actually used by cross_gate are filled. For time-ordered
    tasks no future validation covariates enter the scaling.
    """
    dist=np.zeros((len(X),len(X)))
    for f in np.unique(fold):
        h=fold==f;t=fold<f if chronological else fold!=f
        if not t.any():continue
        z,v,*_=standard(X[t],X[h]);d=parts(v,z)[1]
        if mass and A.shape[1]:
            a,b,*_=standard(A[t],A[h]);d+=mass*parts(b,a)[1]
        dist[np.ix_(h,t)]=d
    return dist

@dataclass
class PositionModel:
    metric: MetricModel
    ref: np.ndarray
    ref_law: np.ndarray
    c: np.ndarray
    q: np.ndarray
    prior_weight: float | None = None
    indices: np.ndarray | None = None
    def weights(self,X):
        X=np.asarray(X,float)
        x,a,m,s,am,ass,laws,g,*_=self.metric.state
        with np.errstate(all='ignore'):
            z=(X-m)/s; D=parts(z,self.ref)[1]
            if g[0] and laws:
                A=law_values(X,laws);D+=g[0]*parts((A-am)/ass,self.ref_law)[1]
            ok=np.isfinite(D).all(1);out=np.zeros(len(X))
            if ok.any():out[ok]=local_weight(D[ok],self.c,self.q,global_weight=self.prior_weight)[:,0]
        return out
    def predict(self,X):
        if self.indices is None:
            b=self.metric.anchor.predict(X);p=self.metric.predict(X);w=self.weights(X)
            with np.errstate(all='ignore'):out=b+w*(p-b)
            return np.where(np.isfinite(out),out,b)
        # Reuse query-to-training distances and expression evaluations.
        X=np.asarray(X,float);base=self.metric.anchor.predict(X)
        x,a,m,s,am,ass,laws,g,c,b,coef,ym=self.metric.state
        with np.errstate(all='ignore'):
            raw=parts((X-m)/s,x)
            law=parts((law_values(X,laws)-am)/ass,a) if g[0] else None
            T=kernel(raw,law,g);T=T-T.mean(1)[:,None]-c[None,:]+b
            pred=ym+T@coef[:,self.metric.index]
            D=raw[1][:,self.indices].copy()
            if g[0] and laws:D+=g[0]*law[1][:,self.indices]
            ok=np.isfinite(D).all(1)&np.isfinite(pred);w=np.zeros(len(X))
            if ok.any():w[ok]=local_weight(D[ok],self.c,self.q,global_weight=self.prior_weight)[:,0]
            out=base+w*(pred-base)
        return np.where(np.isfinite(out),out,base)


def propose_position(space,X,y,*,seed=431,groups=None,chronological=False,use_history=True,mode='local',_prepared=None):
    if mode not in ('local','global','pure','guarded'):raise ValueError('mode')
    X=np.asarray(X,float);y=np.asarray(y,float);trace={}
    if _prepared is None:
        anchor=propose_conditional(space,X,y,seed=seed,groups=groups,chronological=chronological,use_history=use_history,observation_split=True,_trace=trace)
    else:anchor,trace=_prepared.anchor,_prepared.trace
    A,laws=trace['design'],trace['laws'];gs=GEOMETRIES if laws else GEOMETRIES[:2]
    Y,P=trace['labels'],trace['predictions'];fs=trace['folds'];M=[]
    try:
        if _prepared is not None:M=_prepared.metric()
        else:
            for t,h in fs:M.append(paths(X[t],A[t],y[t],X[h],A[h],laws,gs))
    except (FloatingPointError,np.linalg.LinAlgError):return MetricResult(anchor.model,'anchor',0.,(),anchor)
    raw,j=trace['raw'],trace['selected'];R=[p[:,raw]+anchor.weight*(p[:,j]-p[:,raw]) for p in P]
    D=np.vstack([v-b[:,None] for v,b in zip(M,R)]);r=np.concatenate([v-b for v,b in zip(Y,R)])
    c=D*r[:,None];q=D*D;cs=c.sum(0);qs=q.sum(0)
    w=np.ones_like(cs) if mode=='pure' else np.clip(np.divide(cs,qs,out=np.zeros_like(cs),where=qs>0),0,1)
    merit=2*cs*w-qs*w*w;merit[~np.isfinite(merit)]=-np.inf
    guarded=mode=='guarded'
    if guarded:
        # Exact SECA.23 global candidate selection, before local extension.
        noise=float(r@r)/len(r);penalty=4*noise
        w=np.clip(cs/(qs+max(penalty,1e-30)),0,1)
        chunks=np.split(np.arange(len(r)),np.cumsum([len(v) for v in Y])[:-1]);gain=np.array([(2*c[h]*w-q[h]*w*w).sum(0) for h in chunks])
        merit=gain.sum(0)+.5*np.minimum(0.,gain.min(0))-penalty*w*w
        merit[~np.isfinite(merit)|((gain>0).sum(0)<max(2,(len(Y)+1)//2))]=-np.inf
    k=int(np.argmax(merit));route='global'
    threshold=.002*np.sum((y-y.mean())**2) if guarded else 0.
    if mode!='pure' and merit[k]<=threshold:return MetricResult(anchor.model,'anchor',0.,(),anchor)
    idx=np.concatenate([h for _,h in fs]);fold=np.concatenate([np.full(len(h),i) for i,(_,h) in enumerate(fs)])
    if mode in ('local','guarded'):
        g0=gs[k//len(PENALTIES)];dist=fold_distances(X[idx],A[idx],fold,g0[0],chronological)
        if np.isfinite(dist).all():
            l,b=cross_gate(dist,c[:,k:k+1],q[:,k:k+1],fold,chronological)
            if guarded:
                uniform=b.copy()
                for f in np.unique(fold):
                    h=fold==f;t=fold<f if chronological else fold!=f
                    if not t.any():continue
                    cc=c[t,k:k+1];qq=q[t,k:k+1];p=4.*(r[t]@r[t])/sum(t)
                    base=np.clip(cc.sum(0)/(qq.sum(0)+max(p,1e-30)),0,1)
                    b[h]=base;l[h]=local_weight(dist[np.ix_(h,t)],cc,qq,global_weight=base)
                    uniform[h]=local_weight(np.zeros((sum(h),sum(t))),cc,qq,global_weight=base)
            delta=(2*c[:,k:k+1]*(l-b)-q[:,k:k+1]*(l*l-b*b))[:,0]
            spatial=True
            if guarded:
                extra=(2*c[:,k:k+1]*(l-uniform)-q[:,k:k+1]*(l*l-uniform*uniform))[:,0]
                spatial=extra.sum()>.002*(r@r)
            if spatial and delta.sum()>(.01 if guarded else .002)*(r@r) and sum(delta[fold==i].sum()>0 for i in np.unique(fold))>=2:route='local'
    g,j=divmod(k,len(PENALTIES))
    try:
        if _prepared is None:_,states=paths(X,A,y,X[:0],A[:0],laws,(gs[g],),fit=True)
        else:states=[_prepared.refit("metric",gs[g])]
    except (FloatingPointError,np.linalg.LinAlgError):return MetricResult(anchor.model,'anchor',0.,(),anchor)
    model=MetricModel(anchor.model,states[0],j,float(w[k]) if route!='local' else 1.)
    if route=='local':model=PositionModel(model,states[0][0][idx],states[0][1][idx],c[:,k:k+1],q[:,k:k+1],float(w[k]) if guarded else None,idx)
    return MetricResult(model,route,float(w[k]),(*gs[g],PENALTIES[j]),anchor)
