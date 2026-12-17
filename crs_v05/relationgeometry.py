"""SECA.21: convex geometry of out-of-fold relation corrections.
The feasible correction is a point in the convex hull of zero and candidates.
The penalty acts on total transported mass rather than coordinate count.
"""
from dataclasses import dataclass
import numpy as np
from .compactjoint import CONFIGS, RAW, fold_predictions, _paths
from .lawspace import _design
from .invariantspace import splits, _contract
from .evidencetransfer import _model
from .domainmodel import DomainGuardedModel

@dataclass
class GeometryResult:
    model: object
    route: str
    weights: tuple
    configs: tuple
    gain: float
    residual_bound: float


def transport(Y,P,raw,*,steps=4):
    """Conditional gradient on Gram geometry, with exact line search.
    Gap bounds suboptimality of pooled penalized training-fold objective,
    in exact arithmetic; not a bound on future prediction error.
    """
    D=[p[:,len(RAW):]-p[:,[raw]] for p in P]
    R=[y-p[:,raw] for y,p in zip(Y,P)]
    k=D[0].shape[1]; zero=np.zeros(k)
    if not k:return zero,0.,0.
    with np.errstate(all='ignore'):
        c=sum(d.T@r for d,r in zip(D,R)); Q=sum(d.T@d for d in D)
        gamma=4*sum(r@r for r in R)/sum(map(len,R)); H=Q+gamma
    if not np.isfinite(c).all() or not np.isfinite(H).all():return zero,0.,float('inf')
    diag=H.diagonal(); t=np.divide(c,diag,out=np.zeros_like(c),where=diag>0).clip(0,1)
    merits=2*c*t-diag*t*t; j=int(np.argmax(merits)); w=zero.copy();w[j]=t[j]
    for _ in range(steps):
        grad=c-H@w; j=int(np.argmax(grad));s=zero.copy()
        if grad[j]>0:s[j]=1.
        v=s-w; delta=float(grad@v); curvature=float(v@H@v)
        if delta<=1e-14*max(float(np.max(np.abs(c))),1e-30):break
        alpha=min(1.,delta/curvature) if curvature>0 else 1.
        w+=alpha*v
    grad=c-H@w;gap=2*max(0.,max(0.,float(grad.max()))-float(grad@w));gain=float(2*c@w-w@H@w)
    return w,gain,gap


def propose_geometry(space,X,y,*,seed=431,groups=None,chronological=False,use_history=True,steps=4,mode='geometry'):
    X=np.asarray(X,float); y=np.asarray(y,float)
    if X.ndim!=2 or y.ndim!=1 or X.shape!=(len(y),len(space.columns)) or not np.isfinite(X).all() or not np.isfinite(y).all():raise ValueError('invalid observations')
    with np.errstate(all='ignore'):energy=float(np.sum((y-y.mean())**2))
    if not np.isfinite(energy):raise ValueError('unsupported target scale')
    if mode not in ('geometry','ray','placed') or not isinstance(steps,int) or steps<0:raise ValueError('mode or steps')
    L,_,laws,_=_design(space,X,X[:0]) if use_history else (np.empty((len(y),0)),None,(),0)
    cfg=CONFIGS if laws else CONFIGS[:len(RAW)]
    fs=splits(len(y),seed=seed,groups=groups,chronological=chronological)
    from .foldcompile import compiled_predictions
    P=compiled_predictions(X,L,y,[h for _,h in fs],cfg) if not chronological else None
    if P is None:P=[fold_predictions(X[t],L[t],y[t],X[h],L[h],cfg) for t,h in fs]
    Y=[y[h] for t,h in fs]
    loss=np.array([np.sum((p-a[:,None])**2,axis=0) for p,a in zip(P,Y)]);tot=np.where(np.isfinite(loss.sum(0)),loss.sum(0),np.inf)
    if not np.isfinite(tot[:len(RAW)]).any():raise ValueError('invalid raw loss')
    raw=int(np.argmin(tot[:len(RAW)])); w=np.zeros(len(cfg)); gain=0.;gap=0.;route='raw'
    if laws:
        a,merit=_contract(Y,P,raw,0.);j=int(np.argmax(merit))
        if merit[j]>.002*energy:w[j]=a[j];gain=float(merit[j]);route='contracted'
        if mode in ('geometry','placed'):
            if mode=='placed':
                q,robust_placed,gap,_=placed_functional(Y,P,raw,steps=steps)
                pooled=None
            else:q,pooled,gap=transport(Y,P,raw,steps=steps)
            d=[(p[:,len(RAW):]-p[:,[raw]])@q for p in P];r=[v-p[:,raw] for v,p in zip(Y,P)]
            g=np.array([2*e@z-z@z for e,z in zip(r,d)])
            robust=robust_placed if mode=='placed' else pooled+.5*min(0.,float(g.min()))
            if np.isfinite(robust) and (g>0).sum()>=max(2,(len(P)+1)//2) and robust>max(gain,.002*energy):
                w[:]=0;w[len(RAW):]=q;gain=float(robust);route='geometry'
    ids=np.flatnonzero(w>0);c0=cfg[raw];paths=_paths(X,L,y,X[:0],L[:0],tuple(dict.fromkeys([c0]+[cfg[i] for i in ids])))
    _,u0,a0,b0=paths[c0];base=_model(u0,a0,b0,laws)
    if not len(ids):return GeometryResult(base,'raw',(),(),gain,gap)
    u=u0.copy();a=a0.copy();b=b0
    for i in ids:
        _,ui,ai,bi=paths[cfg[i]];u+=w[i]*(ui-u0);a+=w[i]*(ai-a0);b+=w[i]*(bi-b0)
    m=_model(u,a,b,laws);m=DomainGuardedModel(m.nodes,m.weights,m.bias,m.validation,base)
    return GeometryResult(m,route,tuple(w[ids]),tuple(cfg[i] for i in ids),gain,gap)


def placed_functional(Y,P,raw,*,steps=4,tolerance=1e-3):
    """Maximize robust residual reduction over the correction simplex.

    Each fold supplies a local quadratic. The lower envelope of the pooled
    and worst-fold-adjusted quadratics is concave. Tangent majorants bound
    its global optimum; the bound applies only to the observed objective.
    Every segment is solved by checking stationary points and intersections.
    This experimental solver does not guarantee convergence within steps.
    """
    D=[p[:,len(RAW):]-p[:,[raw]] for p in P]
    R=[y-p[:,raw] for y,p in zip(Y,P)]
    k=D[0].shape[1];w=np.zeros(k)
    if not k:return w,0.,0.,0
    with np.errstate(all='ignore'):
        c=np.asarray([d.T@r for d,r in zip(D,R)]);Q=np.asarray([d.T@d for d in D]);energy=sum(r@r for r in R)
        gamma=4*energy/sum(map(len,R));C=c.sum(0);H=Q.sum(0)+gamma
        C=np.concatenate([C[None,:],C[None,:]+.5*c]);H=np.concatenate([H[None,:,:],H[None,:,:]+.5*Q])
    if not np.isfinite(C).all() or not np.isfinite(H).all():return w,0.,float('inf'),0
    # Start on the same rays as the incumbent, selected by actual robust merit.
    a,m=_contract(Y,P,raw,0.);j=int(np.argmax(m))
    if np.isfinite(m[j]) and m[j]>0:w[j-len(RAW)]=a[j]
    best_upper=float('inf');iterations=0
    for it in range(steps+1):
        hw=H@w;f=2*C@w-hw@w;value=float(f.min());g=C-hw
        # Every component is an upper bound on the lower envelope. The
        # minimum of their tangent maxima remains a valid global bound.
        upper=f+2*(np.maximum(0,g.max(1))-g@w);best_upper=min(best_upper,float(upper.min()))
        if not np.isfinite(value) or not np.isfinite(best_upper):return np.zeros(k),0.,float('inf'),iterations
        gap=max(0.,best_upper-value)
        if gap<=tolerance*max(energy,1e-30) or it==steps:break
        h=int(np.argmin(upper));j=int(np.argmax(g[h]));v=-w.copy()
        if g[h,j]>0:v[j]+=1
        # f_i(w+t v)=f_i(w)+b_i t-a_i t^2. Find all possible extrema
        # of the lower envelope on [0,1], including its nondifferentiable points.
        b=2*g@v;a=(H@v)@v;points=[0.,1.]
        for i in range(len(f)):
            if a[i]>0:points.append(float(np.clip(b[i]/(2*a[i]),0,1)))
            for j in range(i):
                aa=a[i]-a[j];bb=b[i]-b[j];cc=f[i]-f[j]
                if abs(aa)<=1e-14*max(abs(bb),abs(cc),1e-30):
                    if bb!=0:points.append(float(np.clip(-cc/bb,0,1)))
                else:
                    disc=bb*bb+4*aa*cc
                    if disc>=0 and np.isfinite(disc):
                        z=np.sqrt(disc);points.extend([float(np.clip((bb+z)/(2*aa),0,1)),float(np.clip((bb-z)/(2*aa),0,1))])
        t=np.asarray(points);values=(f[:,None]+b[:,None]*t-a[:,None]*t*t).min(0);i=int(np.argmax(values))
        if not np.isfinite(values[i]) or values[i]<=value+1e-14*max(energy,1e-30):break
        w+=t[i]*v;iterations+=1
    return w,value,gap,iterations


def fuse_tangent_bounds(T):
    """T[i,j] is component i's tangent evaluated at simplex vertex j.

    A convex mixture of component tangents is still an upper bound. Search
    every two-component mixture exactly in real arithmetic: the maximum of
    affine vertex values is piecewise linear, so only endpoints and line
    intersections are needed. Returns a valid (not necessarily optimal over
    all mixtures) upper bound and its mixing weights. No external LP solver.
    """
    T=np.asarray(T,float)
    if T.ndim!=2 or min(T.shape)==0 or not np.isfinite(T).all():raise ValueError('invalid tangents')
    i=int(np.argmin(T.max(1)));mix=np.zeros(len(T));mix[i]=1.;best=float(T[i].max())
    u,v=np.triu_indices(T.shape[1],1)
    for i in range(len(T)):
        for j in range(i):
            a=T[j];b=T[i]-a;den=b[u]-b[v];num=a[v]-a[u]
            roots=np.divide(num,den,out=np.full_like(den,np.nan),where=den!=0)
            roots=roots[(roots>0)&(roots<1)&np.isfinite(roots)]
            if not len(roots):continue
            # Evaluate explicit convex combinations, not a difference form.
            values=((1-roots[:,None])*a+roots[:,None]*T[i]).max(1);k=int(np.argmin(values))
            if values[k]<best:
                best=float(values[k]);mix[:]=0;mix[i]=roots[k];mix[j]=1-roots[k]
    return best,mix
