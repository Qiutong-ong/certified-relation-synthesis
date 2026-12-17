"""Cross-environment predictive-gain ledger (SECA.48).

Source-only pseudo-target episodes learn *post-adaptation* reference value.
A convex portfolio of frozen source relations is fitted using exact quadratic
gain statistics; target labels can contract or reallocate the portfolio.
This is a predictive learning rule, not a population-risk certificate.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from .multirelation import _xy, standard
from .relationatlas import freeze, fit_relation_atlas
from .metricspace import parts, kernel, center
from .invariantspace import splits

# Same historical rows for affine and nonlinear families.
FAMILIES = ('linear','quadratic','radial')
PENALTIES = (.001,.03)


def _source_kernel(x,z,family):
    d=x.shape[1]
    L=x@z.T/d
    if family=='linear': return L
    if family=='quadratic':
        # Bounded nonlinear component; linear component remains affine.
        Q=np.clip(x,-3.,3.)@np.clip(z,-3.,3.).T/d
        return L+Q*Q
    D=np.maximum(np.sum(x*x,axis=1)[:,None]+np.sum(z*z,axis=1)[None,:]-2*d*L,0)/d
    return L+np.exp(-D/2.)


@dataclass(frozen=True)
class SourceRelations:
    x: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    ymean: np.ndarray
    offset: tuple
    coef: tuple
    families: tuple
    def predict(self,X):
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]!=len(self.mean) or not np.isfinite(X).all():raise ValueError('query schema')
        z=(X-self.mean)/self.scale
        out=[]
        for family,c,o in zip(self.families,self.coef,self.offset):
            K=_source_kernel(z,self.x,family)
            # (K-K_train_column_mean) @ coef: coef sums to zero.
            out.extend(np.moveaxis(self.ymean[None,:,None]+(K@c.reshape(len(self.x),-1)).reshape(len(X),len(self.ymean),len(PENALTIES))-o,2,0))
        return np.stack(out,axis=-1)


def fit_source(X,Y,*,families=FAMILIES):
    X,Y=_xy(X,Y);x,_,m,s=standard(X,X[:0]);n=len(x);mu=Y.mean(0);coef=[];offset=[]
    for f in families:
        K=_source_kernel(x,x,f);E,_=center(K,K[:0]);e,Q=np.linalg.eigh((E+E.T)*.5);e=np.maximum(e,0.)
        rhs=Q.T@(Y-mu);cs=np.stack([Q@(rhs/(e[:,None]+n*p)) for p in PENALTIES],axis=-1);cs-=cs.mean(0)
        coef.append(freeze(cs));offset.append(freeze((K.mean(0)@cs.reshape(n,-1)).reshape(1,Y.shape[1],len(PENALTIES))))
    return SourceRelations(*map(freeze,(x,m,s,mu)),tuple(offset),tuple(coef),tuple(families))


def _gain(y,b,d):
    r=(y-b).ravel();D=d.reshape(len(r),-1)
    e=float(r@r);return e,D.T@r,D.T@D


def _direction_gain(y,b,d):
    r=y-b
    return np.sum(r*r,axis=0),np.einsum('nqp,nq->qp',d,r),np.einsum('nqi,nqj->qij',d,d)


def _direction_normalized(stats):
    e,c,G=_stats_sum(stats)
    # One common loss scale per environment, preserve relative output losses.
    scale=max(float(e.mean()),1e-20)
    return c/scale,G/scale


def _correction(X,Y,R,V,S,config):
    # Fix cold geometry before comparing references: one linear smoother for
    # observed labels and all frozen relation values.
    x,v,_,_=standard(X,V);_,_,rad,penalty=config
    K=kernel(parts(x,x),None,(0.,rad));J=kernel(parts(v,x),None,(0.,rad));E,F=center(K,J)
    n,q=Y.shape;rhs=np.column_stack((Y,R.reshape(n,-1)));mu=rhs.mean(0)
    coef=np.linalg.solve((E+E.T)*.5+n*penalty*np.eye(n),rhs-mu)
    p=mu+F@coef
    return p[:,:q],S-p[:,q:].reshape(S.shape)


def _stats_sum(stats):
    return (sum(a[0] for a in stats),sum(a[1] for a in stats),sum(a[2] for a in stats))


def _normalized(stat):
    e,c,G=stat;den=max(e,1e-20)
    return c/den,G/den


def portfolio(c,G,penalty=.01):
    """Minimize w'Gw-2c'w+penalty||w||² over sub-simplex."""
    c=np.asarray(c,float);G=(np.asarray(G,float)+np.asarray(G,float).T)*.5
    if not np.isfinite(c).all() or not np.isfinite(G).all():raise ValueError('nonfinite statistics')
    H=G+penalty*np.eye(len(c))
    loss=lambda w: float(w@H@w-2*c@w)
    res=minimize(loss,np.zeros(len(c)),jac=lambda w:2*(H@w-c),bounds=[(0.,1.)]*len(c),constraints=[{'type':'ineq','fun':lambda w:1-w.sum(),'jac':lambda w:-np.ones(len(c))}],method='SLSQP',options={'ftol':1e-11,'maxiter':200})
    w=np.maximum(res.x,0);w=w/max(w.sum(),1.)
    if not res.success or not np.isfinite(w).all() or loss(w)>1e-12:return np.zeros(len(c))
    return w


@dataclass(frozen=True)
class GainLedger:
    source: SourceRelations
    c: np.ndarray
    G: np.ndarray
    per_env: tuple
    weights: np.ndarray
    histories: int
    direction_c: np.ndarray
    direction_G: np.ndarray


def learn_gain_ledger(X,Y,env,*,seed=431,max_rows=96,budget=24,episodes=2):
    """Leave one entire source environment out of each reference fit.
    Per-environment gains use disjoint support/query rows; normalize by its
    cold SSE to give each environment equal influence. Final source models
    use all sampled historical rows. Pass source observations only.
    """
    X,Y=_xy(X,Y)
    if not isinstance(max_rows,int) or max_rows<16 or budget<8 or episodes<1:raise ValueError('ledger budget')
    rng=np.random.default_rng(seed);groups=[];seen=set()
    for e in env:
        ix=np.asarray(e)
        if ix.ndim!=1 or not np.issubdtype(ix.dtype,np.integer) or len(ix)<16 or ix.min()<0 or ix.max()>=len(X):raise ValueError('historical environment')
        unique=set(map(int,ix))
        if len(unique)!=len(ix) or seen.intersection(unique):raise ValueError("disjoint environments required")
        seen.update(unique);groups.append(np.sort(rng.choice(ix,min(max_rows,len(ix)),replace=False)))
    if len(groups)<2 or len(np.unique(np.concatenate(groups)))!=sum(map(len,groups)):raise ValueError('disjoint environments required')
    stats=[];directions=[]
    for i,hold in enumerate(groups):
        train=np.concatenate([g for j,g in enumerate(groups) if j!=i]);source=fit_source(X[train],Y[train]);R=source.predict(X[hold]);records=[];direction_records=[]
        for episode in range(episodes):
            order=rng.permutation(len(hold));n=min(budget,len(order)//2);t,h=order[:n],order[n:]
            config=fit_relation_atlas(None,X[hold[t]],Y[hold[t]],mode='cold',seed=seed+episode).config
            b,d=_correction(X[hold[t]],Y[hold[t]],R[t],X[hold[h]],R[h],config)
            records.append(_gain(Y[hold[h]],b,d));direction_records.append(_direction_gain(Y[hold[h]],b,d))
        stats.append(_normalized(_stats_sum(records)));directions.append(_direction_normalized(direction_records))
    c=np.mean([a[0] for a in stats],0);G=np.mean([a[1] for a in stats],0);w=portfolio(c,G)
    rows=np.concatenate(groups)
    return GainLedger(fit_source(X[rows],Y[rows]),freeze(c),freeze(G),tuple((freeze(a),freeze(b)) for a,b in stats),freeze(w),len(rows),freeze(np.mean([v[0] for v in directions],0)),freeze(np.mean([v[1] for v in directions],0)))


@dataclass(frozen=True)
class CompiledReference:
    mean: np.ndarray
    scale: np.ndarray
    linear: np.ndarray
    offset: np.ndarray
    quadratic: np.ndarray|None
    quad_x: np.ndarray|None
    quad_coef: np.ndarray|None
    radial_x: np.ndarray|None
    radial_coef: np.ndarray|None
    def predict(self,X):
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]!=len(self.mean) or not np.isfinite(X).all():raise ValueError('query schema')
        z=(X-self.mean)/self.scale;d=z.shape[1]
        out=z@self.linear+self.offset
        if self.quadratic is not None:
            q=np.clip(z,-3.,3.)
            out+=np.column_stack([np.sum((q@form)*q,axis=1) for form in self.quadratic])
        elif self.quad_x is not None:
            out+=(np.clip(z,-3.,3.)@self.quad_x.T/d)**2@self.quad_coef
        if self.radial_x is not None:
            x=self.radial_x
            dist=np.maximum(np.sum(z*z,1)[:,None]+np.sum(x*x,1)[None,:]-2*z@x.T,0)/d
            out+=np.exp(-dist/2.)@self.radial_coef
        return out


def compile_reference(source,w):
    w=np.asarray(w,float)
    p=len(source.families)*len(PENALTIES);q=len(source.ymean);n,d=source.x.shape
    if w.shape not in ((p,),(q,p)) or not np.isfinite(w).all():raise ValueError('weights')
    if w.ndim==1:w=np.broadcast_to(w,(q,p))
    chunks=w.reshape(q,len(source.families),len(PENALTIES)).transpose(1,0,2)
    coef=tuple(np.einsum('nqi,qi->nq',c,a) for c,a in zip(source.coef,chunks))
    offset=source.ymean*w.sum(1)-sum(np.einsum('nqi,qi->nq',o,a).ravel() for o,a in zip(source.offset,chunks))
    # Every family includes the same linear kernel, which compiles exactly
    # into one matrix. Quadratic terms compile into tensors when affordable;
    # radial terms share a single historical anchor evaluation.
    linear=source.x.T@sum(coef)/d;Q=qx=qc=rx=rc=None
    for f,c in zip(source.families,coef):
        if not np.any(c):continue
        if f=='quadratic':
            x=np.clip(source.x,-3.,3.)
            if q*d*d<=min(4_000_000,2*n*(d+q)):
                Q=freeze(np.einsum('ni,nq,nj->qij',x,c,x,optimize=True)/(d*d))
            else:qx,qc=freeze(x),freeze(c)
        elif f=='radial':rx,rc=source.x,freeze(c)
    return CompiledReference(source.mean,source.scale,freeze(linear),freeze(offset),Q,qx,qc,rx,rc)


@dataclass(frozen=True)
class GainPredictor:
    cold: object
    reference: CompiledReference
    state: tuple
    weights: np.ndarray
    mode: str
    def predict(self,V):
        V=np.asarray(V,float)
        if not np.any(self.weights):return self.cold.predict(V)
        x,m,s,c,b,coef,mu=self.state
        T=kernel(parts((V-m)/s,x),None,(0.,self.cold.config[2]))
        return self.reference.predict(V)+mu+(T-T.mean(1)[:,None]-c+b)@coef


def _compile_predictor(source,cold,X,Y,w,mode):
    ref=compile_reference(source,w);x,_,m,s=standard(X,X[:0]);K=kernel(parts(x,x),None,(0.,cold.config[2]));E,_=center(K,K[:0])
    Y=Y-ref.predict(X);mu=Y.mean(0)
    coef=np.linalg.solve((E+E.T)*.5+len(X)*cold.config[-1]*np.eye(len(X)),Y-mu)
    return GainPredictor(cold,ref,tuple(map(freeze,(x,m,s,K.mean(0),K.mean(),coef,mu))),freeze(w),mode)

def fit_gain_predictors(ledger,X,Y,*,seed=431,meta_mass=.5):
    """Fit matched methods with identical source rows and target labels.
    Target CV uses a fold-local choice of cold hyperparameters. Source gain
    statistics regularize the target objective, not the test predictions.
    """
    X,Y=_xy(X,Y)
    if not np.isfinite(meta_mass) or meta_mass<0:raise ValueError("meta mass")
    R=ledger.source.predict(X);records=[];direction_records=[]
    for t,h in splits(len(X),seed=seed):
        cfg=fit_relation_atlas(None,X[t],Y[t],mode='cold',seed=seed).config
        b,d=_correction(X[t],Y[t],R[t],X[h],R[h],cfg)
        records.append(_gain(Y[h],b,d));direction_records.append(_direction_gain(Y[h],b,d))
    c,G=_normalized(_stats_sum(records));cold=fit_relation_atlas(None,X,Y,mode='cold',seed=seed)
    p=len(c);a=len(PENALTIES)
    def expand(w):return np.pad(w,(0,p-len(w)))
    def build(w,mode):return _compile_predictor(ledger.source,cold,X,Y,w,mode)
    weights={'cold':np.zeros(p),'affine':expand(portfolio(c[:a],G[:a,:a])),
             'unmeta':portfolio(c,G),'meta_affine':expand(portfolio(c[:a]+meta_mass*ledger.c[:a],G[:a,:a]+meta_mass*ledger.G[:a,:a])),
             'meta':portfolio(c+meta_mass*ledger.c,G+meta_mass*ledger.G),'source_only':ledger.weights}
    # Source-only combination, target learns one scalar contraction.
    w=ledger.weights;den=w@G@w
    weights['compiled']=w*float(np.clip(c@w/max(den+.01,1e-20),0.,1.))
    # Optional direction-specific freedom, with a shared weight anchor.
    dc,dG=_direction_normalized(direction_records)
    for key,dim in (('directional_affine',a),('directional',p)):
        shared=weights['meta_affine' if dim==a else 'meta'][:dim]
        if Y.shape[1]==1:weights[key]=expand(shared);continue
        C=dc[:,:dim]+meta_mass*ledger.direction_c[:,:dim]
        GG=dG[:,:dim,:dim]+meta_mass*ledger.direction_G[:,:dim,:dim]
        # Strong anchor: shrink weak directions towards the global portfolio.
        weights[key]=np.stack([expand(portfolio(v+.10*shared,g+.10*np.eye(dim))) for v,g in zip(C,GG)])
    return {k:build(v,k) for k,v in weights.items()}


def audit_gain_predictors(base,candidates,X,Y,*,scope,outcome_range,alpha=.05):
    """Optional bounded-loss admission. Pass a disjoint audit set *after*
    all model choices are frozen. Do not refit selected models on audit rows.
    Existing SECA.38 betting audit supplies simultaneous finite-family bounds.
    The caller must establish iid audit/deployment assumptions externally.
    """
    from .crossfitcertificate import betting_audit
    from .invarianttransfer import AuditedTransferPolicy, _model_digest
    candidates=tuple(candidates);lo,hi=map(float,outcome_range)
    if type(base) is not GainPredictor or not candidates or any(type(m) is not GainPredictor for m in candidates):raise ValueError('frozen gain predictors required')
    if not np.isfinite([lo,hi]).all() or not lo<hi:raise ValueError('outcome range')
    from copy import deepcopy
    base=deepcopy(base);candidates=tuple(deepcopy(m) for m in candidates)
    b0=base.predict(X);p0=np.array([m.predict(X) for m in candidates])
    if not np.isfinite(b0).all() or not np.isfinite(p0).all():raise ValueError("nonfinite audit predictor")
    b=np.clip(b0,lo,hi);p=np.clip(p0,lo,hi)
    audit=betting_audit(Y,b,p,scope=scope,alpha=alpha,outcome_range=(lo,hi))
    candidate=candidates[audit.selected] if audit.selected>=0 else None
    return AuditedTransferPolicy(base,candidate,audit,_model_digest(base),None if candidate is None else _model_digest(candidate),(lo,hi))
