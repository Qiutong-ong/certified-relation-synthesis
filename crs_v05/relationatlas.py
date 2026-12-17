"""Relation atlas: source response geometry and target-conditioned correction.
Frozen source feature maps, no target-test fitting.  The target kernel is a
sum of PSD Gram terms; scalar reference corrections share each solve.
This is empirical learning, not a population-risk certificate.
"""
from dataclasses import dataclass
import numpy as np
from .multirelation import standard, _xy, learn_historical_relations
from .referencegeometry import simplex_fit
from .metricspace import parts, kernel, center
from .invariantspace import splits
from .basiscompile import features


def freeze(a):
    a=np.ascontiguousarray(a,dtype=float)
    return np.frombuffer(a.tobytes(),dtype=float).reshape(a.shape)

@dataclass(frozen=True)
class RelationChart:
    terms: tuple
    coef: np.ndarray
    affine: np.ndarray
    bias: np.ndarray
    amean: np.ndarray
    ascale: np.ndarray
    dmean: np.ndarray
    dscale: np.ndarray

    def evaluate(self,X):
        A=X@self.affine+self.bias
        g=np.clip((1.5-np.max(np.abs(X),axis=1))/.5,0,1)
        D=np.zeros_like(A); good=g>0
        if good.any():
            D[good]=g[good,None]*(features(X[good],self.terms)@self.coef-A[good]-self.dmean)
        return A, D, np.clip((A-self.amean)/self.ascale,-6,6), np.clip(D/self.dscale,-6,6)

@dataclass(frozen=True)
class RelationAtlas:
    charts: tuple
    mean: np.ndarray # input schema; compatible with referencegeometry
    def evaluate(self,X):
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]!=len(self.mean) or not np.isfinite(X).all():raise ValueError('atlas query')
        vals=[m.evaluate(X) for m in self.charts]
        A,D,U,V=map(lambda a:np.stack(a,axis=1),zip(*vals))
        return A.mean(1),D.mean(1),U.reshape(len(X),-1),V.reshape(len(X),-1)
    def predict(self,X):return self.evaluate(X)[0]


def build_relation_atlas(models,linear_models,groups,probes):
    """Compile one chart per source environment from existing polynomial fits.
    Coefficient aggregation is floating-point; existing exact compiler is
    unchanged. The chart's scale is source-only, with a response-unit floor.
    """
    probes=np.asarray(probes,float); groups=np.asarray(groups)
    if probes.ndim!=2 or not len(probes) or len(models)!=len(linear_models) or groups.shape!=(len(models),) or not len(models):raise ValueError('atlas inputs')
    charts=[]
    for group in np.unique(groups):
        ids=np.flatnonzero(groups==group); W=sum(models[i][2] for i in ids); terms=tuple(sorted(set(t for i in ids for t in models[i][0]))); index={t:j for j,t in enumerate(terms)}
        c=np.zeros((len(terms),models[0][1].shape[1]));a=np.zeros_like(linear_models[0][0]);b=np.zeros_like(linear_models[0][1])
        for i in ids:
            t,v,w=models[i];aa,bb,ww=linear_models[i]
            if w!=ww or w<=0:raise ValueError('weights')
            c[[index[j] for j in t]]+=v*(w/W);a+=aa*(w/W);b+=bb*(w/W)
        A=probes@a+b;D=features(probes,terms)@c-A
        charts.append(RelationChart(terms,*map(freeze,(c,a,b,A.mean(0),np.maximum(A.std(0),.15),D.mean(0),np.maximum(D.std(0),.15)))))
    return RelationAtlas(tuple(charts),freeze(np.zeros(probes.shape[1])))


def _gram(A,B):return A@B.T/max(A.shape[1],1)

# Source-feature masses; cold is included in every family.
_CONFIGS={'cold':((0.,0.),),'affine':((0.,0.),(.5,0.),(2.,0.),(8.,0.)),
          'mean':((0.,0.),(.5,0.),(2.,0.),(0.,.5),(0.,2.),(.5,.5),(2.,2.)),
          'atlas':((0.,0.),(.5,0.),(2.,0.),(8.,0.),(0.,.5),(0.,2.),(0.,8.),(.5,.5),(2.,2.)),
          'rich':((0.,0.),(.5,0.),(2.,0.),(8.,0.),(0.,.5),(0.,2.),(0.,8.),(.5,.5),(2.,2.)),
          'richprior':((0.,0.),), 'richaffine':((0.,0.),(.5,0.),(2.,0.),(8.,0.))}
_SHIFTS=(.0001,.001,.01,.1,1.)
_RADII=(.5,2.)


def _arrays(atlas,X,mode):
    if mode=='cold':return np.zeros((len(X),0)),np.zeros((len(X),0)),None
    A,D,U,V=atlas.evaluate(X)
    if mode=='mean':
        q=A.shape[1];U=U.reshape(len(X),-1,q).mean(1);V=V.reshape(len(X),-1,q).mean(1)
    if mode in ('affine','richaffine'):V=np.zeros((len(X),0))
    if mode in ('rich','richprior'): A=np.stack((A,A+D),axis=-1)
    elif A is not None: A=A[:,:,None]
    return U,V,A


def _paths(X,Y,U,V,A,T,W,Z,B,mode,configs=None):
    x,t,*_=standard(X,T); raw=parts(x,x); cross=parts(t,x)
    Gu,Hu=_gram(U,U),_gram(W,U); Gv,Hv=_gram(V,V),_gram(Z,V)
    n=len(X);q=Y.shape[1];R=Y if A is None else np.column_stack((Y,A.reshape(n,-1)));mu=R.mean(0);R=R-mu
    for ma,md,rad in (configs if configs is not None else ((a,d,r) for a,d in _CONFIGS[mode] for r in _RADII)):
        K=kernel(raw,None,(0.,rad))+ma*Gu+md*Gv;J=kernel(cross,None,(0.,rad))+ma*Hu+md*Hv;E,F=center(K,J)
        e,Q=np.linalg.eigh((E+E.T)*.5);e=np.maximum(e,0.);rhs=Q.T@R;F=F@Q
        for l in _SHIFTS:
            pred=mu+F@(rhs/(e[:,None]+n*l));b=pred[:,:q];d=np.zeros((*b.shape,1)) if A is None else B-pred[:,q:].reshape(B.shape)
            yield (ma,md,rad,l),b,d

@dataclass(frozen=True)
class AtlasPredictor:
    atlas: RelationAtlas|None
    mode: str
    config: tuple
    weight: tuple
    state: tuple
    def predict(self,X):
        X=np.asarray(X,float);x,u,v,m,s,c,b,coef,mu=self.state
        if X.ndim!=2 or X.shape[1]!=len(m) or not np.isfinite(X).all():raise ValueError('target query')
        U,V,A=_arrays(self.atlas,X,self.mode);ma,md,rad,l=self.config
        T=kernel(parts((X-m)/s,x),None,(0.,rad))+ma*_gram(U,u)+md*_gram(V,v)
        P=mu+(T-T.mean(1)[:,None]-c+b)@coef
        if A is None:return P
        q=A.shape[1];return P[:,:q]+(A-P[:,q:].reshape(A.shape))@np.asarray(self.weight)


def fit_relation_atlas(atlas,X,Y,*,mode='atlas',seed=431,chronological=False):
    """Fit via matched target-only CV. No independent risk certificate implied.
    Affine mean is a bounded reference correction; nonlinear source features
    instead act as coordinates for *all* target outputs, learned from labels.
    """
    X,Y=_xy(X,Y)
    if mode not in _CONFIGS or (mode!='cold' and atlas is None):raise ValueError('mode')
    U,V,A=_arrays(atlas,X,mode);stats={}
    for t,h in splits(len(X),seed=seed,chronological=chronological):
        for g,b,d in _paths(X[t],Y[t],U[t],V[t],None if A is None else A[t],X[h],U[h],V[h],None if A is None else A[h],mode):
            r=(Y[h]-b).ravel();d=d.reshape(len(r),-1);e,c,G=stats.get(g,(0.,np.zeros(d.shape[1]),np.zeros((d.shape[1],d.shape[1]))));stats[g]=(e+r@r,c+d.T@r,G+d.T@d)
    best=None
    for g,(e,c,G) in stats.items():
        w=simplex_fit(c,G);score=e-2*c@w+w@G@w
        if best is None or score<best[0]:best=(score,g,w)
    _,g,w=best;ma,md,rad,l=g;x,_,m,s=standard(X,X[:0]);K=kernel(parts(x,x),None,(0.,rad))+ma*_gram(U,U)+md*_gram(V,V);E,_=center(K,K[:0]);rhs=Y if A is None else np.column_stack((Y,A.reshape(len(X),-1)));mu=rhs.mean(0);coef=np.linalg.solve((E+E.T)*.5+len(X)*l*np.eye(len(X)),rhs-mu)
    return AtlasPredictor(atlas,mode,g,tuple(map(float,w)),tuple(map(freeze,(x,U,V,m,s,K.mean(0),float(K.mean()),coef,mu))))


@dataclass(frozen=True)
class LearnedChart:
    linear: object
    nonlinear: AtlasPredictor
    amean: np.ndarray
    ascale: np.ndarray
    dmean: np.ndarray
    dscale: np.ndarray
    def evaluate(self,X):
        A=self.linear.predict(X);g=np.clip((1.5-np.max(np.abs(X),axis=1))/.5,0,1);D=np.zeros_like(A);good=g>0
        if good.any():D[good]=g[good,None]*(self.nonlinear.predict(X[good])-A[good]-self.dmean)
        return A,D,np.clip((A-self.amean)/self.ascale,-6,6),np.clip(D/self.dscale,-6,6)

def learn_relation_atlas(X,Y,env,*,seed=431,chronological=False):
    """Fit source-only affine and nonlinear maps on the same rows per environment.
    One additional pooled chart uses a subset of the same source records.
    Inputs must use source-only normalization. All target labels are excluded.
    """
    X,Y=np.asarray(X,float),np.asarray(Y,float);rng=np.random.default_rng(seed);ids=[np.sort(rng.choice(e,min(128,len(e)),replace=False)) for e in env if len(e)>=8]
    if not ids:raise ValueError('no eligible source environments')
    pool=np.concatenate(ids);ids.append(np.sort(rng.choice(pool,min(256,len(pool)),replace=False)))
    probes=X[pool];charts=[]
    for ix in ids:
        l=learn_historical_relations(X[ix],Y[ix],seed=seed);n=fit_relation_atlas(None,X[ix],Y[ix],mode='cold',seed=seed,chronological=chronological);A=l.predict(probes);D=n.predict(probes)-A
        charts.append(LearnedChart(l,n,*map(freeze,(A.mean(0),np.maximum(A.std(0),.15),D.mean(0),np.maximum(D.std(0),.10)))))
    return RelationAtlas(tuple(charts),freeze(np.zeros(X.shape[1])))
