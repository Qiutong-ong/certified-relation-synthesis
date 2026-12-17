"""SECA.12: fold-local conditional residual spectrum (CRS-CRS).
Empirical prediction improvement; not a numerical error certificate.
"""
from dataclasses import dataclass
import numpy as np
from .growthspace import GrowthLawSpace
from .continual import _Values, _key, _fit
from .innovation import _path
from .synth import Search, Model

RAW=(.001,.01,.1,1.)
LAM=(1.,.1,.01,.001)
# Model-selection grid is fixed before evaluating held-out targets.
CONFIGS=tuple(('raw',a,0,0.) for a in RAW)+tuple((family,.01,k,lam) for family in ('smooth','joint') for k in (8,32,96) for lam in LAM)

@dataclass
class AccuracyResult:
    model: Model
    route: str
    config: tuple
    fold_sse: np.ndarray
    baseline: Model


def _dictionary(space,X,V):
    """Train-local dimensionless operands and bounded-complexity innovations."""
    d=X.shape[1]; nodes=[]; kinds=[]; seen=set(); cache=_Values(np.vstack((X,V))); columns=[]
    def add(node,kind):
        key=_key(node)
        if key in seen: return
        seen.add(key); z=np.asarray(cache.get(node),float)
        if z.shape!=(len(X)+len(V),) or not np.isfinite(z).all() or z[:len(X)].std()<=1e-12 or np.max(np.abs(z))>1e15: return
        nodes.append(node); kinds.append(kind); columns.append(z)
    norm=[]
    for i in range(d):
        s=float(X[:,i].std()); m=float(X[:,i].mean())
        if s<=1e-12: continue
        z=('/',('-',i,m),s); norm.append(z)
        # A hinge is represented using the existing expression grammar.
        for q in np.unique(np.quantile(X[:,i],[.2,.5,.8])):
            add(('abs',('/',('-',i,float(q)),s)),'smooth')
        add(('^',z,2.),'smooth')
    for node in space.nodes: add(node,'smooth')
    for i,a in enumerate(norm):
        for b in norm[i+1:]: add(('*',a,b),'joint')
    A=np.column_stack(columns) if columns else np.empty((len(X)+len(V),0))
    return nodes,np.array(kinds,dtype=str),A[:len(X)],A[len(X):]


def _rank(B,A,y):
    """Exact conditional diagonal gain of a standardized ridge anchor."""
    if not A.shape[1]: return np.empty(0)
    b=(B-B.mean(0))/np.maximum(B.std(0),1e-12)
    a=(A-A.mean(0))/np.maximum(A.std(0),1e-12); r=y-y.mean(); n=len(y)
    h=np.linalg.solve(b.T@b+.01*n*np.eye(b.shape[1]),b.T@np.column_stack((r,a)))
    num=a.T@(r-b@h[:,0]); den=np.sum(a*(a-b@h[:,1:]),axis=0)+.01*n
    return num*num/np.maximum(den,.01*n)


def _paths(space,X,y,V,chosen=None):
    nodes,kinds,A,AV=_dictionary(space,X,V); d=X.shape[1]; rank=_rank(X,A,y)
    # All candidate selection uses fit rows, not held-out labels.
    configs=CONFIGS if chosen is None else (chosen,)
    predictions={}; models={}
    for family in ('raw','smooth','joint'):
        group=[c for c in configs if c[0]==family]
        if not group: continue
        if family=='raw':
            for c in group:
                m=_fit(list(range(d)),X,y,ridge=c[1]); predictions[c]=m.predict(V); models[c]=m
            continue
        ids=np.flatnonzero(kinds=='smooth') if family=='smooth' else np.arange(len(nodes))
        ids=ids[np.argsort(-rank[ids],kind='stable')]
        for k in sorted({c[2] for c in group}):
            cc=[c for c in group if c[2]==k]; take=ids[:k]; lam=tuple(c[3] for c in cc)
            p,w,a,b=_path(X,A[:,take],y,V,AV[:,take],lam,base_ridge=.01)
            for j,c in enumerate(cc):
                predictions[c]=p[:,j]
                models[c]=Model(list(range(d))+[nodes[i] for i in take],np.r_[w[:,j],a[:,j]],float(b[j]),np.inf)
    return predictions,models


class AccuracyLawSpace(GrowthLawSpace):
    """Optional accuracy-first learner. Historic growth/quotient APIs unchanged."""
    def propose_accuracy(self,X,y,V,v,*,seed=431,reference=False,_history=None,_anchors=None,_work=None):
        from .contractspace import contracted_paths
        paths = _paths if reference else contracted_paths
        s=Search(X,y,V,v); X=s.X[:s.n]; V=s.X[s.n:]; y=s.y; v=s.v
        if s.d!=len(self.columns): raise ValueError('schema')
        # A paired abstraction run shares unchanged law-program anchors.
        # The cache is local to a single target and is never persisted.
        def anchor(k,x,t,w,u):
            if _anchors is not None and k in _anchors: return _anchors[k]
            m=self.propose_quotient(x,t,w,u,seed=seed).model
            if _anchors is not None: _anchors[k]=m
            return m
        baseline=anchor(-1,X,y,V,v)
        if len(y)<32: return AccuracyResult(baseline,'baseline',(),np.empty((0,0)),baseline)
        folds=np.array_split(np.random.default_rng(seed).permutation(len(y)),4)
        losses=[]; baseline_losses=[]
        for k,h in enumerate(folds):
            tr=np.ones(len(y),bool); tr[h]=False
            b=anchor(k,X[tr],y[tr],X[h],y[h])
            opts={} if reference else {"export":False,"history":None if _history is None else np.vstack((_history[:len(y)][tr],_history[h])),"work":None if _work is None else _work.setdefault(k,{})}
            p,_=paths(self,X[tr],y[tr],X[h],**opts); losses.append([np.sum((p[c]-y[h])**2) for c in CONFIGS]); baseline_losses.append(np.sum((b.predict(X[h])-y[h])**2))
        loss=np.column_stack((baseline_losses,np.asarray(losses)))
        # Paired gains; penalize unstable improvement and tiny gains.
        gain=loss[:,[0]]-loss; merit=gain.sum(0)+.5*np.minimum(gain.min(0),0.)
        merit[(gain>0).sum(0)<2]=-np.inf; merit[0]=0.
        j=int(np.argmax(merit)); energy=np.sum((y-y.mean())**2)
        if j==0 or merit[j]<.002*energy: return AccuracyResult(baseline,'baseline',(),loss,baseline)
        c=CONFIGS[j-1]; p,models=paths(self,X,y,V,c,**({} if reference else {"history":_history,"work":None if _work is None else _work.setdefault(-1,{})})); m=models[c]; pred=m.predict(V)
        if not np.isfinite(pred).all() or not np.allclose(pred,p[c],rtol=1e-8,atol=1e-8*s.scale): return AccuracyResult(baseline,'baseline',(),loss,baseline)
        m.validation=float(np.sqrt(np.mean((pred-v)**2))/s.scale)
        return AccuracyResult(m,c[0],c,loss,baseline)
