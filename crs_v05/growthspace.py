"""SECA.11: residual-contracted relation generation and independent admission.

No search labels from the internal confirmation partition enter pair ranking.
The external validation labels score proposals only; confirm_growth explicitly
uses independent task labels to decide admission for future tasks.
"""
from dataclasses import dataclass
import numpy as np
from .quotientspace import QuotientLawSpace
from .lawspace import _direction, _LawProgram
from .continual import _Values, _key
from .bank import check_node
from .synth import Model, Search, cost, value


def pair_scores(Z, r, *, materialize=False):
    """Centered one-column ridge gain for every unordered product, diagonal included.

    Z is fold-local normalized operands. Product dot residual and variance are
    contracted without storing the n x (p*(p+1)/2) design. The dense option is
    a reference with the same mathematical score, not a separate algorithm.
    """
    Z=np.asarray(Z,float); r=np.asarray(r,float)
    if Z.ndim!=2 or r.shape!=(len(Z),) or len(Z)==0: raise ValueError('shape')
    n,p=Z.shape; i,j=np.triu_indices(p); r=r-r.mean()
    if materialize:
        num=np.empty(len(i)); den=np.empty(len(i))
        # Memory-bounded explicit baseline: no giant full design allocation.
        for k in range(0,len(i),256):
            sl=slice(k,k+256); A=Z[:,i[sl]]*Z[:,j[sl]]; A-=A.mean(0)
            num[sl]=r@A; den[sl]=np.einsum('ij,ij->j',A,A)
    else:
        means=Z.T@Z; sq=Z*Z
        second=sq.T@sq; centered=second-means*means/n
        den=centered[i,j]; num=(Z.T@(r[:,None]*Z))[i,j]
        # Subtraction can lose a nearly constant product's variance. Replay
        # only ambiguous entries directly; zeros remain invalid.
        uncertain=den<=64*np.finfo(float).eps*np.maximum(second[i,j],1e-30)
        for k in np.flatnonzero(uncertain):
            a=Z[:,i[k]]*Z[:,j[k]]; a-=a.mean()
            den[k]=a@a; num[k]=r@a
    score=np.full(len(i),-np.inf)
    ok=(den>1e-20*n)&np.isfinite(den)&np.isfinite(num)
    score[ok]=num[ok]**2/(1.01*den[ok])
    return i,j,score


def _eval(node,x):
    with np.errstate(all='ignore'):
        z=np.asarray(value(node,x),float)
    if z.shape!=(len(x),) or not np.isfinite(z).all() or np.max(np.abs(z))>1e15:
        return None
    return z


def _correction_state(base,X,y):
    mu=X.mean(0); sd=np.maximum(X.std(0),1e-12)
    return mu,sd,np.linalg.pinv((X-mu)/sd,rcond=1e-10),y-base.predict(X)


def _fit_correction(base, node, X, y, *, state=None):
    z=_eval(node,X)
    if state is None: state=_correction_state(base,X,y)
    mu,sd,inv,r=state
    pred=y-r
    if z is None or not np.isfinite(pred).all(): return None
    mean=float(z.mean()); t=z-mean; den=float(t@t)
    if den<=1e-20*len(X): return None
    # Remove the component of the new relation already explained by raw
    # coordinates. Apply only the resulting rank-one correction, so a gain
    # cannot be obtained by silently relaxing the anchor's ridge penalty.
    h=(inv@t)/sd
    q=t-(X-mu)@h; energy=float(q@q)
    if energy<=1e-12*den: return None
    slope=float(q@r/(1.01*energy))
    bias=float(slope*(mu@h-mean))
    if not np.isfinite([slope,bias,*h]).all(): return None
    merged={}
    for n,w in zip(list(base.nodes)+list(range(X.shape[1]))+[node],np.r_[base.weights,-slope*h,slope]):
        key=_key(n)
        if key not in merged: merged[key]=[n,0.]
        merged[key][1]+=float(w)
    return Model([n for n,w in merged.values()],np.array([w for n,w in merged.values()]),base.bias+bias,np.inf)


def _sse(m,X,y):
    p=m.predict(X)
    if not np.isfinite(p).all(): return np.inf
    r=p-y; return float(r@r)


def _pool(space,X,indices):
    cache=_Values(X); nodes=[]; columns=[]
    # Normalize once using discovery labels' rows only (no label dependence).
    for node in list(range(X.shape[1]))+list(space.nodes):
        if cost(node)>14: continue
        z=np.asarray(cache.get(node),float)
        if z.shape!=(len(X),) or not np.isfinite(z).all() or np.max(np.abs(z))>1e15: continue
        mu=float(z[indices].mean()); scale=float(z[indices].std())
        if scale<=1e-12 or not np.isfinite(scale): continue
        q=(z-mu)/scale
        if not np.isfinite(q).all() or np.max(np.abs(q))>1e7: continue
        nodes.append(('/',('-',node,mu),scale)); columns.append(q)
    return nodes,np.column_stack(columns) if columns else np.empty((len(X),0))


@dataclass
class GrowthResult:
    model: Model
    base: Model
    route: str
    candidate: tuple | None
    screened_pairs: int
    verified_pairs: int
    internal_gain: float


@dataclass
class Admission:
    accepted: bool
    relative_gain: float
    base_sse: float
    candidate_sse: float


class GrowthLawSpace(QuotientLawSpace):
    """Optional self-expanding relation space. Existing default solver unchanged."""
    def propose_growth(self,X,y,V,v,*,seed=431,shortlist=8,min_gain=.02,materialize=False):
        s=Search(X,y,V,v); X=s.X[:s.n]; V=s.X[s.n:]; y=s.y; v=s.v
        if s.d!=len(self.columns) or type(shortlist) is not int or not 1<=shortlist<=32 or not 0<=min_gain<1: raise ValueError('growth settings')
        base=self.propose_quotient(X,y,V,v,seed=seed).model
        result=GrowthResult(base,base,'base',None,0,0,0.)
        if len(y)<40: return result
        order=np.random.default_rng(seed+17).permutation(len(y)); a,b=np.split(order,[int(.65*len(y))])
        anchor=self.propose_quotient(X[a],y[a],X[b],y[b],seed=seed).model
        r=y[a]-anchor.predict(X[a]); initial=_sse(anchor,X[b],y[b]); nodes,Z=_pool(self,X,a)
        if not nodes or not np.isfinite(initial) or initial<=1e-20 or not np.isfinite(r).all(): return result
        # Exact numerator of the raw-conditional gain. The full product
        # variance is a conservative denominator proxy; shortlisted pairs
        # get the exact residualized direction in _fit_correction.
        state=_correction_state(anchor,X[a],y[a]); mu,sd,inv,_=state
        B=(X[a]-mu)/sd; r=r-r.mean(); r=r-B@(inv@r)
        i,j,score=pair_scores(Z[a],r,materialize=materialize)
        result.screened_pairs=len(score)
        # Score ties have deterministic index order; direct checks of the
        # shortlist eliminate any optimistic screening or ranking errors.
        selected=np.argsort(-score,kind='stable')[:shortlist]; best=initial
        for k in selected:
            if not np.isfinite(score[k]): continue
            node=('*',nodes[i[k]],nodes[j[k]])
            if cost(node)>40: continue
            m=_fit_correction(anchor,node,X[a],y[a],state=state); result.verified_pairs+=1
            if m is None: continue
            err=_sse(m,X[b],y[b])
            if err<best: best=err; result.candidate=node
        gain=(initial-best)/initial
        if result.candidate is None or gain<min_gain:
            result.candidate=None; return result
        model=_fit_correction(base,result.candidate,X,y)
        if model is None or not np.isfinite(model.predict(V)).all():
            result.candidate=None; return result
        model.validation=float(np.sqrt(_sse(model,V,v)/len(v))/s.scale)
        result.model=model; result.route='grown'; result.internal_gain=float(gain)
        return result

    def confirm_growth(self,candidate,X,y,V,v,*,seed=431,min_gain=.02,max_error=1.,innovation_direction=True):
        """Confirm a fixed discovered node on a *different* task before retention.

        Caller must supply independent task rows, not the discovery/selection
        rows. V,v are admission evidence, not a test of subsequent performance.
        No mutation when the candidate fails. No raw observations are stored.
        """
        s=Search(X,y,V,v); X=s.X[:s.n]; V=s.X[s.n:]; y=s.y; v=s.v
        if s.d!=len(self.columns) or not 0<=min_gain<1 or not np.isfinite(max_error) or max_error<0: raise ValueError('admission settings')
        node=check_node(candidate,s.d)
        if not isinstance(node,tuple) or cost(node)>40: raise ValueError('candidate')
        base=self.propose_quotient(X,y,V,v,seed=seed).model; err0=_sse(base,V,v)
        model=_fit_correction(base,node,X,y)
        err1=_sse(model,V,v) if model is not None else np.inf
        gain=(err0-err1)/err0 if np.isfinite(err0) and err0>1e-20 and np.isfinite(err1) else -np.inf
        ok=False
        if gain>=min_gain:
            # Put the new relation first so bounded FIFO cannot silently
            # discard the very atom that passed independent confirmation.
            key=_key(node); order=sorted(range(len(model.nodes)),key=lambda i:_key(model.nodes[i])!=key)
            stored=Model([model.nodes[i] for i in order],model.weights[order],model.bias,model.validation)
            ok=self.remember(stored,V,v,max_error=max_error)
            if ok and innovation_direction:
                # Keep the incremental relation, not just the full target
                # model. It is admitted by conditional predictive evidence,
                # not by pretending that it predicts the entire target alone.
                direction=_direction(list(model.nodes)+list(base.nodes),np.r_[model.weights,-base.weights])
                allowed={_key(n) for n in self.nodes}|{_key(i) for i in range(s.d)}
                if direction and all(_key(n) in allowed for n,w in direction):
                    seen=set(); laws=[]
                    for law in [direction]+list(self.laws):
                        k=tuple((_key(n),w.hex()) for n,w in law)
                        if k not in seen: laws.append(law);seen.add(k)
                    self._laws=laws[:self.law_capacity];self._program=_LawProgram(self._laws)
        return Admission(bool(ok),float(gain),err0,err1)
