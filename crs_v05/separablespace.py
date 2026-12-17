"""SECA.17: compile a two-port law into separable moment retrieval.

The compiler proves a real-arithmetic product factorization by syntax. It
is used only to propose candidates: original expressions are fitted and
assessed on independent rows before returning a model. No approximate
ranking is represented as a floating-point certificate.
"""
from dataclasses import dataclass
import numpy as np
from .abstractspace import instantiate, _port, generalize, match, Abstraction
from .bank import used
from itertools import combinations
from .continual import _dedup, _fit
from .synth import Search, Model, cost, value


def ports(t):
    if _port(t): return {t[1]}
    if isinstance(t, tuple): return set().union(*(ports(a) for a in t[1:]))
    return set()


def factor(template):
    """Extract unary factors of a product/quotient with disjoint ports.

    Nested operations within each factor are arbitrary existing expressions.
    A reciprocal is a scoring representation only; export the original tree.
    """
    if not isinstance(template,tuple) or template[0] not in ('*','/'): return None
    a,b=template[1:]
    pa,pb=ports(a),ports(b)
    if (pa,pb) not in (({0},{1}),({1},{0})): return None
    return a,b,next(iter(pa)),next(iter(pb)),template[0]=='/'


def _product_form(n):
    """Expose quotient and reciprocal-product sources in one grammar.

    This is an abstraction hypothesis, not an IEEE rewrite for execution.
    A source must have two nonconstant factors on disjoint input sets.
    """
    if not isinstance(n,tuple) or n[0] not in ('*','/'): return None
    a,b=n[1:]
    if n[0]=='/': b=('/',1.,b)
    if not used(a) or not used(b) or used(a)&used(b): return None
    def shape(x):
        if type(x) is int: return ('input',)
        if type(x) is float: return ('literal',x.hex())
        return (x[0],*(shape(q) for q in x[1:]))
    return ('*',*sorted((a,b),key=lambda x:repr(shape(x))))


def cross_form_templates(library):
    """Discover a common product skeleton across assessed quotient/product sources."""
    records=[]
    for task,(_,nodes) in library._records.items():
        for n in nodes:
            p=_product_form(n)
            if p is not None: records.append((task,n[0],p))
    if {r[1] for r in records}!={'*','/'}: return ()
    candidates={}
    for (i,o,a),(j,q,b) in combinations(records,2):
        if i==j or o==q: continue
        t=generalize(a,b)
        if t is not None and factor(t) is not None: candidates.setdefault(t,t)
    out=[]
    for t in candidates:
        sources=set(); bindings=set()
        for i,_,n in records:
            b=match(t,n)
            if b is not None: sources.add(i); bindings.add(b)
        if len(sources)>=2: out.append(Abstraction(t,tuple(sorted(sources)),2,len(bindings)))
    out.sort(key=lambda t:(-len(t.sources),-t.distinct_bindings,-cost(t.template),repr(t.template)))
    return tuple(out[:library.template_capacity])


def _operands(t,p,pool,X):
    out=[]
    with np.errstate(all='ignore'):
        for z in pool:
            bind=[0,0]; bind[p]=z
            a=np.asarray(value(instantiate(t,bind),X),float)
            out.append(a if a.shape==(len(X),) else np.full(len(X),np.nan))
    return np.column_stack(out)


def _normalize(A):
    """Positive rescaling leaves the affine fit invariant, guards moments."""
    valid=np.isfinite(A).all(0)
    a=np.where(valid[None,:],A,0.)
    scale=np.max(abs(a),axis=0)
    valid &= scale>0
    return a/np.where(valid,scale,1.),valid


def moment_scores(A,B,y,*,reference=False,block=128):
    """Affine explained sum of squares for every separable product.

    Scores use normalized factors; the original candidate is always replayed.
    Near-constant products use explicit centering to avoid cancellation.
    Reference builds bounded blocks of the exact same normalized products.
    """
    A,va=_normalize(np.asarray(A,float)); B,vb=_normalize(np.asarray(B,float))
    y=np.asarray(y,float); r=y-y.mean(); n=len(y); m,k=A.shape[1],B.shape[1]
    if reference:
        score=np.full((m,k),-np.inf); i,j=np.indices((m,k)); i=i.ravel(); j=j.ravel()
        for start in range(0,len(i),block):
            ii=i[start:start+block]; jj=j[start:start+block]
            z=A[:,ii]*B[:,jj]; z-=z.mean(0)
            den=np.sum(z*z,axis=0); num=z.T@r
            good=(den>1e-28)&va[ii]&vb[jj]
            score[ii[good],jj[good]]=num[good]**2/den[good]
        return score
    sums=A.T@B; sq=(A*A).T@(B*B)
    # Centering r explicitly makes the expression stable even with large y offset.
    num=A.T@(B*r[:,None])-sums*(r.sum()/n)
    den=sq-sums*sums/n
    good=va[:,None]&vb[None,:]; score=np.full((m,k),-np.inf)
    regular=good&(den>1e-9*np.maximum(sq,1e-28))&(den>1e-28)
    score[regular]=num[regular]**2/den[regular]
    # Explicit centered replay for potentially cancellation-dominated entries.
    i,j=np.where(good&~regular)
    for start in range(0,len(i),block):
        ii=i[start:start+block]; jj=j[start:start+block]
        z=A[:,ii]*B[:,jj]; z-=z.mean(0); d=np.sum(z*z,axis=0); a=z.T@r
        ok=d>1e-28; score[ii[ok],jj[ok]]=a[ok]**2/d[ok]
    return score


def _single(node,X,y,V):
    """Fit original expression using scaled centered values; no labels in V."""
    with np.errstate(all='ignore'):
        a=np.asarray(value(node,X),float); b=np.asarray(value(node,V),float)
        if a.shape!=(len(X),) or b.shape!=(len(V),) or not np.isfinite(a).all() or not np.isfinite(b).all(): return None
        scale=float(np.max(abs(a)))
        if scale==0 or scale>1e15 or np.max(abs(b))>1e15: return None
        z=a/scale; mu=z.mean(); z=z-mu; den=z@z
        if den<=1e-28: return None
        ym=float(y.mean()); slope=float(z@(y-ym)/den); w=slope/scale; bias=ym-slope*mu
        model=Model([node],np.array([w]),float(bias),np.inf)
        p=model.predict(V)
        if not np.isfinite(p).all() or not np.isfinite(w) or not np.isfinite(bias): return None
        return model,p


@dataclass
class SeparableResult:
    model: Model
    route: str
    pairs: int
    templates: int
    replayed: int
    gate_error: float | None
    fallback: object | None = None


def propose_separable(library,space,X,y,V,v,*,seed=431,pair_budget=32768,top=8,reference_rank=False,gate=.15,**fallback_options):
    """Optional fast path for one dominant, previously abstracted law.

    Discovery and internal assessment use disjoint training rows. V labels
    only populate reporting metadata; the existing fallback is unchanged.
    A gate is empirical, not a guarantee of equal accuracy to the fallback.
    """
    if type(pair_budget) is not int or not 1<=pair_budget<=262144 or type(top) is not int or not 1<=top<=64 or not np.isfinite(gate) or not 0<gate<=.5: raise ValueError('budget or gate')
    s=Search(X,y,V,v); X=s.X[:s.n]; V=s.X[s.n:]; y=s.y; v=s.v
    if s.d!=len(space.columns): raise ValueError('schema')
    pool=list(_dedup(n for n in list(range(s.d))+list(space.nodes) if cost(n)<=14))
    pairs=templates=replayed=0; err=None
    def fallback():
        out=library.propose(space,X,y,V,v,seed=seed,**fallback_options)
        return SeparableResult(out.model,'fallback',pairs,templates,replayed,err,out)
    if len(y)<40 or s.scale<=1e-12: return fallback()
    # Conservative scratch bound for factor arrays and dense moment matrices.
    if 8*(12*len(y)*len(pool)+12*len(pool)**2)>64*1024*1024: return fallback()
    ix=np.random.default_rng(seed).permutation(len(y)); h=ix[:max(12,len(y)//4)]; tr=ix[len(h):]
    tx,ty=X[tr],y[tr]; hx,hy=X[h],y[h]; sc=float(np.std(hy))
    if not np.isfinite(sc) or sc<=1e-12: return fallback()
    # Select solely on discovery data; assess the single selected candidate on h.
    best=None
    for t in library.templates+cross_form_templates(library):
        f=factor(t.template)
        if f is None or t.arity!=2 or pairs+len(pool)**2>pair_budget: continue
        a,b,i,j,divide=f; pairs+=len(pool)**2; templates+=1
        A=_operands(a,i,pool,tx); B=_operands(b,j,pool,tx)
        if divide:
            with np.errstate(all='ignore'): B=1./B
        scores=moment_scores(A,B,ty,reference=reference_rank)
        flat=scores.ravel(); ids=np.argsort(-flat,kind='stable')[:top]
        for k in ids:
            if not np.isfinite(flat[k]): continue
            l,r=divmod(int(k),len(pool)); bind=[None,None]; bind[i]=pool[l]; bind[j]=pool[r]
            node=instantiate(t.template,bind)
            if cost(node)>40: continue
            fit=_single(node,tx,ty,tx); replayed+=1
            if fit is None: continue
            m,p=fit; loss=float(np.mean((p-ty)**2)); key=(loss,cost(node),repr(node))
            if np.isfinite(loss) and (best is None or key<best[0]): best=(key,m)
    if best is None: return fallback()
    m=best[1]; pred=m.predict(hx); err=float(np.sqrt(np.mean((pred-hy)**2))/sc)
    # Compare to a cheap linear anchor on the independent assessment rows.
    base=_fit(list(range(s.d)),tx,ty,ridge=.01); be=float(np.sqrt(np.mean((base.predict(hx)-hy)**2))/sc)
    if not np.isfinite(err) or not np.isfinite(be) or err>gate or err>.8*be: return fallback()
    fit=_single(m.nodes[0],X,y,V)
    if fit is None: return fallback()
    model,p=fit; model.validation=float(np.sqrt(np.mean((p-v)**2))/s.scale)
    return SeparableResult(model,'separable',pairs,templates,replayed,err)
