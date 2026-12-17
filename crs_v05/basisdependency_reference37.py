"""Guarded polynomial quotient compilation on observed affine dependencies.

For every substitution P-P'=(x_j-a*x_i-b)Q exactly in Q[x]. The
query guard bounds this telescoping difference on a declared box. This is
an execution-error certificate, not a certificate of predictive transfer.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from math import comb
import json
import numpy as np
from .basiscompile import CompiledBasis, BasisBank, _frac, _float_interval, _bounds_term
from .affinecompile import _finite, _down, _up


def substitute(rows,j,i,a,b):
    """Exact quotient and remainder under x_j -> a*x_i+b (i=-1 constant)."""
    if i==j or (i<0 and a):raise ValueError('invalid substitution')
    q=len(next(iter(rows.values())));zero=(F(0),)*q
    out={};quot={}
    def add(dst,t,c,k):
        if not k:return
        t=tuple(sorted(t));dst[t]=tuple(v+k*w for v,w in zip(dst.get(t,zero),c))
    def power(n):
        for k in range(n+1):
            w=comb(n,k)*a**k*b**(n-k)
            if w:yield (i,)*k,w
    for t,c in rows.items():
        m=t.count(j);rest=tuple(k for k in t if k!=j)
        for t2,w in power(m):add(out,rest+t2,c,w)
        for l in range(m):
            for t2,w in power(l):add(quot,rest+(j,)*(m-1-l)+t2,c,w)
    return ({t:c for t,c in out.items() if any(c)}, {t:c for t,c in quot.items() if any(c)})


def box_bound(rows,R,q):
    """Centered interval enclosure of the exact quotient polynomial."""
    mid=[F(0)]*q;rad=[F(0)]*q
    for t,c in rows.items():
        m,h=_bounds_term(t,R) if t else (F(1),F(0))
        for k,v in enumerate(c):mid[k]+=m*v;rad[k]+=h*abs(v)
    return tuple(_float_interval(abs(m)+h)[2] for m,h in zip(mid,rad))


def freeze(full,rows,radius,steps):
    q=len(full.ports[1]);rows=dict(rows);rows.setdefault((),(F(0),)*q)
    terms=tuple(sorted(rows,key=lambda t:(len(t),t)))
    triples=np.array([[_float_interval(v) for v in rows[t]] for t in terms]);plan=[]
    for d in sorted({len(t) for t in terms}-{0}):
        ids=[k for k,t in enumerate(terms) if len(t)==d]
        plan.append((ids[0],ids[-1]+1,d,np.array([terms[k] for k in ids],dtype=np.intp).tobytes()))
    ref=sha256((full.reference+repr((radius,steps))).encode()).hexdigest()
    return CompiledBasis(full.scope,full.ports,full.version,full.count,terms,triples[:,:,0].tobytes(),triples[:,:,1].tobytes(),triples[:,:,2].tobytes(),radius,(0.,)*q,full.bank_token,ref,tuple(plan))


def residual_upper(X,j,i,a,b):
    """Outward enclosure for |x_j-a*x_i-b| on finite binary64 rows."""
    with np.errstate(over='ignore',invalid='ignore',under='ignore'):
        if i<0:lo=hi=np.full(len(X),b)
        else:
            p=a*X[:,i];lo=_down(_down(p)+b);hi=_up(_up(p)+b)
        return _up(np.maximum(np.abs(_down(X[:,j]-hi)),np.abs(_up(X[:,j]-lo))))


def add_bound(E,X,step):
    j,i,a,b,h=step
    with np.errstate(over='ignore',invalid='ignore',under='ignore'):
        r=residual_upper(X,j,i,a,b)
        v=_up(r[:,None]*np.asarray(h)[None,:]);v[:,np.asarray(h)==0]=0.
        return _up(E+v)


@dataclass(frozen=True)
class DependencyBasis:
    full:CompiledBasis
    reduced:CompiledBasis
    steps:tuple
    radius:tuple
    tolerance:float

    def is_current(self,bank):return bank.is_current(self.full)

    def guard(self,X,*,scope):
        X=self.full._query(X,scope);E=np.zeros((len(X),len(self.full.ports[1])))
        if not self.steps:return np.zeros(len(X),bool),E
        for step in self.steps:E=add_bound(E,X,step)
        good=np.all(np.abs(X)<=np.asarray(self.radius),axis=1)&np.all(np.isfinite(E)&(E<=self.tolerance),axis=1)
        return good,E

    def predict(self,X,*,scope):
        X=self.full._query(X,scope);g,_=self.guard(X,scope=scope)
        if not g.any():return self.full._execute(X)
        if g.all():return self.reduced._execute(X)
        out=np.empty((len(X),len(self.full.ports[1])));out[g]=self.reduced._execute(X[g]);out[~g]=self.full._execute(X[~g]);return out

    def predict_checked(self,X,*,scope):
        X=self.full._query(X,scope);g,E=self.guard(X,scope=scope)
        p=np.empty_like(E);err=np.empty_like(E)
        if g.any():
            p[g],err[g]=self.reduced.predict_checked(X[g],scope=scope);err[g]=_up(err[g]+E[g])
        if (~g).any():p[~g],err[~g]=self.full.predict_checked(X[~g],scope=scope)
        _finite(p,err);return p,err

    def conditional_obligation(self):
        """Real evaluation only, conditional on the actual row guard passing."""
        from crs_next.certificate import Obligation,Evidence
        c=self.reduced.coefficient_obligation()
        bound=float(_up(self.tolerance+c.bound))
        return Obligation(self.reduced.reference,'polynomial_real_max_abs',self.full.scope,Evidence.BOUNDED,bound,0.,c.assumptions+('dependency guard passes with the frozen substitution budget',))


def learn_dependency_basis(bank,source_X,*,radius,tolerance=.1,max_steps=8,min_pass=.8):
    """Fit candidate linear dependencies using source inputs only.

    Greedy source coverage is a planning heuristic; every actual query is
    guarded separately. A candidate must reduce active term count. Each
    eliminated variable points to a retained variable (no cyclic chains).
    """
    if not isinstance(bank,BasisBank):raise ValueError('bank type')
    radius=tuple(float(x) for x in radius);R=tuple(_frac(x) for x in radius)
    if len(R)!=len(bank.ports[0]) or any(x<0 for x in R) or not np.isfinite(tolerance) or tolerance<0 or not 0<min_pass<=1 or type(max_steps)!=int or max_steps<0:raise ValueError('invalid plan budget')
    full=bank.snapshot();X=full._query(source_X,bank.scope);X=X[np.all(np.abs(X)<=radius,axis=1)]
    rows=dict(bank._mean_cache[0]);q=len(bank.ports[1]);p=len(radius)
    if not rows:rows={(): (F(0),)*q}
    steps=[]
    if len(X)>=4 and max_steps:
        m=X.mean(0);Z=X-m;ss=np.sum(Z*Z,axis=0);cov=Z.T@Z
        candidates=[]
        for j in range(p):
            if ss[j]==0:candidates.append((0.,j,-1,0.,float(m[j])));continue
            corr=np.abs(cov[j])/np.sqrt(np.maximum(ss[j]*ss,1e-300));corr[j]=0
            for i in np.argsort(-corr)[:2]:
                if corr[i]<.90 or ss[i]==0:continue
                a=float(cov[j,i]/ss[i]);b=float(m[j]-a*m[i]);res=np.abs(X[:,j]-a*X[:,i]-b)
                candidates.append((float(np.quantile(res,.8)),j,int(i),a,b))
        # Cheap source rank, then exact quotient analysis. Bound search work.
        candidates.sort();E=np.zeros((len(X),q));removed=set();roots=set()
        for _,j,i,a,b in candidates[:max(24,4*max_steps)]:
            if len(steps)>=max_steps:break
            if j in removed or j in roots or i in removed or not any(j in t for t in rows):continue
            trial,Q=substitute(rows,j,i,_frac(a),_frac(b));trial.setdefault((),(F(0),)*q)
            if len(trial)>=len(set(rows)|{()}):continue
            try:
                h=box_bound(Q,R,q);step=(j,i,a,b,h);new=add_bound(E,X,step)
            except (ValueError,OverflowError):continue
            if np.mean(np.all(new<=tolerance,axis=1))<min_pass:continue
            steps.append(step);rows=trial;E=new;removed.add(j);roots.add(i)
    reduced=freeze(full,rows,radius,tuple(steps))
    return DependencyBasis(full,reduced,tuple(steps),radius,float(tolerance))
