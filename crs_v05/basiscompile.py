"""Exact weighted polynomial relation bank and domain-bounded sparse snapshots.

A term is a sorted tuple of input indices (empty = constant). The exact ledger
uses adaptive-exponent integers for binary64 dyadics, and converts to rational means
only when creating snapshots. Exact cancellation and reversibility are preserved.
Certificates concern the declared polynomial, not prediction risk or fit accuracy.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from fractions import Fraction as F
import math
import numpy as np
from .affinecompile import _schema, _finite, _down, _up, _read


def _frac(x):
    x=float(x)
    if not math.isfinite(x): raise ValueError('nonfinite coefficient')
    return F.from_float(x)


def _normalize(n,e):
    if not n:return 0,0
    shift=(abs(n)&-abs(n)).bit_length()-1
    return n>>shift,e+shift


def _dyadic(x):
    """Exact compact mantissa and exponent for a finite binary64 value."""
    x=float(x)
    if not math.isfinite(x):raise ValueError('nonfinite coefficient')
    n,d=x.as_integer_ratio()
    return _normalize(n,1-d.bit_length())


def _add_dyadic(a,b):
    n,e=a;m,f=b
    if not n:return b
    if not m:return a
    z=min(e,f)
    return _normalize((n<<(e-z))+(m<<(f-z)),z)


def _float_interval(x):
    v=float(x)
    if not math.isfinite(v): raise ValueError('coefficient overflow')
    n,d=v.as_integer_ratio(); a=n*x.denominator; b=x.numerator*d
    lo=float(np.nextafter(v,-np.inf)) if a>b else v
    hi=float(np.nextafter(v,np.inf)) if a<b else v
    if not math.isfinite(lo) or not math.isfinite(hi):raise ValueError('interval overflow')
    return v,lo,hi


def features(X,terms):
    """Canonical monomial execution; group equal degrees, share each monomial."""
    X=np.asarray(X,float); out=np.ones((len(X),len(terms)))
    for degree in sorted({len(t) for t in terms}-{0}):
        ids=[i for i,t in enumerate(terms) if len(t)==degree]
        ind=np.asarray([terms[i] for i in ids],dtype=int)
        z=X[:,ind[:,0]].copy()
        for j in range(1,degree):z*=X[:,ind[:,j]]
        out[:,ids]=z
    return out


def _bounds_term(t,R):
    a=F(1)
    for i in t:a*=R[i]
    # A nonconstant all-even monomial ranges from zero to a on a centered box.
    even=all(t.count(j)%2==0 for j in set(t))
    return (a/2,a/2) if even else (F(0),a)


@dataclass(frozen=True)
class CompiledBasis:
    scope:str
    ports:tuple
    version:int
    count:int
    terms:tuple
    coefficients:bytes
    lower:bytes
    upper:bytes
    radius:tuple|None
    residual:tuple  # outward uniform real pruning bound per output
    bank_token:object
    reference:str
    plan:tuple  # immutable (start,stop,degree,index bytes)

    @property
    def matrix(self):return _read(self.coefficients,(len(self.terms),len(self.ports[1])))

    def _query(self,X,scope):
        if scope!=self.scope:raise ValueError('scope mismatch')
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]!=len(self.ports[0]):raise ValueError('query shape')
        _finite(X)
        if self.radius is not None and np.any(np.abs(X)>np.asarray(self.radius)):raise ValueError('outside certified domain')
        return X

    def _execute(self,X):
        with np.errstate(over='ignore',invalid='ignore'):
            f=np.empty((len(X),len(self.terms)));f[:,0]=1.
            for start,stop,degree,data in self.plan:
                ix=np.frombuffer(data,dtype=np.intp).reshape(stop-start,degree)
                z=X[:,ix[:,0]]
                for j in range(1,degree):z*=X[:,ix[:,j]]
                f[:,start:stop]=z
            P=f@self.matrix
        _finite(P);return P

    def predict(self,X,*,scope):
        return self._execute(self._query(X,scope))

    def predict_with_fallback(self,X,*,scope,full):
        """Outside the declared box, use the matching exact-mean full snapshot."""
        if (type(full) is not CompiledBasis or full.bank_token is not self.bank_token
            or full.version!=self.version or full.reference!=self.reference
            or full.radius is not None or any(full.residual) or full.scope!=self.scope
            or full.ports!=self.ports):raise ValueError('incompatible fallback')
        X=full._query(X,scope)
        if self.radius is None:return self._execute(X)
        good=np.all(np.abs(X)<=np.asarray(self.radius),axis=1)
        if good.all():return self._execute(X)
        if not good.any():return full._execute(X)
        out=np.empty((len(X),len(self.ports[1])));out[good]=self._execute(X[good]);out[~good]=full._execute(X[~good]);return out

    def coefficient_obligation(self):
        """Uniform real-arithmetic bound, including coefficient rounding and pruning.
        IEEE evaluation needs the additional query check, not this obligation alone.
        """
        from crs_next.certificate import Obligation,Evidence
        if self.radius is None:raise ValueError('uniform certificate needs box')
        R=tuple(_frac(x) for x in self.radius);lo=_read(self.lower,self.matrix.shape);hi=_read(self.upper,self.matrix.shape)
        err=[_frac(x) for x in self.residual]
        for t,row,l,h in zip(self.terms,self.matrix,lo,hi):
            a=math.prod(R[i] for i in t)
            for j,(v,vlo,vhi) in enumerate(zip(row,l,h)):
                err[j]+=a*max(abs(_frac(v)-_frac(vlo)),abs(_frac(vhi)-_frac(v)))
        bound=_float_interval(max(err))[2]
        ref=sha256(self.reference.encode()+self.coefficients+self.lower+self.upper+json.dumps([self.scope,self.ports,self.terms,self.radius,self.residual],separators=(',',':')).encode()).hexdigest()
        return Obligation(ref,'polynomial_real_max_abs',self.scope,Evidence.BOUNDED,bound,0.,('declared aligned polynomial relations and positive binary64 weights','coordinate box |x_j|<=declared radii','real arithmetic evaluation of stored coefficients'))

    def predict_checked(self,X,*,scope):
        """Enclose exact weighted source mean, including pruning and FP evaluation."""
        X=self._query(X,scope);pred=self.predict(X,scope=scope)
        L,H=self._enclose(X)
        with np.errstate(over='ignore',invalid='ignore',under='ignore'):
            err=_up(np.maximum(np.abs(pred-L),np.abs(pred-H)))
        _finite(L,H,err);return pred,err

    def _enclose(self,X):
        """Independent outward enclosure of the exact reference polynomial."""
        lo=_read(self.lower,self.matrix.shape);hi=_read(self.upper,self.matrix.shape)
        L=np.zeros((len(X),len(self.ports[1])));H=np.zeros_like(L)
        with np.errstate(over='ignore',invalid='ignore',under='ignore'):
            for j,t in enumerate(self.terms):
                a=np.ones(len(X));b=a.copy()
                for i in t:
                    v=X[:,i];a,b=_down(np.minimum(a*v,b*v)),_up(np.maximum(a*v,b*v))
                products=np.stack([a[:,None]*lo[j],a[:,None]*hi[j],b[:,None]*lo[j],b[:,None]*hi[j]])
                L=_down(L+_down(products.min(0)));H=_up(H+_up(products.max(0)))
            R=np.array(self.residual);L=_down(L-R);H=_up(H+R)
        _finite(L,H);return L,H

    def predict_certified(self,X,*,scope,tolerance):
        if not np.isfinite(tolerance) or tolerance<0:raise ValueError('invalid tolerance')
        p,e=self.predict_checked(X,scope=scope)
        if np.any(e>tolerance):raise ValueError('execution exceeds tolerance')
        return p,e


class BasisBank:
    """Reversible sparse weighted sum over canonical polynomial basis terms.

    Single writer; scope/schema are explicit caller declarations. Exact rational
    arithmetic is used in the ledger, not in the fast prediction path.
    """
    def __init__(self,*,scope,ports,max_degree=4):
        _schema(scope,ports)
        if type(max_degree)!=int or not 1<=max_degree<=8:raise ValueError('degree limit')
        self._scope=scope;self._ports=ports;self._max_degree=max_degree
        self._sum={};self._sum_exp=None;self._weight=0;self._weight_exp=0;self._sources={};self._used=set();self._version=0;self._token=object();self._mean_cache=None

    @property
    def scope(self):return self._scope
    @property
    def ports(self):return self._ports
    @property
    def max_degree(self):return self._max_degree

    def _row(self,terms,coef):
        terms=tuple(terms);coef=np.asarray(coef,float);q=len(self.ports[1]);p=len(self.ports[0])
        if coef.shape!=(len(terms),q):raise ValueError('coefficient shape')
        _finite(coef);out={}
        # frexp and a power-of-two shift recover exact binary64 mantissas,
        # including subnormals. Do this in arrays, then align compact integers.
        mant,exp=np.frexp(coef)
        mant=np.ldexp(mant,53).astype(np.int64)
        exp=exp.astype(np.int64)-53
        nz=mant!=0;exponent=int(exp[nz].min()) if nz.any() else 0
        for t,c,ee in zip(terms,mant.tolist(),exp.tolist()):
            t=tuple(t)
            if len(t)>self.max_degree or any(type(i)!=int or not 0<=i<p for i in t):raise ValueError('invalid term')
            t=tuple(sorted(t));row=tuple(n<<(e-exponent) if n else 0 for n,e in zip(c,ee))
            if t in out:row=tuple(a+b for a,b in zip(out[t],row))
            out[t]=row
        return ({t:c for t,c in out.items() if any(c)},exponent)

    def _delta(self,source,d):
        # Store each source on its own exact lattice. Rebase the accumulated
        # product lattice only when a finer nonzero product enters it.
        row,e=source;n,f=d;q=len(self.ports[1]);zero=(0,)*q
        if n and row:
            exp=e+f
            if self._sum_exp is None:self._sum_exp=exp
            elif exp<self._sum_exp:
                shift=self._sum_exp-exp
                self._sum={t:tuple(v<<shift for v in c) for t,c in self._sum.items()}
                self._sum_exp=exp
            shift=exp-self._sum_exp
            multiplier=n<<shift
            for t,c in row.items():
                a=tuple(v+multiplier*z for v,z in zip(self._sum.get(t,zero),c))
                if any(a):self._sum[t]=a
                else:self._sum.pop(t,None)
            if not self._sum:self._sum_exp=None
        self._weight,self._weight_exp=_add_dyadic((self._weight,self._weight_exp),d)
        self._version+=1;self._mean_cache=None

    def append(self,terms,coef,*,source_id,scope,ports,weight=1.):
        if scope!=self.scope or ports!=self.ports:raise ValueError('scope/ports mismatch')
        if not isinstance(source_id,str) or not source_id or source_id in self._used:raise ValueError('source identity')
        w=_dyadic(weight)
        if w[0]<=0:raise ValueError('positive weight required')
        row=self._row(terms,coef);self._delta(row,w);self._sources[source_id]=(row,w);self._used.add(source_id);return self

    def reweight(self,source_id,weight):
        row,old=self._sources[source_id];w=_dyadic(weight)
        if w[0]<=0:raise ValueError('positive weight required')
        self._delta(row,_add_dyadic(w,(-old[0],old[1])));self._sources[source_id]=(row,w);return self

    def revoke(self,source_id):
        row,w=self._sources.pop(source_id);self._delta(row,(-w[0],w[1]));return self

    def compact(self):
        """Raise the product lattice by its common exact power of two.

        This is a representation-only operation, so existing snapshots and
        the rational mean cache remain valid. Useful after extreme edits.
        """
        if self._sum:
            shift=min((abs(v)&-abs(v)).bit_length()-1 for c in self._sum.values() for v in c if v)
            if shift:
                self._sum={t:tuple(v>>shift for v in c) for t,c in self._sum.items()}
                self._sum_exp+=shift
        return self

    def is_current(self,snapshot):return type(snapshot) is CompiledBasis and snapshot.bank_token is self._token and snapshot.version==self._version and snapshot.scope==self.scope and snapshot.ports==self.ports

    def snapshot(self,*,radius=None,tolerance=0.,center=True):
        """Exact cancellation + optional budgeted term elimination on a box.

        tolerance bounds *real* compression error. Actual IEEE error is added
        by predict_checked. Each output has its own remaining error budget.
        """
        if not self._sources:raise ValueError('empty bank')
        q=len(self.ports[1]);zero=(F(0),)*q;tol=_frac(tolerance)
        if tol<0:raise ValueError('invalid tolerance')
        if radius is None:
            if tol:raise ValueError('pruning requires radius')
            R=None
        else:
            radius=tuple(float(v) for v in radius)
            if len(radius)!=len(self.ports[0]):raise ValueError('radius shape')
            R=tuple(_frac(v) for v in radius)
            if any(v<0 for v in R):raise ValueError('negative radius')
        if self._mean_cache is None:
            exp=(self._sum_exp or 0)-self._weight_exp
            den=self._weight<<max(0,-exp);ns=max(0,exp)
            ds=(den&-den).bit_length()-1
            def mean(v):
                if not v:return F(0)
                v<<=ns
                sh=min(ds,(abs(v)&-abs(v)).bit_length()-1)
                return F(v>>sh,den>>sh)
            base={t:tuple(mean(v) for v in c) for t,c in self._sum.items()}
            digest=sha256(json.dumps([self.scope,self.ports],separators=(',',':')).encode())
            for t,c in sorted(base.items()):
                digest.update(repr((t,tuple((v.numerator,v.denominator) for v in c))).encode())
            self._mean_cache=(base,digest.hexdigest())
        base,reference=self._mean_cache;rows=base.copy();err=list(zero)
        if R is not None and tol:
            candidates=[]
            for t,c in rows.items():
                if not t:continue
                mid,rad=_bounds_term(t,R)
                if not center:rad+=mid;mid=F(0)
                costs=tuple(abs(v)*rad for v in c)
                candidates.append((max(costs),t,mid,costs))
            for _,t,mid,cost in sorted(candidates):
                if all(a+b<=tol for a,b in zip(err,cost)):
                    c=rows.pop(t);rows[()]=tuple(a+mid*b for a,b in zip(rows.get((),zero),c));err=[a+b for a,b in zip(err,cost)]
        rows.setdefault((),zero);terms=tuple(sorted(rows,key=lambda t:(len(t),t)))
        triples=np.array([[_float_interval(v) for v in rows[t]] for t in terms],float)
        plan=[]
        for degree in sorted({len(t) for t in terms}-{0}):
            ids=[i for i,t in enumerate(terms) if len(t)==degree];ix=np.array([terms[i] for i in ids],dtype=np.intp)
            plan.append((ids[0],ids[-1]+1,degree,ix.tobytes()))
        return CompiledBasis(self.scope,self.ports,self._version,len(self._sources),terms,triples[:,:,0].tobytes(),triples[:,:,1].tobytes(),triples[:,:,2].tobytes(),radius,tuple(_float_interval(e)[2] for e in err),self._token,reference,tuple(plan))

    def snapshot_family(self,*,radius,tolerances,center=True):
        """Return (full, bounded snapshots) with one shared exact pruning plan.

        Each tolerance independently applies the same greedy admission rule as
        snapshot(); unchanged terms reuse their outward coefficient intervals.
        All temporary candidate state is local to this call (single writer).
        """
        radius=tuple(float(v) for v in radius)
        if len(radius)!=len(self.ports[0]):raise ValueError('radius shape')
        R=tuple(_frac(v) for v in radius)
        if any(v<0 for v in R):raise ValueError('negative radius')
        tt=tuple(_frac(v) for v in tolerances)
        if any(v<0 for v in tt):raise ValueError('invalid tolerance')
        full=self.snapshot();base,reference=self._mean_cache
        q=len(self.ports[1]);zero=(F(0),)*q
        candidates=[]
        if any(tt):
            for t,c in base.items():
                if not t:continue
                mid,rad=_bounds_term(t,R)
                if not center:rad+=mid;mid=F(0)
                costs=tuple(abs(v)*rad for v in c)
                candidates.append((max(costs),t,mid,costs))
            candidates.sort()
        indices={t:i for i,t in enumerate(full.terms)}
        orig=np.stack((full.matrix,_read(full.lower,full.matrix.shape),_read(full.upper,full.matrix.shape)),axis=-1)
        out=[]
        for tol in tt:
            deleted=set();constant=base.get((),zero);err=zero
            if tol:
                for _,t,mid,cost in candidates:
                    new=tuple(a+b for a,b in zip(err,cost))
                    if all(v<=tol for v in new):
                        deleted.add(t);constant=tuple(a+mid*b for a,b in zip(constant,base[t]));err=new
            terms=tuple(t for t in full.terms if t not in deleted)
            triples=orig[[indices[t] for t in terms]].copy()
            triples[0]=[_float_interval(v) for v in constant]
            plan=[]
            for degree in sorted({len(t) for t in terms}-{0}):
                ids=[i for i,t in enumerate(terms) if len(t)==degree];ix=np.array([terms[i] for i in ids],dtype=np.intp)
                plan.append((ids[0],ids[-1]+1,degree,ix.tobytes()))
            out.append(CompiledBasis(self.scope,self.ports,self._version,len(self._sources),terms,triples[:,:,0].tobytes(),triples[:,:,1].tobytes(),triples[:,:,2].tobytes(),radius,tuple(_float_interval(e)[2] for e in err),self._token,reference,tuple(plan)))
        return full,tuple(out)
