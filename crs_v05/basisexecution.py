"""Optional fused Horner execution for immutable polynomial snapshots.

No build at import. A plan is an exact real-arithmetic rewrite of the stored
binary64 coefficients. Existing interval evaluation remains the independent
certificate producer; its enclosure is compared with the actual new output.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import os, subprocess, tempfile
import numpy as np
from .basiscompile import CompiledBasis
from .basisdependency import DependencyBasis
from .affinecompile import _finite, _up


@lru_cache(maxsize=1)
def _native():
    """Return None on unsupported platforms/compiler failure; no network."""
    try:
        with tempfile.TemporaryDirectory(prefix='crs-basis-') as d:
            target=Path(d)/'basis.so'
            subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC','-fno-fast-math','-ffp-contract=off',str(Path(__file__).with_suffix('.cpp')),'-o',str(target)],check=True,capture_output=True,timeout=60)
            lib=ct.CDLL(str(target))
        f=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');b=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
        lib.crs_horner.argtypes=[f,f,i,i,i,ct.c_int,ct.c_int,ct.c_int,ct.c_int,f];lib.crs_horner.restype=ct.c_int
        lib.crs_features.argtypes=[f,i,i,ct.c_int,ct.c_int,ct.c_int,f];lib.crs_features.restype=ct.c_int
        lib.crs_guard.argtypes=[f,f,i,i,f,f,f,ct.c_double,ct.c_int,ct.c_int,ct.c_int,ct.c_int,b];lib.crs_guard.restype=ct.c_int
        return lib
    except (OSError,subprocess.SubprocessError,AttributeError):return None


def _trie(snapshot):
    """Postorder trie, one edge per distinct nonempty monomial prefix."""
    q=len(snapshot.ports[1]);root={};values={t:row for t,row in zip(snapshot.terms,snapshot.matrix)}
    for term in snapshot.terms:
        n=root
        for i in term:n=n.setdefault(i,{})
    coef=[];starts=[0];variables=[];children=[]
    def visit(node,prefix):
        ch=[(j,visit(child,prefix+(j,))) for j,child in sorted(node.items())]
        idx=len(coef);coef.append(values[prefix] if prefix in values else np.zeros(q))
        for j,k in ch:variables.append(j);children.append(k)
        starts.append(len(variables));return idx
    visit(root,())
    return (np.asarray(coef,dtype='d').tobytes(),np.asarray(starts,dtype='i4').tobytes(),np.asarray(variables,dtype='i4').tobytes(),np.asarray(children,dtype='i4').tobytes())


@dataclass(frozen=True)
class BasisExecution:
    snapshot:CompiledBasis
    coef:bytes
    starts:bytes
    variables:bytes
    children:bytes
    term_starts:bytes
    term_indices:bytes
    native:bool=True

    def __post_init__(self):
        s=self.snapshot
        if type(s) is not CompiledBasis or not s.terms or not len(s.ports[0]) or not len(s.ports[1]):raise ValueError('invalid snapshot')
        if any(not isinstance(t,tuple) or len(t)>8 or any(type(j)!=int or not 0<=j<len(s.ports[0]) for j in t) for t in s.terms):raise ValueError('invalid monomial index')
        if len(set(s.terms))!=len(s.terms) or not np.isfinite(s.matrix).all():raise ValueError('invalid monomial coefficients')
        expected=_trie(s)
        if (self.coef,self.starts,self.variables,self.children)!=expected:raise ValueError('invalid Horner graph')
        starts=np.cumsum([0]+[len(t) for t in s.terms],dtype=np.int64)
        if int(starts[-1])>np.iinfo(np.int32).max or self.term_starts!=starts.astype('i4').tobytes() or self.term_indices!=np.array([j for t in s.terms for j in t],'i4').tobytes():raise ValueError('invalid packed graph')

    @property
    def route(self):
        return 'horner' if len(self.snapshot.ports[1])<=4 else 'packed_gram'

    @property
    def nodes(self):return len(self.starts)//4-1
    @property
    def multiplications(self):return len(self.children)//4*len(self.snapshot.ports[1])
    @property
    def native_available(self):return self.native and _native() is not None

    def _execute(self,X):
        s=self.snapshot;q=len(s.ports[1]);lib=_native() if self.native else None
        if lib is None or not len(X):return s._execute(X)
        X=np.ascontiguousarray(X,dtype='d');out=np.empty((len(X),q));
        # Native API uses 32-bit indices; large queries have the reference path.
        if max(len(X),X.shape[1],q,self.nodes)>np.iinfo(np.int32).max:return s._execute(X)
        if self.route=='packed_gram':
            # Fill row-contiguous monomial tiles once, then reuse BLAS over all outputs.
            # Fixed memory limit, independent of target test performance.
            terms=len(s.terms);offsets=np.frombuffer(self.term_starts,'i4');indices=np.frombuffer(self.term_indices,'i4');C=s.matrix
            block=max(1,min(2048,262144//terms))
            for i in range(0,len(X),block):
                v=X[i:i+block];f=np.empty((len(v),terms))
                status=lib.crs_features(v,offsets,indices,len(v),v.shape[1],terms,f)
                if status==1:raise RuntimeError('unsupported native floating-point environment')
                if status:return s._execute(X)
                out[i:i+block]=f@C
            if not np.isfinite(out).all():return s._execute(X)
            return out
        status=lib.crs_horner(X,np.frombuffer(self.coef,'d'),np.frombuffer(self.starts,'i4'),np.frombuffer(self.variables,'i4'),np.frombuffer(self.children,'i4'),len(X),X.shape[1],q,self.nodes,out)
        if status==1:raise RuntimeError('unsupported native floating-point environment')
        if status or not np.isfinite(out).all():return s._execute(X)
        return out

    def predict(self,X,*,scope):return self._execute(self.snapshot._query(X,scope))

    def predict_with_fallback(self,X,*,scope,full):
        if type(full) is not BasisExecution:raise ValueError('compiled fallback required')
        s,f=self.snapshot,full.snapshot
        if (f.bank_token is not s.bank_token or f.version!=s.version or f.reference!=s.reference or f.radius is not None or any(f.residual) or f.scope!=s.scope or f.ports!=s.ports):raise ValueError('incompatible fallback')
        X=f._query(X,scope)
        if s.radius is None:return self._execute(X)
        g=np.all(np.abs(X)<=s.radius,axis=1)
        if g.all():return self._execute(X)
        if not g.any():return full._execute(X)
        out=np.empty((len(X),len(s.ports[1])));out[g]=self._execute(X[g]);out[~g]=full._execute(X[~g]);return out

    def predict_checked(self,X,*,scope):
        X=self.snapshot._query(X,scope);p=self._execute(X);lo,hi=self.snapshot._enclose(X)
        # Independent reference enclosure compared with the actual output,
        # no assumption about its operation ordering or BLAS reduction tree.
        with np.errstate(over='ignore',invalid='ignore',under='ignore'):
            err=_up(np.maximum(np.abs(p-lo),np.abs(p-hi)))
        _finite(p,err);return p,err

    def predict_certified(self,X,*,scope,tolerance):
        if not np.isfinite(tolerance) or tolerance<0:raise ValueError('invalid tolerance')
        p,e=self.predict_checked(X,scope=scope)
        if np.any(e>tolerance):raise ValueError('execution exceeds tolerance')
        return p,e


def compile_basis_execution(snapshot,*,native=True):
    if type(snapshot) is not CompiledBasis:raise ValueError('compiled basis required')
    starts=np.cumsum([0]+[len(t) for t in snapshot.terms],dtype=np.int64)
    if max(len(snapshot.terms),len(snapshot.ports[0]),int(starts[-1]))>np.iinfo(np.int32).max:raise ValueError('native plan size limit')
    return BasisExecution(snapshot,*_trie(snapshot),starts.astype('i4').tobytes(),np.array([j for t in snapshot.terms for j in t],'i4').tobytes(),bool(native))


@dataclass(frozen=True)
class DependencyExecution:
    plan:DependencyBasis
    full:BasisExecution
    reduced:BasisExecution
    indices:bytes
    roots:bytes
    parameters:bytes
    bounds:bytes

    def __post_init__(self):
        p=self.plan
        if type(p) is not DependencyBasis or self.full.snapshot is not p.full or self.reduced.snapshot is not p.reduced:raise ValueError('incompatible dependency snapshots')
        n=len(p.full.ports[0]);q=len(p.full.ports[1]);steps=p.steps
        if len(p.radius)!=n or len(p.margin)!=q or any(not (0<=s[0]<n and -1<=s[1]<n and len(s[4])==q) for s in steps):raise ValueError('invalid dependency shape')
        if (self.indices,self.roots,self.parameters,self.bounds)!=(np.array([s[0] for s in steps],'i4').tobytes(),np.array([s[1] for s in steps],'i4').tobytes(),np.array([(s[2],s[3]) for s in steps],'d').tobytes(),np.array([s[4] for s in steps],'d').tobytes()):raise ValueError('invalid dependency graph')

    def _guard(self,X):
        p=self.plan;lib=_native() if self.full.native else None
        if not p.steps:return np.zeros(len(X),bool)
        if lib is None or not len(X) or max(len(X),X.shape[1],len(p.steps),len(p.margin))>np.iinfo(np.int32).max:return p._guard(X)[0]
        X=np.ascontiguousarray(X,dtype='d');g=np.empty(len(X),'u1');q=len(p.margin)
        status=lib.crs_guard(X,np.asarray(p.radius,'d'),np.frombuffer(self.indices,'i4'),np.frombuffer(self.roots,'i4'),np.frombuffer(self.parameters,'d'),np.frombuffer(self.bounds,'d'),np.asarray(p.margin,'d'),p.tolerance,len(X),X.shape[1],q,len(p.steps),g)
        if status==1:raise RuntimeError('unsupported native floating-point environment')
        if status:return p._guard(X)[0]
        return g.astype(bool)

    def guard(self,X,*,scope):
        """Admission mask; canonical diagnostic bounds remain plan.guard."""
        return self._guard(self.plan.full._query(X,scope))

    def predict(self,X,*,scope):
        X=self.plan.full._query(X,scope)
        if not self.plan.steps:return self.full._execute(X)
        g=self._guard(X)
        if not g.any():return self.full._execute(X)
        if g.all():return self.reduced._execute(X)
        out=np.empty((len(X),len(self.plan.full.ports[1])));out[g]=self.reduced._execute(X[g]);out[~g]=self.full._execute(X[~g]);return out

    def predict_checked(self,X,*,scope):
        X=self.plan.full._query(X,scope);g,E=self.plan._guard(X)
        # Reference guard independently supplies the deterministic substitution bound.
        # Check the actual native dispatch to prevent mismatched certificates.
        if not np.array_equal(g,self._guard(X)):raise RuntimeError('native guard mismatch')
        p=np.empty_like(E);err=np.empty_like(E)
        if g.any():
            p[g],err[g]=self.reduced.predict_checked(X[g],scope=scope);err[g]=_up(err[g]+E[g])
        if (~g).any():p[~g],err[~g]=self.full.predict_checked(X[~g],scope=scope)
        _finite(p,err);return p,err

    def predict_certified(self,X,*,scope,tolerance):
        if not np.isfinite(tolerance) or tolerance<0:raise ValueError('invalid tolerance')
        p,e=self.predict_checked(X,scope=scope)
        if np.any(e>tolerance):raise ValueError('execution exceeds tolerance')
        return p,e

    def is_current(self,bank):return self.plan.is_current(bank)


def compile_dependency_execution(plan,*,native=True):
    if type(plan) is not DependencyBasis:raise ValueError('dependency basis required')
    steps=plan.steps
    return DependencyExecution(plan,compile_basis_execution(plan.full,native=native),compile_basis_execution(plan.reduced,native=native),np.array([s[0] for s in steps],'i4').tobytes(),np.array([s[1] for s in steps],'i4').tobytes(),np.array([(s[2],s[3]) for s in steps],'d').tobytes(),np.array([s[4] for s in steps],'d').tobytes())
