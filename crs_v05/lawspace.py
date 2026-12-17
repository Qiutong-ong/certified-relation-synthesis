"""Persistent source-law directions: learn in a small structured coefficient space.

A historical model contributes its assessed symbolic direction (coefficient
ratios, not training observations). Target folds learn a new scale jointly with
raw features. Expansion into independently weighted operands is optional.
The transfer gate is empirical; numerical exactness certificates are separate.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from .continual import RelationSpace, _fit, _key
from .innovation import _path, _moment_cv, PENALTIES, propose_innovation
from .bank import check_node
from .synth import Model, Search, OPS, cost


@dataclass
class LawResult:
    model: Model
    route: str
    penalty: float
    laws: int
    operands: int
    fold_sse: np.ndarray
    fitted_dimension: int


def _direction(nodes, weights):
    """Canonical sparse coefficient direction, invariant to overall gain/sign."""
    terms = {}
    for n, w in zip(nodes, weights, strict=True):
        if type(n) is float: continue  # constant absorbed in target intercept
        k = _key(n)
        terms[k] = (n, terms.get(k, (n, 0.))[1] + float(w))
    terms = sorted((k, n, w) for k, (n, w) in terms.items() if w != 0.)
    if not terms: return ()
    scale = max(abs(w) for _, _, w in terms)
    if not np.isfinite(scale) or scale <= 0: return ()
    # Fix orientation on the largest coefficient, which avoids tiny-pivot noise.
    sign = np.sign(max(terms, key=lambda t: abs(t[2]))[2])
    return tuple((n, float(w / scale * sign)) for _, n, w in terms if w/scale != 0.)


class LawSpace(RelationSpace):
    """Bounded schema-specific store of operands and learned coefficient ratios.

    Storage is symbolic. An accepted source may have more terms than capacity;
    directions are restricted to surviving terms and raw columns. Target CV,
    not historical source accuracy, decides whether a restricted law is useful.
    """
    def __init__(self, columns, capacity=48, law_capacity=12):
        super().__init__(columns, capacity)
        if type(law_capacity) is not int or not 1 <= law_capacity <= 32:
            raise ValueError('law capacity')
        self.law_capacity = law_capacity
        self._laws = []
        self._program = _LawProgram(())

    @property
    def laws(self): return tuple(self._laws)

    def remember(self, model, X, y, *, max_error):
        if not super().remember(model, X, y, max_error=max_error): return False
        allowed = {_key(n) for n in self.nodes} | {_key(i) for i in range(len(self.columns))}
        nodes = [check_node(n, len(self.columns)) for n in model.nodes]
        incoming = _direction(nodes, model.weights)
        result = []; seen = set()
        for law in [incoming] + self._laws:
            keep = [(n,w) for n,w in law if _key(n) in allowed]
            canonical = _direction([n for n,w in keep], [w for n,w in keep])
            if not canonical: continue
            key = tuple((_key(n),w.hex()) for n,w in canonical)
            if key not in seen:
                result.append(canonical); seen.add(key)
        self._laws = result[:self.law_capacity]
        self._program = _LawProgram(self._laws)
        return True

    def save(self, path):
        Path(path).write_text(json.dumps(dict(version=2, columns=self.columns,
            capacity=self.capacity, law_capacity=self.law_capacity,
            nodes=self.nodes, laws=self.laws), allow_nan=False))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data['version'] != 2: raise ValueError('format')
        obj = cls(data['columns'], data['capacity'], data['law_capacity'])
        if len(data['nodes']) > obj.capacity or len(data['laws']) > obj.law_capacity:
            raise ValueError('capacity')
        obj._nodes = [check_node(n, len(obj.columns)) for n in data['nodes']]
        keys = {_key(n) for n in obj.nodes}
        if len(keys) != len(obj.nodes) or any(not isinstance(n,tuple) or cost(n)>40 for n in obj.nodes):
            raise ValueError('operands')
        allowed = keys | {_key(i) for i in range(len(obj.columns))}
        seen = set()
        for law in data['laws']:
            if not law or len(law)>len(allowed): raise ValueError('law length')
            ns = [check_node(n,len(obj.columns)) for n,w in law]
            ws = np.asarray([w for n,w in law],float)
            if not np.isfinite(ws).all() or any(_key(n) not in allowed for n in ns): raise ValueError('law')
            v = _direction(ns,ws)
            key = tuple((_key(n),w.hex()) for n,w in v)
            if not v or key in seen: raise ValueError('duplicate or empty law')
            obj._laws.append(v); seen.add(key)
        obj._program = _LawProgram(obj._laws)
        return obj

    def propose_law(self, X,y,V,v,*,seed=431,expand=False):
        return propose_law(self,X,y,V,v,seed=seed,expand=expand)


class _LawProgram:
    """Compile a shared expression DAG once at admission, not once per query."""
    def __init__(self, laws):
        self.ops=[]; self.laws=[]; memo={}
        def emit(n):
            k=_key(n)
            if k in memo: return memo[k]
            if type(n) is int: ins=('input',n)
            elif type(n) is float: ins=('literal',n)
            else: ins=(OPS[n[0]],*(emit(t) for t in n[1:]))
            i=len(self.ops); self.ops.append(ins); memo[k]=i
            return i
        for law in laws:
            self.laws.append((tuple(emit(n) for n,w in law),np.array([w for n,w in law]),law))
        self.ops=tuple(self.ops); self.laws=tuple(self.laws)

    def evaluate(self,x,n):
        values=[]
        with np.errstate(all='ignore'):
            for op,*args in self.ops:
                if op=='input': z=x[:,args[0]]
                elif op=='literal': z=args[0]
                else: z=op(*(values[i] for i in args))
                values.append(z)
            valid={}; columns=[]; laws=[]; used=set()
            for ids,w,law in self.laws:
                for i in ids:
                    if i not in valid:
                        z=values[i]; valid[i]=bool(np.isfinite(z).all() and np.max(np.abs(z))<1e15)
                if not all(valid[i] for i in ids): continue
                p=np.zeros(len(x))
                for i,c in zip(ids,w): p+=c*values[i]
                if not np.isfinite(p).all() or p[:n].std()<=1e-12: continue
                columns.append(p); laws.append(law); used.update(ids)
        A=np.column_stack(columns) if columns else np.empty((len(x),0))
        return A[:n],A[n:],laws,len(used)


def _design(space, X, V):
    return space._program.evaluate(np.vstack((X,V)),len(X))


def _select(B,A,y,folds):
    if A.shape[1]==0: return 0,np.empty((0,len(PENALTIES)))
    loss=_moment_cv(B,A,y,folds)
    energy=float(np.sum((y-y.mean())**2))
    if not np.isfinite(loss).all() or np.min(loss)<=1e-12*max(energy,1e-30):
        loss=[]
        for hold in folds:
            tr=np.ones(len(y),bool); tr[hold]=False
            p,*_=_path(B[tr],A[tr],y[tr],B[hold],A[hold])
            loss.append(np.sum((p-y[hold,None])**2,axis=0))
        loss=np.asarray(loss)
    improvement=loss[:,[0]]-loss
    merit=improvement.sum(0)+np.minimum(0,improvement.min(0))
    merit[(improvement>0).sum(0)<2]=-np.inf; merit[0]=0.
    j=int(np.argmax(merit))
    return (j if merit[j]>.002*energy else 0),loss


def _merit(loss,j):
    if not loss.size or j==0: return 0.
    gain=loss[:,0]-loss[:,j]
    return float(gain.sum()+min(0.,gain.min()))


def propose_law(space,X,y,V,v,*,seed=431,expand=False):
    """Select a target ridge scale in the compact law span, or raw anchor.

    Optional expansion compares against SECA.8 operand innovation using the
    same internal folds. The external labels only score the final prediction.
    """
    s=Search(X,y,V,v); X=s.X[:s.n]; V=s.X[s.n:]; y=s.y; v=s.v
    if s.d!=len(space.columns): raise ValueError('schema')
    A,AV,laws,operands=space._program.evaluate(s.X,s.n)
    folds=np.array_split(np.random.default_rng(seed).permutation(len(y)),3)
    j,loss=_select(X,A,y,folds); penalty=PENALTIES[j]
    if j==0:
        m=_fit(list(range(s.d)),X,y)
    else:
        reference,w,a,b=_path(X,A,y,V,AV,(penalty,))
        merged={_key(i):[i,float(w[i,0])] for i in range(s.d)}
        for law,weight in zip(laws,a[:,0]):
            for n,c in law:
                k=_key(n)
                if k not in merged: merged[k]=[n,0.]
                merged[k][1]+=float(weight*c)
        terms=list(merged.values())
        m=Model([n for n,w in terms],np.asarray([w for n,w in terms]),float(b[0]),np.inf)
    p=m.predict(V)
    if j and (not np.isfinite(p).all() or not np.allclose(p,reference[:,0],rtol=1e-9,atol=1e-9*s.scale)):
        j=0; penalty=PENALTIES[0]; m=_fit(list(range(s.d)),X,y); p=m.predict(V)
    m.validation=float(np.linalg.norm(p-v)/np.sqrt(len(v))/s.scale) if np.isfinite(p).all() else np.inf
    result=LawResult(m,'law' if j else 'raw',penalty,len(laws),operands,loss,s.d+(len(laws) if j else 0))
    if expand and space.nodes:
        other=propose_innovation(space,X,y,V,v,seed=seed)
        k=PENALTIES.index(other.penalty)
        if _merit(other.fold_sse,k)>_merit(loss,j)+.002*np.sum((y-y.mean())**2):
            return LawResult(other.model,'expanded',other.penalty,len(laws),other.history_columns,other.fold_sse,s.d+other.history_columns)
    return result
