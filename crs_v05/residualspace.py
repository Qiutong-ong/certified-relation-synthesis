"""SECA.10: fold-local residual directions in a compiled law coefficient space.

A source law constrains coefficient ratios. A target can add a single direction
orthogonal to those ratios without fitting all independent operand slopes.
All direction construction and regularization use fit-fold labels only.
"""
from dataclasses import dataclass
import numpy as np
from .lawspace import LawSpace, _LawProgram, _merit
from .continual import _key, _fit
from .innovation import _path, PENALTIES
from .synth import Search, Model


@dataclass
class ResidualLawResult:
    model: Model
    route: str
    penalty: float
    laws: int
    operands: int
    fitted_dimension: int
    fold_sse: np.ndarray
    residual_fold_sse: np.ndarray


class _CoefficientProgram:
    """One compiled DAG, operand matrix and sparse-to-dense coefficient map.

    No observations are retained. Invalid operands disable only dependent laws.
    """
    def __init__(self, space, *, compile_dag=True):
        self.nodes = tuple(range(len(space.columns))) + space.nodes
        keys = {_key(n): i for i,n in enumerate(self.nodes)}
        self.C = np.zeros((len(self.nodes), len(space.laws)))
        for j,law in enumerate(space.laws):
            for n,w in law:
                self.C[keys[_key(n)],j] += w
        if compile_dag: self.compile()

    def compile(self):
        self.program = _LawProgram([((n,1.),) for n in self.nodes])
        self.ids = [ids[0] for ids,_,_ in self.program.laws]

    def evaluate(self,x,n):
        vals=[]
        with np.errstate(all='ignore'):
            for op,*args in self.program.ops:
                if op=='input': z=x[:,args[0]]
                elif op=='literal': z=args[0]
                else: z=op(*(vals[i] for i in args))
                vals.append(z)
            A=np.column_stack([vals[i] for i in self.ids])
            ok=np.isfinite(A).all(0)&(np.max(np.abs(A),axis=0)<1e15)
            law_ok=~np.any((self.C!=0)&~ok[:,None],axis=0)
            C=self.C[ok][:,law_ok]
            A=A[:,ok]
            L=A@C
            good=np.isfinite(L).all(0)&(L[:n].std(0)>1e-12)
        return A, L[:,good], C[:,good], [v for v,k in zip(self.nodes,ok) if k]


def _direction(A,C,r):
    """Projected steepest residual direction in standardized coefficient space.

    Remove historical span and constant columns; no operand Gram factorization.
    Output weights are in the original (unstandardized) operand coordinates.
    """
    scale=A.std(0); ok=scale>1e-12
    safe=np.where(ok,scale,1.)
    Z=(A-A.mean(0))/safe
    g=Z.T@(r-r.mean()); g[~ok]=0.
    D=C*scale[:,None]
    if D.shape[1]:
        U,s,_=np.linalg.svd(D,full_matrices=False)
        rank=s>max(s[0]*1e-12,1e-15)
        U=U[:,rank]; g-=U@(U.T@g)
    norm=np.linalg.norm(g)
    if not np.isfinite(norm) or norm<=1e-12*max(1.,np.linalg.norm(r)):
        return np.zeros(A.shape[1])
    return g/(norm*safe)


def _fit_path(B,A,L,C,y,BV,AV,LV):
    base,w,a,b=_path(B,L,y,BV,LV)
    # Reference penalty fixed before CV, not tuned on held-out labels.
    j=3
    residual=y-(B@w[:,j]+L@a[:,j]+b[j])
    q=_direction(A,C,residual)
    if not np.any(q): return base,base,q
    z=A@q; zv=AV@q
    if z.std()<=1e-12 or not np.isfinite(z).all() or not np.isfinite(zv).all():
        return base,base,np.zeros_like(q)
    aug,*_=_path(B,np.column_stack((L,z)),y,BV,np.column_stack((LV,zv)))
    return base,aug,q


def _choose(loss,energy):
    gain=loss[:,[0]]-loss
    merit=gain.sum(0)+np.minimum(0,gain.min(0))
    merit[(gain>0).sum(0)<2]=-np.inf; merit[0]=0.
    i=int(np.argmax(merit))
    return i if merit[i]>.002*energy else 0


class ResidualLawSpace(LawSpace):
    """Opt-in SECA.10 learner; serialized law state remains v2 compatible."""
    def _compiled(self):
        # LawSpace replaces its program on every accepted update/load.
        if getattr(self,'_compiled_source',None) is not self._program:
            self._coefficient_program=_CoefficientProgram(self)
            self._compiled_source=self._program
        return self._coefficient_program

    def remember(self,*args,**kwargs):
        ok=super().remember(*args,**kwargs)
        if ok: self._compiled()
        return ok

    def propose_residual(self,X,y,V,v,*,seed=431):
        s=Search(X,y,V,v); X=s.X[:s.n]; V=s.X[s.n:]; y=s.y; v=s.v
        if s.d!=len(self.columns): raise ValueError('schema')
        A,L,C,nodes=self._compiled().evaluate(s.X,s.n)
        a,av=A[:s.n],A[s.n:]; l,lv=L[:s.n],L[s.n:]
        # No history: raw ridge, as in SECA.9.
        loss=[]; extra=[]
        if L.shape[1] or any(type(n) is tuple for n in nodes):
            folds=np.array_split(np.random.default_rng(seed).permutation(s.n),3)
            for h in folds:
                tr=np.ones(s.n,bool); tr[h]=False
                p,q,_=_fit_path(X[tr],a[tr],l[tr],C,y[tr],X[h],a[h],l[h])
                loss.append(np.sum((p-y[h,None])**2,axis=0))
                extra.append(np.sum((q-y[h,None])**2,axis=0))
        loss=np.asarray(loss); extra=np.asarray(extra)
        energy=float(np.sum((y-y.mean())**2))
        j=_choose(loss,energy) if loss.size else 0
        k=_choose(extra,energy) if extra.size else 0
        use_extra=k>0 and _merit(extra,k)>_merit(loss,j)+.002*energy
        if use_extra: j=k
        route='raw'; penalty=PENALTIES[j]; dimension=s.d
        if not j:
            m=_fit(list(range(s.d)),X,y)
        else:
            lc=C; design=l; valid=lv
            if use_extra:
                _,_,q=_fit_path(X,a,l,C,y,V,av,lv)
                if np.any(q):
                    lc=np.column_stack((C,q)); design=np.column_stack((l,a@q)); valid=np.column_stack((lv,av@q))
                    route='residual'
                else: use_extra=False; j=_choose(loss,energy); penalty=PENALTIES[j]
            if j:
                ref,w,z,b=_path(X,design,y,V,valid,(penalty,))
                coef=lc@z[:,0]
                merged={_key(i):[i,float(w[i,0])] for i in range(s.d)}
                for n,c in zip(nodes,coef):
                    if c==0.: continue
                    key=_key(n)
                    if key not in merged: merged[key]=[n,0.]
                    merged[key][1]+=float(c)
                terms=list(merged.values()); m=Model([n for n,_ in terms],np.asarray([c for _,c in terms]),float(b[0]),np.inf)
                p=m.predict(V)
                if np.isfinite(p).all() and np.allclose(p,ref[:,0],rtol=1e-9,atol=1e-9*s.scale):
                    route='residual' if use_extra else 'law'; dimension+=design.shape[1]
                else: j=0
            if not j:
                route='raw'; penalty=PENALTIES[0]; m=_fit(list(range(s.d)),X,y)
        p=m.predict(V); m.validation=float(np.linalg.norm(p-v)/np.sqrt(len(v))/s.scale) if np.isfinite(p).all() else np.inf
        return ResidualLawResult(m,route,penalty,L.shape[1],len(nodes),dimension,loss,extra)
