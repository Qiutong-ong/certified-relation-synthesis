"""Persistent empirical relation space with fold-local conditional gain.

A source model contributes expressions, not labels, fitted sample matrices or
predicted target values. At a new task, independently fitted fold-local linear
states score candidate additions through residualized rank-one updates. Selected
expressions can be used as operands at the next step. All guarantees here are
empirical: external validation is not a proof of future generalization.
"""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from .synth import Model, OPS, Search, cost, solve, value
from .bank import check_node


def _key(t):
    # Distinguish input indices from numeric literals (0 != 0.0 in the DSL).
    if type(t) is int: return ('input', t)
    if type(t) is float: return ('literal', t.hex())
    return (t[0], *(_key(x) for x in t[1:]))


def _dedup(nodes):
    seen=set()
    for n in nodes:
        k=_key(n)
        if k not in seen:
            seen.add(k)
            yield n


class _Values:
    """Task-local structural DAG evaluation, no cross-task numeric cache."""
    def __init__(self, x):
        self.x=x; self.cache={}
    def get(self, n):
        k=_key(n)
        if k not in self.cache:
            if type(n) is int: z=self.x[:,n]
            elif type(n) is float: z=np.full(len(self.x),n)
            else:
                with np.errstate(all='ignore'):
                    z=OPS[n[0]](*(self.get(a) for a in n[1:]))
            self.cache[k]=z
        return self.cache[k]


def conditional_gain(B, A, y, folds, ridge=.01):
    """Paired out-of-fold SSE improvement for adding each candidate column.

    B, A have sample rows and a common set of features. The intercept is
    unpenalized. Fold-local centering and scale are used. The Schur complement
    residualizes all candidates against B with one factorization per fold.
    Candidate generation/selection is adaptive; these are CV scores, not CIs.
    """
    y=np.asarray(y,float); B=np.asarray(B,float); A=np.asarray(A,float)
    if B.ndim!=2 or A.ndim!=2 or y.shape!=(len(B),) or len(A)!=len(B):
        raise ValueError('shape')
    gains=[]
    for hold in folds:
        tr=np.ones(len(y),bool); tr[hold]=False
        b=B[tr]; bv=B[hold]; a=A[tr]; av=A[hold]
        ym=y[tr].mean(); yy=y[tr]-ym
        bm=b.mean(0); bs=np.maximum(b.std(0),1e-12)
        b=(b-bm)/bs; bv=(bv-bm)/bs
        am=a.mean(0); sd=a.std(0); ok=sd>1e-12
        sd=np.where(ok,sd,1.)
        a=(a-am)/sd; av=(av-am)/sd
        lam=ridge*len(yy)
        if b.shape[1]:
            # Both the target and all candidate regressions share this solve.
            gram=b.T@b+lam*np.eye(b.shape[1])
            sol=np.linalg.solve(gram,b.T@np.column_stack((yy,a)))
            w=sol[:,0]; h=sol[:,1:]
            r=yy-b@w; rv=y[hold]-ym-bv@w
            z=a-b@h; zv=av-bv@h
        else:
            r=yy; rv=y[hold]-ym; z=a; zv=av
        # Schur complement of the ridge objective, not squared norm of z.
        den=np.sum(a*z,axis=0)+lam
        slope=(a.T@r)/np.maximum(den,lam)
        delta=zv*slope
        g=2*(rv@delta)-np.sum(delta*delta,axis=0)
        gains.append(np.where(ok&np.isfinite(g),g,-np.inf))
    return np.stack(gains)


class _FoldState:
    """Rank-one Schur state of the ridge objective, including held-out effects.

    Every column is standardized on this fold's fit rows. A newly generated
    column is replayed through the previously accepted pivots, while existing
    columns are updated in place. No held-out labels enter coefficient fitting.
    """
    def __init__(self, y, hold, ridge=.01):
        self.hold=np.asarray(hold); self.train=np.ones(len(y),bool); self.train[self.hold]=False
        self.y=y[self.train]-y[self.train].mean(); self.rv=y[self.hold]-y[self.train].mean()
        self.lam=ridge*len(self.y); self.pivots=[]
        self.raw=np.empty((len(self.y),0)); self.z=self.raw.copy()
        self.v=np.empty((len(hold),0)); self.den=np.empty(0); self.dot=np.empty(0); self.ok=np.empty(0,bool)
    def add(self, A):
        a=A[self.train]; av=A[self.hold]; mean=a.mean(0); sd=a.std(0); ok=sd>1e-12; sd=np.where(ok,sd,1.)
        a=(a-mean)/sd; av=(av-mean)/sd
        z=a.copy(); den=np.sum(a*a,axis=0)+self.lam; dot=a.T@self.y
        for q,v,d,t in self.pivots:
            cross=a.T@q; alpha=cross/d
            z-=q[:,None]*alpha; av-=v[:,None]*alpha; den-=cross*alpha; dot-=cross*t/d
        self.raw=np.column_stack((self.raw,a)); self.z=np.column_stack((self.z,z)); self.v=np.column_stack((self.v,av))
        self.den=np.r_[self.den,den]; self.dot=np.r_[self.dot,dot]; self.ok=np.r_[self.ok,ok]
    def scores(self):
        slope=self.dot/np.maximum(self.den,self.lam)
        # Do not materialize the held-out delta for every candidate.
        g=2*slope*(self.rv@self.v)-slope*slope*np.einsum('ij,ij->j',self.v,self.v)
        return np.where(self.ok&np.isfinite(g),g,-np.inf)
    def accept(self, j):
        q=self.z[:,j].copy(); v=self.v[:,j].copy(); d=max(self.den[j],self.lam); t=self.dot[j]
        self.pivots.append((q,v,d,t)); cross=self.raw.T@q; alpha=cross/d
        self.z-=q[:,None]*alpha; self.v-=v[:,None]*alpha
        self.den-=cross*alpha; self.dot-=cross*t/d; self.rv-=v*t/d
        self.ok[j]=False


def _fit(nodes, x, y, ridge=.01):
    if not nodes: return Model([],np.empty(0),float(y.mean()),np.inf)
    m=x.mean(0); sd=x.std(0); sd=np.maximum(sd,1e-12)
    a=(x-m)/sd; w=np.linalg.solve(a.T@a+ridge*len(y)*np.eye(len(nodes)),a.T@(y-y.mean()))/sd
    return Model(list(nodes),w,float(y.mean()-w@m),np.inf)


@dataclass
class TransferResult:
    model: Model
    route: str
    proposed: Model
    selected: tuple
    inherited: int
    generated: int
    candidate_evaluations: int


def _assessment_error(y, p, *, squared=False):
    """Reject unrepresentable assessment statistics instead of admitting NaN.

    Keep ordinary-scale evaluation unchanged. Admission is deliberately
    fail-closed when the existing floating-point evaluation cannot score it.
    """
    with np.errstate(all='ignore'):
        scale=float(np.std(y))
        if not np.isfinite(scale) or scale<=1e-15 or not np.isfinite(p).all():
            return np.inf
        residual=p-y
        error=(np.sqrt(np.mean(residual**2)) if squared else np.linalg.norm(residual)/np.sqrt(len(y)))/scale
    return float(error) if np.isfinite(error) else np.inf


class RelationSpace:
    """Schema-bound bounded store. History can supply operands, not privileges.

    Callers must ensure independent source/target data and matching semantics.
    `remember` is explicitly opt-in and uses a separate assessment split.
    `learn` leaves history unchanged and can fall back to the existing solver.
    """
    def __init__(self, columns, capacity=48):
        self.columns=tuple(columns)
        if not 1<=len(self.columns)<=32 or len(set(self.columns))!=len(self.columns) or not all(isinstance(c,str) and c for c in self.columns):
            raise ValueError('schema')
        if type(capacity) is not int or not 1<=capacity<=128: raise ValueError('capacity')
        self.capacity=capacity; self._nodes=[]
    @property
    def nodes(self): return tuple(self._nodes)
    def remember(self, model, X, y, *, max_error):
        """Store bounded operands only if the source model passes assessment.

        max_error is assessment RMSE / assessment target SD. Assessment rows
        must be supplied separately by caller. No guarantee for other tasks.
        """
        X=np.asarray(X,float); y=np.asarray(y,float)
        if X.ndim!=2 or X.shape[1]!=len(self.columns) or y.shape!=(len(X),) or len(y)<3 or not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isfinite(max_error) or max_error<0:
            raise ValueError('assessment')
        nodes=[check_node(n,len(self.columns)) for n in model.nodes]
        weights=np.asarray(model.weights,float)
        if weights.shape!=(len(nodes),) or not np.isfinite(weights).all() or np.ndim(model.bias)!=0 or not np.isfinite(model.bias): raise ValueError('model')
        p=Model(nodes,weights,model.bias,0.).predict(X)
        if _assessment_error(y,p)>max_error: return False
        new=[n for n in nodes if isinstance(n,tuple) and cost(n)<=40]
        self._nodes=list(_dedup(new+self._nodes))[:self.capacity]
        return True
    def save(self,path):
        Path(path).write_text(json.dumps({'version':1,'columns':self.columns,'capacity':self.capacity,'nodes':self._nodes},allow_nan=False))
    @classmethod
    def load(cls,path):
        data=json.loads(Path(path).read_text()); obj=cls(data['columns'],data['capacity'])
        if data['version']!=1 or len(data['nodes'])>obj.capacity: raise ValueError('format')
        obj._nodes=list(_dedup(check_node(n,len(obj.columns)) for n in data['nodes']))
        if any(not isinstance(n,tuple) or cost(n)>40 for n in obj._nodes): raise ValueError('operand')
        return obj
    def propose(self,X,y,V,v,*,steps=8,expand=True,seed=431):
        """Learn a single path on training labels, choose length internally.

        Validation labels are used only to score the one exported proposal.
        """
        s=Search(X,y,V,v); X=s.X[:s.n]; y=s.y; V=s.X[s.n:]; v=s.v
        if s.d!=len(self.columns) or type(steps) is not int or not 1<=steps<=16: raise ValueError('schema/steps')
        # Fixed deterministic split, independent of labels. For grouped/time
        # data callers should use a task-specific outer assessment protocol.
        folds=np.array_split(np.random.default_rng(seed).permutation(s.n),3)
        if min(map(len,folds))<2: raise ValueError('fold size')
        pool=list(_dedup(list(range(s.d))+self._nodes))
        history={_key(n) for n in self._nodes}; selected=[]; inherited=generated=count=0
        cache=_Values(X); B=np.empty((len(X),0)); chosen=set(); generated_keys=set()
        states=[_FoldState(y,h) for h in folds]; nodes=[]; cols=[]; keys=[]; penalties=[]; known=set()
        def admit(batch):
            block=[]
            for n in batch:
                k=_key(n)
                if k in known or len(nodes)>=self.capacity+s.d+96: continue
                known.add(k); z=cache.get(n)
                if np.isfinite(z).all() and np.max(np.abs(z))<1e15 and z.std()>1e-12:
                    nodes.append(n); cols.append(z); keys.append(k); block.append(z)
                    penalties.append(1. if k in history else 1.+.015*cost(n))
            if block:
                A=np.column_stack(block)
                for state in states: state.add(A)
        admit(pool)
        threshold=.002*np.sum((y-y.mean())**2)
        for _ in range(min(steps,max(1,s.n//8))):
            if len(nodes)<=len(chosen): break
            count+=len(nodes)-len(chosen)
            g=np.stack([state.scores() for state in states]); merit=np.sum(g,axis=0)+np.minimum(0,np.min(g,axis=0))
            merit[np.sum(g>0,axis=0)<2]=-np.inf; merit=merit/np.asarray(penalties)
            j=int(np.argmax(merit))
            if merit[j]<=threshold: break
            n=nodes[j]; k=keys[j]; chosen.add(k); selected.append(n); B=np.column_stack((B,cols[j]))
            inherited+=int(k in history); generated+=int(k in generated_keys)
            for state in states: state.accept(j)
            if expand:
                z=cols[j]; axis=('/',('-',n,float(z.mean())),float(z.std()))
                new=[('^',axis,2.0),('abs',axis),('sin',axis)]
                for other in selected[:-1][-3:]:
                    t=cache.get(other); a=('/',('-',other,float(t.mean())),float(t.std()))
                    new.append(('*',axis,a))
                new=[a for a in new if cost(a)<=40]
                generated_keys.update(_key(a) for a in new if _key(a) not in history)
                admit(new)
        m=_fit(selected,B,y)
        p=m.predict(V); m.validation=float(np.linalg.norm(p-v)/np.sqrt(len(v))/s.scale) if np.isfinite(p).all() else np.inf
        return TransferResult(m,'proposal',m,tuple(selected),inherited,generated,count)
    def propose_innovation(self,X,y,V,v,*,seed=431,moments=True):
        """Experimental joint spectral migration with a raw-feature anchor."""
        from .innovation import propose_innovation
        return propose_innovation(self,X,y,V,v,seed=seed,moments=moments)
    def learn(self,X,y,V,v,*,max_validation=None,steps=8,expand=True,seed=431,mode='stable'):
        """Use a caller-set validation target or compare against cold solver.

        Without a target the cold solver always runs; with a target, a warm
        proposal meeting it can skip search. This is a validation service-level
        objective, not a guarantee of cold-solver parity or future accuracy.
        """
        if max_validation is not None and (not np.isfinite(max_validation) or max_validation<0): raise ValueError('threshold')
        r=self.propose(X,y,V,v,steps=steps,expand=expand,seed=seed)
        if max_validation is not None and r.proposed.validation<=max_validation:
            r.route='warm'; return r
        cold=solve(X,y,V,v,mode=mode)
        if cold.validation<=r.proposed.validation:
            r.model=cold; r.route='cold'
        else: r.route='compared'
        return r
