"""SECA.14: evidence-backed structural abstraction and port rebinding.

Source models are assessed before contributing syntax. The template is the
least common ordered expression skeleton of two source terms, with shared
ports for recurring pairs of subtrees. Target bindings are hypotheses, not
identities asserting predictive accuracy. No source rows or labels are stored.
"""
from copy import copy
from dataclasses import dataclass
from itertools import combinations, product
import json
from pathlib import Path
import numpy as np
from .synth import Model, cost, value
from .bank import check_node, used
from .continual import _key, _dedup, _assessment_error
from .accuracyspace import AccuracyLawSpace, CONFIGS


def _port(n): return isinstance(n, tuple) and n[0]=='port'


def generalize(a,b):
    """Ordered anti-unification; repeated mismatches retain the same port.

    Identical literal constants remain fixed; differing constants are not
    generalized in this implementation. Input indices never become literals.
    """
    holes={}
    def visit(x,y):
        if type(x) is float or type(y) is float:
            if type(x) is float and type(y) is float and x.hex()==y.hex(): return x
            raise ValueError('constant mismatch')
        if isinstance(x,tuple) and isinstance(y,tuple) and x[0]==y[0]:
            return (x[0],*(visit(i,j) for i,j in zip(x[1:],y[1:],strict=True)))
        k=(_key(x),_key(y))
        if k not in holes: holes[k]=len(holes)
        return ('port',holes[k])
    try: t=visit(a,b)
    except ValueError: return None
    def count(n):
        return 0 if _port(n) or not isinstance(n,tuple) else 1+sum(count(i) for i in n[1:])
    return t if 1<=len(holes)<=3 and count(t)>=2 else None


def match(template,node):
    slots={}
    def visit(t,n):
        if _port(t):
            if not used(n): return False
            i=t[1]; k=_key(n)
            if i in slots: return _key(slots[i])==k
            slots[i]=n; return True
        if type(t) is float: return type(n) is float and t.hex()==n.hex()
        return isinstance(n,tuple) and t[0]==n[0] and len(t)==len(n) and all(visit(a,b) for a,b in zip(t[1:],n[1:]))
    return tuple(slots[i] for i in range(len(slots))) if visit(template,node) else None


def instantiate(template,binding):
    if _port(template): return binding[template[1]]
    if isinstance(template,tuple): return (template[0],*(instantiate(n,binding) for n in template[1:]))
    return template


def _comm_key(n):
    if not isinstance(n,tuple): return _key(n)
    children=tuple(_comm_key(a) for a in n[1:])
    if n[0] in ('+','*'): children=tuple(sorted(children,key=repr))
    return (n[0],*children)


def _arity(t):
    if _port(t): return t[1]+1
    return max((_arity(a) for a in t[1:]),default=0) if isinstance(t,tuple) else 0


@dataclass(frozen=True)
class Abstraction:
    template: tuple
    sources: tuple
    arity: int
    distinct_bindings: int


@dataclass
class AbstractResult:
    model: Model
    route: str
    baseline: object
    augmented: object | None
    candidates: int
    templates: int
    binding_stats: object | None = None


class AbstractRelationSpace:
    """Schema-independent source syntax, bounded and compiled on demand.

    Caller supplies distinct task IDs and independently assessed source models.
    No assertion of source independence is inferred from different IDs alone.
    Existing AccuracyLawSpace provides target-schema operands and the solver.
    """
    def __init__(self,source_capacity=16,terms_per_source=4,template_capacity=12):
        if not all(type(x) is int and 1<=x<=32 for x in (source_capacity,terms_per_source,template_capacity)):
            raise ValueError('capacity')
        self.source_capacity=source_capacity; self.terms_per_source=terms_per_source; self.template_capacity=template_capacity
        self._records={}; self._templates=None

    def remember(self,task,model,X,y,*,max_error):
        if not isinstance(task,str) or not task or task in self._records: raise ValueError('unique task ID required')
        X=np.asarray(X,float); y=np.asarray(y,float)
        if X.ndim!=2 or not 1<=X.shape[1]<=32 or y.shape!=(len(X),) or len(y)<3 or not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isfinite(max_error) or max_error<0: raise ValueError('assessment')
        nodes=[check_node(n,X.shape[1]) for n in model.nodes]; weights=np.asarray(model.weights,float)
        if weights.shape!=(len(nodes),) or not np.isfinite(weights).all() or np.ndim(model.bias)!=0 or not np.isfinite(model.bias): raise ValueError('model')
        p=Model(nodes,weights,model.bias,0.).predict(X)
        if _assessment_error(y,p,squared=True)>max_error: return False
        ranked=[]
        for n,w in zip(nodes,weights):
            if not isinstance(n,tuple) or not used(n) or cost(n)>40: continue
            with np.errstate(all='ignore'): z=value(n,X)
            strength=abs(w)*np.std(z)
            if np.isfinite(strength) and strength>1e-8*y.std(): ranked.append((strength,n))
        ranked.sort(key=lambda q:-q[0]); selected=tuple(_dedup(n for _,n in ranked))[:self.terms_per_source]
        if not selected: return False
        self._records[task]=(X.shape[1],selected)
        while len(self._records)>self.source_capacity: del self._records[next(iter(self._records))]
        self._templates=None; return True

    @property
    def templates(self):
        if self._templates is not None: return self._templates
        # Group identical typed expressions before anti-unification. A pair
        # is eligible iff its two instances can come from distinct task IDs.
        # Preserve both orientations: ordered anti-unification is asymmetric
        # in its repeated mismatch bookkeeping even when results often agree.
        terms=[(task,n) for task,(_,ns) in self._records.items() for n in ns]
        unique={}
        for task,n in terms:
            k=_key(n)
            if k not in unique: unique[k]=(n,set())
            unique[k][1].add(task)
        # Keep the exact orientations of the original occurrence stream.
        candidates={}
        if len(unique)==len(terms):
            # No redundancy: avoid the pair-cache overhead entirely.
            for (i,a),(j,b) in combinations(terms,2):
                if i!=j:
                    t=generalize(a,b)
                    if t is not None: candidates.setdefault(_key(t),t)
        else:
            keyed=[(task,_key(n),n) for task,n in terms]
            seen_pairs=set()
            for (i,ka,a),(j,kb,b) in combinations(keyed,2):
                if i==j or (ka,kb) in seen_pairs: continue
                seen_pairs.add((ka,kb))
                t=generalize(a,b)
                if t is not None: candidates.setdefault(_key(t),t)
        result=[]
        for t in candidates.values():
            sources=set(); bindings=set()
            for n,tasks in unique.values():
                bind=match(t,n)
                if bind is not None:
                    sources.update(tasks); bindings.add(tuple(_key(b) for b in bind))
            if len(sources)>=2:
                result.append(Abstraction(t,tuple(sorted(sources)),_arity(t),len(bindings)))
        # Prefer recurring and specific skeletons, not a universal single port.
        result.sort(key=lambda t:(-len(t.sources),-t.distinct_bindings,-cost(t.template),t.arity,repr(t.template)))
        self._templates=tuple(result[:self.template_capacity]); return self._templates

    def candidates(self,space,*,budget=1024,composite=True):
        if type(budget) is not int or not 1<=budget<=8192: raise ValueError('budget')
        pool=list(range(len(space.columns)))
        if composite: pool+=list(space.nodes)
        pool=list(_dedup(n for n in pool if cost(n)<=14)); seen={_comm_key(n) for n in space.nodes}; out=[]; tried=0; used_templates=0
        for t in self.templates:
            count=len(pool)**t.arity
            # Do not silently favor low-index columns by truncating a template.
            if tried+count>budget: continue
            tried+=count; used_templates+=1
            for bind in product(pool,repeat=t.arity):
                n=instantiate(t.template,bind); k=_comm_key(n)
                if k not in seen and cost(n)<=40:
                    seen.add(k); out.append(n)
        return tuple(out),used_templates

    def propose(self,space,X,y,V,v,*,seed=431,budget=1024,composite=True,reference=False,legacy_budget=False):
        if not isinstance(space,AccuracyLawSpace): raise TypeError('target AccuracyLawSpace required')
        stats=None; history=None; anchors=None; work=None
        if reference or type(space) is not AccuracyLawSpace:
            nodes,nt=self.candidates(space,budget=budget,composite=composite)
        else:
            from .abstractcompile import compiled_candidates,history_matrix
            nodes,stats=compiled_candidates(self,space,budget=budget,composite=composite,legacy_budget=legacy_budget)
            nt=stats.evaluated_templates
            if nodes:
                # Validate before compiling; avoid data-dependent fitting here.
                from .synth import Search
                s=Search(X,y,V,v)
                if s.d!=len(space.columns): raise ValueError('schema')
                offset=len(space.nodes); aliases=tuple((i+offset,j+offset,q) for i,j,q in stats.aliases)
                history=history_matrix(space.nodes+nodes,s.X[:s.n],s.X[s.n:],aliases=aliases)
                anchors={}
                # Retain fold state only when the row-local replay fits budget.
                if history is not None and 48*len(s.X)*(8*s.d+history.shape[1])<=64*1024*1024: work={}
        old=space.propose_accuracy(X,y,V,v,seed=seed,_history=None if history is None or not space.nodes else history[:,:len(space.nodes)],_anchors=anchors,_work=work)
        if not nodes or not old.fold_sse.size: return AbstractResult(old.model,'baseline',old,None,len(nodes),nt,stats)
        view=copy(space); view._nodes=list(space.nodes)+list(nodes)
        # Temporary target dictionary; never insert unverified bindings into memory.
        new=view.propose_accuracy(X,y,V,v,seed=seed,_history=history,_anchors=anchors,_work=work)
        oi=0 if old.route=='baseline' else 1+CONFIGS.index(old.config)
        ni=0 if new.route=='baseline' else 1+CONFIGS.index(new.config)
        gains=old.fold_sse[:,oi]-new.fold_sse[:,ni]
        y=np.asarray(y,float); energy=np.sum((y-y.mean())**2)
        accept=ni>0 and (gains>0).sum()>=3 and gains.sum()+.5*min(0.,gains.min())>.002*energy
        return AbstractResult(new.model if accept else old.model,'abstract' if accept else 'baseline',old,new,len(nodes),nt,stats)

    def propose_separable(self,space,X,y,V,v,**options):
        """Optional compiled solver for independently supported separable laws."""
        from .separablespace import propose_separable
        if not isinstance(space,AccuracyLawSpace): raise TypeError('target AccuracyLawSpace required')
        return propose_separable(self,space,X,y,V,v,**options)

    def propose_joint(self,space,X,y,V,v,**options):
        """Optional multi-relation conditional pivot solver (SECA.18)."""
        from .jointcompile import propose_joint
        if not isinstance(space,AccuracyLawSpace): raise TypeError('target AccuracyLawSpace required')
        return propose_joint(self,space,X,y,V,v,**options)

    def propose_compact_joint(self,space,X,y,V,v,**options):
        """Compact jointly regularized source-law solver for repeated tasks."""
        from .compactjoint import propose_compact_joint
        if not isinstance(space,AccuracyLawSpace): raise TypeError('target AccuracyLawSpace required')
        return propose_compact_joint(space,X,y,V,v,**options)

    def propose_atom_transfer(self,space,X,y,V,v,**options):
        """SECA.19: transfer source-independent nonlinear atom directions."""
        from .atomtransfer import propose_atom_transfer
        if not isinstance(space,AccuracyLawSpace): raise TypeError('target AccuracyLawSpace required')
        return propose_atom_transfer(space,X,y,V,v,**options)

    def propose_evidence_transfer(self,space,X,y,V,v,**options):
        """SECA.19: use independent target calibration labels to weight transfer."""
        from .evidencetransfer import propose_evidence_transfer
        if not isinstance(space,AccuracyLawSpace): raise TypeError('target AccuracyLawSpace required')
        return propose_evidence_transfer(space,X,y,V,v,**options)

    def save(self,path):
        Path(path).write_text(json.dumps(dict(version=1,source_capacity=self.source_capacity,terms_per_source=self.terms_per_source,template_capacity=self.template_capacity,records=self._records),allow_nan=False))

    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text()); obj=cls(d['source_capacity'],d['terms_per_source'],d['template_capacity'])
        if d['version']!=1 or len(d['records'])>obj.source_capacity: raise ValueError('format')
        for task,(width,ns) in d['records'].items():
            if not task or type(width) is not int or not 1<=width<=32 or not 1<=len(ns)<=obj.terms_per_source: raise ValueError('source')
            nodes=tuple(check_node(n,width) for n in ns)
            if any(not isinstance(n,tuple) or cost(n)>40 or not used(n) for n in nodes): raise ValueError('term')
            obj._records[task]=(width,nodes)
        return obj
