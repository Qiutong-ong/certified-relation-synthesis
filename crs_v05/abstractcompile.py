"""SECA.15: certified structural port orbits and row-local replay.

Port symmetries are exact identities of the commutative expression tree,
not empirical claims about target data. Numeric values are task-local and
only row-wise operations are shared; fold statistics and labels are local.
"""
from itertools import permutations, product, combinations_with_replacement
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from .continual import _key, _dedup
from .synth import cost, value
from .lawspace import _LawProgram


def _rename(t, p):
    if isinstance(t, tuple):
        if t[0] == 'port': return ('port', p[t[1]])
        return (t[0], *(_rename(a,p) for a in t[1:]))
    return t


@lru_cache(maxsize=256)
def _symmetries(key, arity):
    # The typed key preserves literals versus indices. Templates contain ports
    # rather than raw indices; recover the literal representation exactly.
    def decode(k):
        if k[0]=='literal': return float.fromhex(k[1])
        if k[0]=='input': return k[1]
        return (k[0], *(decode(a) for a in k[1:]))
    t=decode(key)
    from .abstractspace import _comm_key
    k=_comm_key(t)
    return tuple(p for p in permutations(range(arity)) if _comm_key(_rename(t,p))==k)


def port_symmetries(template, arity):
    if type(arity) is not int or not 1<=arity<=3: raise ValueError('arity')
    return _symmetries(_key(template),arity)



def _signed_key(t):
    """Conservative sign normal form, valid in real arithmetic.

    No associativity, cancellation, power, division or domain-changing rewrite.
    Unsupported subtrees remain opaque (including their input ordering).
    """
    if not isinstance(t,tuple): return 1,_key(t)
    op=t[0]
    if op in ('+','-'):
        a,k=_signed_key(t[1]); b,j=_signed_key(t[2]); b*=1 if op=='+' else -1
        direct=tuple(sorted(((a,k),(b,j)),key=repr)); reverse=tuple(sorted(((-a,k),(-b,j)),key=repr))
        return (1,('@sum',direct)) if repr(direct)<=repr(reverse) else (-1,('@sum',reverse))
    if op=='*':
        a,k=_signed_key(t[1]); b,j=_signed_key(t[2]); return a*b,('@product',*sorted((k,j),key=repr))
    if op in ('sin','cos','abs'):
        a,k=_signed_key(t[1]); return (a if op=='sin' else 1),('@'+op,k)
    return 1,_key(t)


@lru_cache(maxsize=256)
def _signed_properties(key,arity):
    def decode(k):
        if k[0]=='literal': return float.fromhex(k[1])
        if k[0]=='input': return k[1]
        return (k[0],*(decode(a) for a in k[1:]))
    t=decode(key); sign,k=_signed_key(t); out=[]
    for p in permutations(range(arity)):
        q,j=_signed_key(_rename(t,p))
        if k==j: out.append((p,sign*q))
    return tuple(out)


def port_properties(template,arity):
    """Proved signed permutation identities (permutation, +1 or -1)."""
    if type(arity) is not int or not 1<=arity<=3: raise ValueError('arity')
    return _signed_properties(_key(template),arity)

def orbit_count(m, group):
    """Burnside's lemma, including repeated bindings (diagonal orbits)."""
    def cycles(p):
        seen=set(); n=0
        for i in range(len(p)):
            if i in seen: continue
            n+=1
            while i not in seen:
                seen.add(i); i=p[i]
        return n
    return sum(m**cycles(p) for p in group)//len(group)


def orbit_bindings(m, group):
    """Lexicographically first representatives; identical order to dedup."""
    arity=len(group[0]); identity=tuple(range(arity))
    if len(group)==1:
        yield from product(range(m),repeat=arity); return
    if len(group)==(2 if arity==2 else 6 if arity==3 else 1):
        yield from combinations_with_replacement(range(m),arity); return
    # For 3 ports the partial group can only be a swap or a 3-cycle.
    if len(group)==2:
        p=next(q for q in group if q!=identity); i,j=[k for k in range(arity) if p[k]!=k]
        # Generate representatives directly; keep lexicographic order.
        def recurse(prefix):
            k=len(prefix)
            if k==arity:
                yield prefix; return
            for a in range(prefix[i] if k==j else 0,m):
                yield from recurse(prefix+(a,))
        yield from recurse(()); return
    for b in product(range(m),repeat=arity):
        if all(b<=tuple(b[i] for i in p) for p in group): yield b


@dataclass(frozen=True)
class BindingStats:
    raw_bindings: int
    orbit_bindings: int
    evaluated_templates: int
    skipped_templates: int
    signed_replays: int = 0
    aliases: tuple = ()


def compiled_candidates(library,space,*,budget=1024,composite=True,legacy_budget=False):
    from .abstractspace import _comm_key, instantiate
    if type(budget) is not int or not 1<=budget<=8192: raise ValueError('budget')
    pool=list(range(len(space.columns)))
    if composite: pool+=list(space.nodes)
    pool=list(_dedup(n for n in pool if cost(n)<=14)); seen={_comm_key(n) for n in space.nodes}; out=[]
    charged=raw=orbits=used=skipped=0; aliases=[]
    for t in library.templates:
        group=port_symmetries(t.template,t.arity); full=len(pool)**t.arity; count=orbit_count(len(pool),group)
        debit=full if legacy_budget else count
        if charged+debit>budget:
            skipped+=1; continue
        charged+=debit; raw+=full; orbits+=count; used+=1
        signed=port_properties(t.template,t.arity); reuse=len(signed)>len(group); representatives={}
        for bind in orbit_bindings(len(pool),group):
            n=instantiate(t.template,tuple(pool[i] for i in bind)); k=_comm_key(n)
            if k not in seen and cost(n)<=40:
                seen.add(k)
                if reuse:
                    canonical,sign=min((tuple(bind[i] for i in p),q) for p,q in signed)
                    if canonical in representatives:
                        i,old_sign=representatives[canonical]; aliases.append((len(out),i,sign*old_sign))
                    else: representatives[canonical]=(len(out),sign)
                out.append(n)
    return tuple(out),BindingStats(raw,orbits,used,skipped,len(aliases),tuple(aliases))


def history_matrix(nodes,X,V,*,max_bytes=32*1024*1024,aliases=()):
    """Compile a typed expression DAG once and evaluate all rows independently.

    Budget covers a conservative upper bound for live arrays plus output.
    No fitting, pruning, scaling, or domain checks across folds here.
    """
    if not nodes: return None
    alias={i:(j,s) for i,j,s in aliases}
    representatives=[i for i in range(len(nodes)) if i not in alias]
    program=_LawProgram([((nodes[i],1.),) for i in representatives]); n=len(X)+len(V)
    if 8*n*(len(program.ops)+len(nodes))>max_bytes: return None
    z=np.vstack((X,V)); vals=[]
    with np.errstate(all='ignore'):
        for op,*args in program.ops:
            if op=='input': a=z[:,args[0]]
            elif op=='literal': a=np.full(n,args[0])
            else: a=op(*(vals[i] for i in args))
            vals.append(a)
    if not alias: return np.column_stack([vals[ids[0]] for ids,_,_ in program.laws])
    result=np.empty((n,len(nodes)))
    for i,(ids,_,_) in zip(representatives,program.laws): result[:,i]=vals[ids[0]]
    for i,(j,s) in alias.items():
        a=result[:,j]
        # Do not infer IEEE signed-zero or invalid-value behavior from a real
        # identity. Replay original expression if any such row is present.
        if np.isfinite(a).all() and np.all(a!=0.): result[:,i]=s*a
        else:
            with np.errstate(all='ignore'): result[:,i]=value(nodes[i],z)
    return result
