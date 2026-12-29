"""Exact interval-union DP for arbitrary separated bands of the highest coefficient."""
from fractions import Fraction as F
from policy59 import budget
from polynomial import EPS,weights,nodes

DEFAULT={'absent':(0,0),'negative':(None,-1),'positive':(1,None)}

def bands(spec,n):
    if not spec:raise ValueError('empty family set')
    ans={}
    for f,(l,h) in spec.items():
        if type(f)!=str or not f:raise ValueError('expected label')
        l=None if l is None else F(l)
        h=None if h is None else F(h)
        if l is not None and h is not None and l>h:raise ValueError('empty band')
        ans[f]=(l,h)
    width=2*EPS*sum(map(abs,weights(n)))
    ordered=sorted(ans.values(),key=lambda z:(z[0] is not None,z[0]))
    for (_,h),(l,_) in zip(ordered,ordered[1:]):
        if h is None or l is None or l-h<=width:raise ValueError('separation not certified')
    return ans

def union(spans):
    out=[]
    for l,h in sorted(set(spans)):
        if out and l<=out[-1][1]:
            if h>out[-1][1]:out[-1]=(out[-1][0],h)
        else:out.append((l,h))
    return out

def options(g,w,k):
    s=sorted(map(F,g));out={}
    for j in range(k+1):
        a=[]
        for left in range(j+1):
            l=s[len(s)-1-j+left]-EPS;h=s[left]+EPS
            if l<=h:a.append(tuple(sorted((w*l,w*h))))
        if a:out[j]=union(a)
    return out

def join(A,B,k):
    acc={}
    for i,x in A.items():
        for j,y in B.items():
            if i+j<=k:
                acc.setdefault(i+j,[]).extend((a+c,b+d) for a,b in x for c,d in y)
    return {i:union(v) for i,v in acc.items()}

def intersect(s,band):
    l,h=band
    for a,b in s:
        x=a if l is None else max(l,a)
        y=b if h is None else min(h,b)
        if x<=y:yield x,y

def state(groups,k,spec):
    n=len(groups)-1
    ops=[options(g,w,k) for g,w in zip(groups,weights(n))]
    unit={0:[(F(0),F(0))]}
    left=[unit]
    for a in ops:left.append(join(left[-1],a,k))
    feasible={f:list(intersect(left[-1].get(k,[]),v)) for f,v in spec.items()}
    feasible={f:v for f,v in feasible.items() if v}
    if not feasible:raise ValueError('no feasible label')
    if len(feasible)==1:return feasible,None
    # Only the largest deletion count and first position attaining it matter.
    # No band-by-band maximization is needed.
    right=unit;best=-1;pos=None
    for i in reversed(range(n+1)):
        rest=join(left[i],right,k)
        for j in sorted(ops[i],reverse=True):
            if j<best:break
            if k-j not in rest:continue
            z=join({j:ops[i][j]},{k-j:rest[k-j]},k)[k]
            if any(next(intersect(z,spec[f]),None) is not None for f in feasible):
                best=j;pos=i;break
        right=join(ops[i],right,k)
    if pos is None:raise ArithmeticError('no supported branch')
    return feasible,pos

def solve(n,k,read,spec=DEFAULT):
    budget(k);X=nodes(n);spec=bands(spec,n)
    groups=[[] for _ in X];trace=[]
    def ask(i):
        value=read(X[i])
        if type(value) not in (int,str,F):raise ValueError('expected exact rational')
        y=F(value);groups[i].append(y);trace.append([i,str(y)])
    for i in range(n+1):
        for _ in range(k+1):ask(i)
    for r in range(k+1):
        spans,i=state(groups,k,spec)
        if i is None:
            f=next(iter(spans))
            return dict(degree=n,faults=k,trace=trace,family=f,intervals=[[str(l),str(h)] for l,h in spans[f]])
        if r==k:raise ArithmeticError('violated budget')
        ask(i)
