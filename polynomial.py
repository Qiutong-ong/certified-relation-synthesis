"""Exact highest Chebyshev coefficient discrimination for degree <= n."""
from fractions import Fraction as F
from math import prod,comb
from itertools import combinations
from functools import lru_cache
from audit import need
EPS=F(49,100)
GRID={2: (-1000000, 0, 1000000), 3: (-1000000, -500000, 500000, 1000000), 4: (-1000000, -707107, 0, 707107, 1000000), 5: (-1000000, -809017, -309017, 309017, 809017, 1000000), 6: (-1000000, -866025, -500000, 0, 500000, 866025, 1000000), 7: (-1000000, -900969, -623490, -222521, 222521, 623490, 900969, 1000000), 8: (-1000000, -923880, -707107, -382683, 0, 382683, 707107, 923880, 1000000)}
@lru_cache(None)
def nodes(n):
    if type(n)!=int or not 2<=n<=8:raise ValueError('supported degrees 2..8')
    return tuple(F(v,10**6) for v in GRID[n])
@lru_cache(None)
def weights(n):
    return tuple(1/(2**(n-1)*prod(t-x for x in nodes(n) if x!=t)) for t in nodes(n))
def T(n,t):
    a,b=F(1),t
    for _ in range(n):a,b=b,2*t*b-a
    return a
def law(n,i,t):
    # None is T_n. All alternatives have zero degree-n coefficient.
    if i is None:return T(n,t)
    w=F(1,10) if n<=6 else F(1,20)
    return w*(T(n,t)-2**(n-1)*prod(t-x for j,x in enumerate(nodes(n)) if j!=i))
def shared(n,t):
    if not -1<=t<=1:raise ValueError('domain')
    j=min(range(n+1),key=lambda i:abs(nodes(n)[i]-t))
    vals=[law(n,i,t) for i in [None,*range(n+1)] if i!=j]
    need(max(vals)-min(vals)<=2*EPS)
    return (max(vals)+min(vals))/2,j
def defeat(n,k,policy,fixed=False):
    hist=[];lost=[0]*(n+1)
    for _ in range((n+1)*((2 if fixed else 1)*k+1)-1):
        t=F(policy(tuple(hist)));y,j=shared(n,t)
        lost[j]+=1;hist.append((t,y))
    i=lost.index(min(lost))
    if fixed:
        bad=[r for r,(t,y) in enumerate(hist) if abs(y-law(n,i,t))>EPS]
        for r in bad[k:]:
            t=hist[r][0];hist[r]=(t,law(n,i,t))
    else:
        for _ in range(k):
            t=F(policy(tuple(hist)));need(-1<=t<=1)
            hist.append((t,law(n,i,t)))
    for f in (None,i):need(sum(abs(y-law(n,f,t))>EPS for t,y in hist)<=k)
    return i,hist

def candidates(groups,k):
    # The worst case for a given number of deleted observations in a
    # group is attained on each contiguous block of retained values.
    V=[sorted(map(F,g)) for g in groups]
    n=len(V)-1
    W=weights(n)
    options=[]
    for w,g in zip(W,V):
        opts=[]
        for j in range(k+1):
            spans=set()
            for i in range(j+1):
                l=g[len(g)-1-j+i]-EPS;h=g[i]+EPS
                if l<=h:spans.add(tuple(sorted((w*l,w*h))))
            opts.append(sorted(spans))
        options.append(opts)
    out={}
    def visit(i,left,lo,hi,v):
        if i==len(V):
            for name,a,b in [('absent',max(lo,0),min(hi,0)),('positive',max(lo,1),hi),('negative',lo,min(hi,-1))]:
                if a<=b:
                    key=name,v
                    x,y=out.get(key,(a,b));out[key]=(min(x,a),max(y,b))
            return
        for j in ([left] if i==n else range(left+1)):
            for l,h in options[i][j]:visit(i+1,left-j,lo+l,hi+h,v+(j,))
    visit(0,k,F(0),F(0),())
    return out

def demands(parts,sizes):
    if not parts:raise ValueError('no feasible explanation')
    by={}
    for name,v in parts:
        if name not in by:by[name]=list(v)
        else:by[name]=list(map(max,by[name],v))
    return [max([0]+[x[i]+y[i]-s+1 for x,y in combinations(by.values(),2)]) for i,s in enumerate(sizes)]

def solve(n,k,read):
    if type(k)!=int or k not in range(4):raise ValueError('budget 0..3')
    X=nodes(n)
    groups=[[] for _ in X]
    trace=[]
    def ask(i):
        v=read(X[i])
        if type(v) not in (str,int,F):raise ValueError('exact input required')
        y=F(v);groups[i].append(y);trace.append([i,str(y)])
    for i in range(n+1):
        for _ in range(k+1):ask(i)
    for r in range(k+1):
        parts=candidates(groups,k)
        ds=demands(parts,list(map(len,groups)))
        if not any(ds):
            labels=set(f for f,v in parts);need(len(labels)==1)
            return dict(degree=n,faults=k,trace=trace,family=labels.pop(),
                        hull=[str(min(a for a,b in parts.values())),str(max(b for a,b in parts.values()))])
        if r==k:raise ArithmeticError('budget exceeded')
        ask(ds.index(max(ds)))
