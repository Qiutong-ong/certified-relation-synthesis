"""Exact design and set-valued prediction. Abscissas are trusted."""
from fractions import Fraction as Q
from itertools import combinations,product
from math import prod
from functools import lru_cache
from policy59 import budget

@lru_cache(None)
def weights(xs,x):
    return tuple(prod(Q(x-z,t-z) for z in xs if z!=t) for t in xs)

def design(grid,n,k):
    """Minimize the worst half-width factor for a quadratic at grid points."""
    budget(k)
    grid=tuple(sorted(grid))
    if len(set(grid))!=len(grid) or not 3+2*k<=n<=len(grid):raise ValueError('insufficient distinct positions')
    b={s:tuple(sum(map(abs,weights(s,x))) for x in grid) for s in combinations(grid,3)}
    @lru_cache(None)
    def radius(core):
        return max(map(min,zip(*(b[t] for t in combinations(core,3)))))
    def cost(s):
        return max(radius(c) for c in combinations(s,n-2*k))
    return min((cost(s),s) for s in combinations(grid,n))

def envelope(data,grid,e,k):
    """Tight hull via all vertices of surviving strip intersections."""
    budget(k)
    if len(data)<3+k or len(set(data))!=len(data) or e<0:raise ValueError('invalid input')
    limits=[]
    for s in combinations(data,3):
        for signs in product((-1,1),repeat=3):
            v=[data[t]+i*e for t,i in zip(s,signs)]
            def at(t):return sum(a*b for a,b in zip(weights(s,t),v))
            if sum(abs(at(t)-y)>e for t,y in data.items())<=k:
                limits.append([at(x) for x in grid])
    if not limits:raise ValueError('inconsistent measurements')
    return [(min(a),max(a)) for a in zip(*limits)]

def cold(t):
    return -Q(4183,10**13)*t**3*(t-100) if t<0 else Q(0)

def pt_predict(data,y):
    """Calibrated quadratic with nominal subzero term, domain [-50,160]."""
    xs=tuple(data)
    if len(xs)!=3:raise ValueError('three calibration points required')
    def p(t):return sum(w*(data[x]-cold(x)) for w,x in zip(weights(xs,t),xs))
    a=(p(1)+p(-1)-2*p(0))/2
    b=(p(1)-p(-1))/2
    if min(b-100*a,b+320*a)<=0:raise ValueError('nonmonotone')
    return invert(lambda t:p(t)+cold(t),y)

def invert(fn,y):
    l,h=-50000000,160000000
    if not fn(Q(-50))<=y<=fn(Q(160)):raise ValueError('out of range')
    while h-l>1:
        m=(l+h)//2
        if fn(Q(m,10**6))<=y:l=m
        else:h=m
    return Q(l+h,2000000)
