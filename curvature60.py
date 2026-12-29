"""Quadratic coefficient on a nominal nine-step half-range, allowing one bad reading."""
from itertools import combinations,product
from fractions import Fraction as Q
from functools import lru_cache

def coefficient(s):
    a,b,c=s
    return (Q(81,2*(a-b)*(a-c)),Q(81,2*(b-a)*(b-c)),Q(81,2*(c-a)*(c-b)))

def plans(grid):
    grid=tuple(sorted(grid))
    if len(set(grid))!=len(grid) or len(grid)<6:raise ValueError('six distinct positions required')
    @lru_cache(None)
    def cost(s):
        a,b,c,d=s
        return Q(81,max((b-a)*(d-b),(c-a)*(d-c)))
    best=None;ans=[]
    for s in combinations(grid,6):
        v=max(cost(u) for u in combinations(s,4))
        if best is None or v<best:best=v;ans=[]
        if best==v:ans.append(s)
    return best,ans

def classify(data,e):
    if len(data)!=6 or e<=0:raise ValueError('expected six observations and positive error')
    vals=[]
    for s in combinations(data,3):
        w=coefficient(s)
        for signs in product((-1,1),repeat=3):
            v=[data[t]+i*e for t,i in zip(s,signs)]
            a=sum(u*y for u,y in zip(w,v))
            b=(v[1]-v[0])/(s[1]-s[0])-2*a*(s[1]+s[0])/81
            c=v[0]-b*s[0]-2*a*s[0]**2/81
            if sum(abs(2*a*t*t/81+b*t+c-y)>e for t,y in data.items())<=1:vals.append(a)
    if not vals:return 'inconsistent',None
    return ('negative' if max(vals)<0 else 'positive' if min(vals)>0 else 'ambiguous'),(min(vals),max(vals))
