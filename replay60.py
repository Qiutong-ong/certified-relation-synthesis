"""Independent projection by interpolation constraints. No solver imports."""
from fractions import Fraction as R
from itertools import combinations

def projection(data,grid,e,k):
    def row(s,x):
        a,b,c=s
        return [(x-b)*(x-c)/R((a-b)*(a-c)),(x-c)*(x-a)/R((b-c)*(b-a)),(x-a)*(x-b)/R((c-a)*(c-b))]
    def bounds(s,x):
        w=row(s,x)
        mid=sum(u*data[t] for u,t in zip(w,s))
        err=e*sum(map(abs,w))
        return mid-err,mid+err
    def feasible(s):
        for four in combinations(s,4):
            x=four[-1]
            l,h=bounds(four[:3],x)
            if l>data[x]+e or h<data[x]-e:return False
        return True
    cores=[s for s in combinations(data,len(data)-k) if feasible(s)]
    if not cores:return None
    ans=[]
    for x in grid:
        pieces=[]
        for s in cores:
            lows,highs=zip(*(bounds(t,x) for t in combinations(s,3)))
            pieces.append((max(lows),min(highs)))
        ans.append((min(a for a,b in pieces),max(b for a,b in pieces)))
    return ans

def verify_pt(data,y,estimate):
    # Newton divided differences, independent of the Lagrange solver.
    def d(t):return R(-4183,10**13)*min(t,0)**3*(t-100)
    a,b,c=sorted(data)
    u,v,w=[data[t]-d(t) for t in (a,b,c)]
    s=(v-u)/(b-a)
    q=((w-v)/(c-b)-s)/(c-a)
    def p(t):return u+(t-a)*(s+(t-b)*q)+d(t)
    l,h=estimate-R(1,2000000),estimate+R(1,2000000)
    return (min(s+q*(2*x-a-b) for x in (-50,160))>0 and
            -50<=l<=h<=160 and p(l)<=y<=p(h))

def curvature(data,e,drop):
    # Eliminate intercept using every pair of strips, then eliminate slope.
    cores=[]
    for s in combinations(sorted(data),len(data)-drop):
        lines=[(R(data[j]-data[i],j-i),R(2*e,j-i),i+j) for i,j in combinations(s,2)]
        lo=hi=None
        for a,b,c in lines:
            for d,h,f in lines:
                if f==c:
                    if a-b>d+h:break
                    continue
                v=R(d+h-a+b,f-c)*R(81,2)
                if f>c:hi=v if hi is None else min(hi,v)
                else:lo=v if lo is None else max(lo,v)
            else:continue
            break
        else:
            if lo<=hi:cores.append((lo,hi))
    return (min(a for a,b in cores),max(b for a,b in cores)) if cores else None
