"""Independent calibration verifier. Contiguous kept blocks and endpoint substitution."""
from itertools import product
from audit import canonical,curve,extremes,R,need
from replay57 import read,window

def alternatives(hist,k):
    groups=[]
    for t in (0,100,200):
        ys=sorted(read(y) for x,y in hist if x==t)
        W=[tuple(map(R,window(t,y))) for y in ys]
        opts={}
        for j in range(k+1):
            for a in range(j+1):
                v=(W[0][1],W[len(W)-1-j+a][2],W[0][0],W[a][3])
                opts.setdefault(v,set()).add(j)
        groups.append(opts)
    for vs in product(*groups):
        budgets=[c for c in product(*(g[v] for g,v in zip(groups,vs))) if sum(c)==k]
        if not budgets:continue
        for f,points in extremes([v[:2] for v in vs],[v[2:] for v in vs]):
            yield f,points,[max(col) for col in zip(*budgets)]

def verify(k,hist,query,record):
    try:
        need(type(k)==int and k>=0 and type(query)==list and len(query)==2*k+1)
        start=3*(k+1)
        need(start<=len(hist)<=start+k)
        need(all(type(t)==int and t in (0,100,200) for t,y in hist))
        need(all(hist[j][0]==100*(j//(k+1)) for j in range(start)))
        for stop in range(start,len(hist)+1):
            poss=list(alternatives(hist[:stop],k))
            names=set(f for f,vs,d in poss)
            if stop<len(hist):
                need(len(names)>1)
                m=[max(x) for x in zip(*(d for _,_,d in poss))]
                need(hist[stop][0]==100*m.index(max(m)))
        need(len(names)==1)
        name=names.pop()
        v=sorted(map(read,query))[k]
        l,h=map(R,window(0,v)[2:]);need(l>0)
        params=set(v for _,vs,_ in poss for v in vs)
        def values(t):
            if name=='affine':return [a*t+b for a,b in params]
            return [g*curve(name,t) for g, in params]
        z=record['microdegrees']
        if max(values(R(-40)))>l or min(values(R(210)))<h:need(z is None)
        else:
            a,b=z
            need(type(a)==type(b)==int and -40000000<=a<=b<=210000000)
            need(max(values(R(a,10**6)))<=l and min(values(R(b,10**6)))>=h)
            if a<210000000:need(max(values(R(a+1,10**6)))>l)
            if b> -40000000:need(min(values(R(b-1,10**6)))<h)
        return canonical(record)==canonical(dict(faults=k,trace=hist,query=query,family=name,microdegrees=z))
    except (TypeError,ValueError,KeyError,IndexError,ZeroDivisionError,OverflowError):return False
