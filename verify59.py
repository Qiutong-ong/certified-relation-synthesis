"""Standalone replay by coverage levels and independent ordered elimination."""
from audit58 import NODES
from fractions import Fraction as R
from math import prod
from audit import need,canonical

def combine(xs):
    ans=[]
    for l,h in sorted(xs):
        if not ans or l>ans[-1][1]:ans.append([l,h])
        elif h>ans[-1][1]:ans[-1][1]=h
    return ans

def replay(n,k,spec,trace,record):
    try:
        need(type(n)==type(k)==int and k>=0 and n in NODES)
        N=(k+1)*(n+1)
        need(N<=len(trace)<=N+k)
        X=sorted({R(sign*x,10**6) for sign in (-1,1) for x in NODES[n]+[1000000]})
        w=[1/prod(t-s for s in X if s!=t)/2**(n-1) for t in X]
        labels={f:tuple(None if v is None else R(v) for v in band) for f,band in spec.items()}
        need(all(type(f)==str and f for f in labels))
        width=sum(map(abs,w))*R(98,100)
        prev=None
        for j,(a,b) in enumerate(sorted(labels.values(),key=lambda x:(x[0]!=None,x[0]))):
            need(a is None or b is None or a<=b)
            if j:need(prev is not None and a is not None and a-prev>width)
            prev=b
        groups=[[] for _ in X]
        cache={}
        def levels(i):
            key=i,tuple(groups[i])
            if key in cache:return cache[key]
            g=groups[i];events={}
            for y in g:
                l,h=sorted([w[i]*(y-R(49,100)),w[i]*(y+R(49,100))])
                events.setdefault(l,[0,0])[0]+=1;events.setdefault(h,[0,0])[1]+=1
            live=0;prior=None;res={}
            for v,(starts,ends) in sorted(events.items()):
                if prior is not None and len(g)-live<=k:res.setdefault(len(g)-live,[]).append((prior,v))
                live+=starts
                if len(g)-live<=k:res.setdefault(len(g)-live,[]).append((v,v))
                live-=ends;prior=v
            cache[key]={j:combine(s) for j,s in res.items()}
            return cache[key]
        def feasible(force=None,reserve=0):
            dp={0:[(R(0),R(0))]}
            for i in reversed(range(n+1)):
                bucket={}
                for cost,spans in levels(i).items():
                    c=max(cost,reserve) if i==force else cost
                    for j,other in dp.items():
                        if j+c<=k:bucket.setdefault(j+c,[]).extend((a+x,b+y) for a,b in spans for x,y in other)
                dp={c:combine(v) for c,v in bucket.items()}
            out={}
            for f,(a,b) in labels.items():
                vals=[]
                for v in dp.values():
                    for l,h in v:
                        if a is not None:l=max(a,l)
                        if b is not None:h=min(b,h)
                        if l<=h:vals.append((l,h))
                if vals:out[f]=combine(vals)
            return out
        for idx,(i,z) in enumerate(trace):
            need(type(i)==int and 0<=i<=n)
            if idx<N:need(i==idx//(k+1))
            else:
                need(len(feasible())>1)
                # Binary search the maximal number of deletions that can
                # be reserved for the selected position.
                l,h=0,k+1
                while h-l>1:
                    m=(h+l)//2
                    if feasible(i,m):l=m
                    else:h=m
                for j in range(n+1):
                    if j!=i and (j<i or l<k):need(not feasible(j,l+(j>i)))
            need(type(z)==str and str(R(z))==z)
            groups[i].append(R(z))
        out=feasible();need(len(out)==1)
        name=next(iter(out))
        expected=dict(degree=n,faults=k,trace=trace,family=name,intervals=[[str(a),str(b)] for a,b in out[name]])
        return canonical(expected)==canonical(record)
    except (TypeError,ValueError,KeyError,IndexError,OverflowError,ZeroDivisionError,AttributeError):return False
