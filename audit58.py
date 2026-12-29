"""Independent verifier. Enumerate deleted indices and reconstruct by divided differences."""
from fractions import Fraction as R
from itertools import combinations
from math import prod
from audit import need,canonical
NODES={2:[0],3:[500000],4:[0,707107],5:[309017,809017],6:[0,500000,866025],7:[222521,623490,900969],8:[0,382683,707107,923880]}
def check(record, trusted_trace):
    try:
        n=record['degree'];k=record['faults']
        need(type(n)==type(k)==int and 2<=n<=8 and 0<=k<=3)
        X=sorted({R(sign*x,1000000) for sign in [-1,1] for x in NODES[n]+[1000000]})
        need(canonical(trusted_trace)==canonical(record['trace']))
        W=[1/(2**(n-1)*prod(t-s for s in X if s!=t)) for t in X]
        trace=[(i,R(y)) for i,y in trusted_trace]
        need(all(type(i)==int and 0<=i<=n for i,y in trace))
        first=(k+1)*(n+1)
        need(first<=len(trace)<=first+k and all(i==j//(k+1) for j,(i,_) in enumerate(trace[:first])))
        for stop in range(first,len(trace)+1):
            groups=[[j for j,(i,y) in enumerate(trace[:stop]) if i==t] for t in range(n+1)]
            seen=set();poss={};lows=[];highs=[]
            for bad in combinations(range(stop),k):
                v=tuple(sum(i in bad for i in g) for g in groups)
                key=tuple(tuple(sorted(trace[i][1] for i in g if i not in bad)) for g in groups)
                if key in seen:continue
                seen.add(key)
                if any(x[-1]-x[0]>R(98,100) for x in key):continue
                lo=hi=R(0)
                for w,x in zip(W,key):
                    a=w*(x[-1]-R(49,100));b=w*(x[0]+R(49,100))
                    lo+=min(a,b);hi+=max(a,b)
                for name,a,b in [('absent',max(lo,0),min(hi,0)),('negative',lo,min(-1,hi)),('positive',max(1,lo),hi)]:
                    if a<=b:poss.setdefault(name,set()).add(v);lows.append(a);highs.append(b)
            need(poss)
            if stop==len(trace):
                need(list(poss)==[record['family']] and record['hull']==[str(min(lows)),str(max(highs))])
            else:
                need(len(poss)>1)
                d=[max(x[i]+y[i]+1-len(g) for A,B in combinations(poss.values(),2) for x in A for y in B) for i,g in enumerate(groups)]
                need(max(d)>0 and trace[stop][0]==d.index(max(d)))
        return True
    except (KeyError,ValueError,TypeError,IndexError,ZeroDivisionError,OverflowError):return False
