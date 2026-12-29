"""Compare every prefix in a small finite experiment with raw deletion enumeration."""
from itertools import product, combinations
from fractions import Fraction as F
from bands59 import state
from audit import need
from verify59 import combine

def brute(groups,k):
    # T2 coefficient at -1,0,1
    rows=[(i,y) for i,g in enumerate(groups) for y in g]
    out={}
    peak=[-1]*3
    for removed in combinations(range(len(rows)),k):
        keep=[[y for j,(t,y) in enumerate(rows) if t==i and j not in removed] for i in range(3)]
        if any(max(g)-min(g)>F(98,100) for g in keep):continue
        a,b,c=keep
        lo=(max(a)-2*min(b)+max(c))/4-F(49,100)
        hi=(min(a)-2*max(b)+min(c))/4+F(49,100)
        for label,(l,h) in spec.items():
            if max(l,lo)<=min(h,hi):
                out.setdefault(label,[]).append((max(l,lo),min(h,hi)))
                for i in range(3):peak[i]=max(peak[i],len(groups[i])-len(keep[i]))
    return ({f:[tuple(p) for p in combine(v)] for f,v in out.items()},
            peak.index(max(peak)) if len(out)>1 else None)

if __name__=='__main__':
    spec={'low':(-2,0),'high':(1,2)}
    count=[0]*3
    for values in product(map(F,('-1','0','1')),repeat=6):
        g=[list(values[j:j+2]) for j in (0,2,4)]
        ref=brute(g,1)
        count[len(ref[0])]+=1
        try:actual=state(g,1,spec)
        except ValueError:need(not ref[0])
        else:need(actual==ref)
    print('inconsistent, unique, ambiguous',count)
