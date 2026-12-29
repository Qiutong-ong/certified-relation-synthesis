"""Replay SECA.59 directly. Never fabricate a third reading."""
from fielddata import Q,runs
from bands59 import solve,DEFAULT
from verify59 import replay
from audit import need
from itertools import product

def classify(s,e,attack=None):
    scale=Q(49,100)/e
    counts=[0]*3
    trace=[]
    def read(x):
        i=int(x+1)
        j=counts[i]
        if j>=2:raise EOFError('no third reading')
        counts[i]+=1
        y=runs[j][s[i]-1]
        if attack and attack[:2]==(i,j):y+=attack[2]
        z=y*scale
        trace.append([i,str(z)])
        return z
    try:c=solve(2,1,read,DEFAULT)
    except EOFError:return 'extra'
    except ValueError:return 'inconsistent'
    need(replay(2,1,DEFAULT,trace,c))
    return c['family']

def results():
    from collections import Counter
    plans=[(1,10,19),(2,11,20)]
    variants=list(product(range(3),range(2),map(Q,('-.01','-.0005','.0005','.01'))))
    return {str(e):[dict(plan=s,clean=classify(s,e),injections=dict(Counter(classify(s,e,a) for a in variants))) for s in plans]
        for e in map(Q,('.0003','.0005','.001'))}
if __name__=='__main__':print(results())
