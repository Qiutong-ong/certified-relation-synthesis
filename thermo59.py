"""Adaptive calibration for any finite nonnegative total fault budget."""
from fractions import Fraction as F
from itertools import combinations
from policy59 import choose,budget
from crs55 import NAMES,bound
from design import q
from adaptive import row
from robust import reduce_group
import json,sys

def candidates(rows):
    edges={(F(1),F(0),F(v)) for v in ('.3','.5')}|{(F(0),F(1),F(v)) for v in (85,115)}
    for a,b,l,h in rows:edges.update(((a,F(1),h),(b,F(1),l)))
    for (a,b,l),(c,d,h) in combinations(edges,2):
        det=a*d-b*c
        if det:
            m=(l*d-h*b)/det;z=(a*h-c*l)/det
            if F('.3')<=m<=F('.5') and 85<=z<=115:yield 'affine',(m,z)
    for i in (0,1):
        gains={F(95),F(105)}
        for a,b,l,h in rows:gains.update((l/q(i,b),h/q(i,a)))
        for g in gains:
            if 95<=g<=105:yield NAMES[i],(g,)

def state(hist,k):
    obs=[(t//100,tuple(map(F,row(t,y)))) for t,y in hist]
    parts={};peaks={}
    for f,v in candidates(set(r for _,r in obs)):
        def value(t):
            return v[0]*t+v[1] if f=='affine' else v[0]*q(NAMES.index(f),t)
        costs=[0,0,0]
        ranges=[(value(F(t)-F('.08')),value(F(t)+F('.08'))) for t in (0,100,200)]
        for i,(a,b,l,h) in obs:
            costs[i]+=ranges[i][0]>h or ranges[i][1]<l
        slack=k-sum(costs)
        if slack<0:continue
        parts.setdefault(f,set()).add(v)
        m=peaks.setdefault(f,[0]*3)
        for i in range(3):m[i]=max(m[i],costs[i]+slack)
    return parts,choose(peaks,[sum(t==x for t,_ in hist) for x in (0,100,200)],k)

def run(sensor,query,k):
    budget(k)
    y,e=reduce_group(query,k)
    hist=[]
    def ask(t):
        v=sensor(t);row(t,v);hist.append([t,v])
    for t in (0,100,200):
        for _ in range(k+1):ask(t)
    for s in range(k+1):
        parts,pos=state(hist,k)
        if pos is None:
            f=next(iter(parts))
            try:interval=bound(f,sorted(parts[f]),y-e,y+e)
            except ValueError:interval=None
            out=dict(faults=k,trace=hist,query=query,family=f,microdegrees=interval)
            from replay_thermo59 import verify
            if not verify(k,hist,query,out):raise ArithmeticError('replay failed')
            return out
        if s==k:raise ArithmeticError('budget violated')
        ask(100*pos)

if __name__=='__main__':
    def read(t):
        print('Setpoint',t,'C, enter ohms or NA',file=sys.stderr)
        return input().strip()
    print(json.dumps(run(read,sys.argv[2:],int(sys.argv[1])),indent=2))
