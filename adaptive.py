"""Two-stage calibration under a GLOBAL two-fault budget. All indices zero-based."""
from fractions import Fraction as F
from itertools import combinations
from crs55 import issue
from robust import reduce_group
from audit import verify,need
import json,sys
FIRST=(0,)*3+(100,)*3+(200,)*3

def row(t,v):
    if v is None or v=='NA':v='0'
    if type(v) not in (int,str):raise ValueError('decimal string required')
    y=F(v)
    if not (0<=y<=400 and (100*y).denominator==1):raise ValueError('invalid reading')
    d=F('.08')+F('.00015')*y
    return list(map(str,(t-F('.08'),t+F('.08'),max(0,y-d),y+d)))

def schedule(first):
    if len(first)!=9:raise ValueError('need nine initial readings')
    req=dict(rows=[row(t,v) for t,v in zip(FIRST,first)],faults=2,queries=[])
    prefix=issue(req)
    if not prefix['components']:raise ValueError('initial observations inconsistent')
    demands=[0,0,0]
    for a,b in combinations(prefix['components'],2):
        if a['family']==b['family']:continue
        union=set(a['drop']+b['drop'])
        groups=[j for j in range(3) if set(range(3*j,3*j+3))<=union]
        need(len(groups)==1)
        j=groups[0]
        cost=sum(i//3==j for i in a['drop']+b['drop'])-2
        demands[j]=max(demands[j],cost)
    need(sum(demands)<=2)
    return [100*j for j,n in enumerate(demands) for _ in range(n)]
def certify(raw):
    first,extra,query=(raw[x] for x in ('first','extra','query'))
    plan=schedule(first)
    if len(extra)!=len(plan):raise ValueError('required extra setpoints '+str(plan))
    y,e=reduce_group(query,2)
    req=dict(rows=[row(t,v) for t,v in zip(FIRST+tuple(plan),first+extra)],
             queries=[[str(y-e),str(y+e)]],faults=2)
    cert=issue(req)
    out=dict(contract='CRS57-adaptive',extra_setpoints=plan,request=req,certificate=cert)
    from replay57 import check
    if not check(raw,out):raise ArithmeticError('independent verification failed')
    return out
if __name__=='__main__':
    data=json.load(sys.stdin)
    if 'extra' not in data:print(json.dumps(schedule(data['first'])))
    else:print(json.dumps(dict(raw=data,record=certify(data)),indent=2))
