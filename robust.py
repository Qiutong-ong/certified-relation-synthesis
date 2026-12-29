"""Conservative fixed design. The reference and query must each stay stable within a batch."""
from fractions import Fraction as F
from crs55 import issue,point,digest
from audit import verify_batch
import sys,json

def reduce_group(group,k):
    if type(group)!=list or len(group)!=2*k+1:raise ValueError('wrong batch length')
    vals=[]
    for v in group:
        if v is None or v=='NA': vals.append(F(0));continue
        if type(v) not in (str,int):raise ValueError('use decimal strings')
        y=F(v)
        if not 0<=y<=400 or (y*100).denominator!=1:raise ValueError('invalid display')
        vals.append(y)
    y=sorted(vals)[k]
    e=F('.08')+y*F('.00015')
    if y<=e:raise ValueError('unusable median')
    return y,e

def certify(raw):
    k=raw['faults']
    if type(k)!=int or k not in (1,2) or len(raw['groups'])!=4:raise ValueError('invalid batch')
    reduced=[reduce_group(g,k) for g in raw['groups']]
    y,e=reduced[-1]
    req=dict(rows=[point(t,'.08',r,d) for t,(r,d) in zip((0,100,200),reduced[:3])],
             faults=0,queries=[[str(y-e),str(y+e)]])
    out=dict(contract='CRS56-batch-v1',raw_sha256=digest(raw),request=req,certificate=issue(req))
    if not verify_batch(raw,out):raise ArithmeticError('independent audit failed')
    return out

if __name__=='__main__':
    data=json.load(sys.stdin)
    print(json.dumps(dict(raw=data,record=certify(data)),indent=2))
