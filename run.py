"""Seven existing readings, conditional recovery. For new installations use robust.py."""
import argparse,json
from fractions import Fraction as R
from crs55 import issue,P,PLAN,point
from audit import verify

def build(values,reading,floor='.08',bath='.08',shift='0'):
    d,u,w=map(R,(floor,bath,shift))
    if min(d,u,w)<0 or len(values)!=7:raise ValueError('invalid uncertainty or count')
    rows=[]
    for t,value in zip(PLAN,values):
        if value is None:
            rows.append(point(t,u,1,0));continue
        y=R(value)
        if not (0<=y<=400 and (100*y).denominator==1):raise ValueError('invalid calibration display')
        delta=d+P*y
        rows.append(list(map(str,[t-u,t+u,max(0,y-delta),y+delta])))
    v=R(reading)
    if not (0<=v<=400 and (100*v).denominator==1):raise ValueError('invalid display')
    dx=d+v*P+(1+P)*w
    return dict(rows=rows,faults=2,queries=[[str(v-dx),str(v+dx)]])
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('values',nargs=7)
    parser.add_argument('query')
    parser.add_argument('--floor',default='.08')
    parser.add_argument('--bath',default='.08')
    parser.add_argument('--query-shift',default='0')
    a=parser.parse_args()
    req=build([None if x=='NA' else x for x in a.values],a.query,a.floor,a.bath,a.query_shift)
    record=issue(req)
    if not verify(req,record):raise ValueError('independent audit failed')
    print(json.dumps(dict(request=req,certificate=record),indent=2))
