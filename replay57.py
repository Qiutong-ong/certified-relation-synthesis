"""Verifier independent of adaptive.py, robust.py and crs55.py."""
from audit import branches,verify,need,R,canonical
import json,sys

def read(v):
    if v is None or v=='NA':return R(0)
    need(type(v) in (int,str))
    x=R(v);need(0<=x<=400 and (x*100).denominator==1)
    return x
def window(t,x):
    return list(map(str,[t-R(2,25),t+R(2,25),max(0,x*R(19997,20000)-R(2,25)),x*R(20003,20000)+R(2,25)]))
def check(raw,out):
    try:
        first,extra,query=(raw[x] for x in ('first','extra','query'))
        need(all(type(g)==list for g in (first,extra,query)) and len(first)==9 and len(query)==5)
        rows=[window(i//3*100,read(v)) for i,v in enumerate(first)]
        parts=list(branches(dict(rows=rows,faults=2)))
        need(parts)
        plan=[]
        for t in (0,100,200):
            group={i for i in range(9) if i//3*100==t}
            demand=max([0]+[len(group.intersection(x))+len(group.intersection(y))-2
                        for x,f,_ in parts for y,g,_ in parts if f!=g])
            plan.extend([t]*demand)
        need(len(plan)==len(extra)<=2)
        rows.extend(window(t,read(v)) for t,v in zip(plan,extra))
        y=sorted(map(read,query))[2]
        req=dict(rows=rows,faults=2,queries=[window(0,y)[2:]])
        expected=dict(contract='CRS57-adaptive',extra_setpoints=plan,request=req,certificate=out['certificate'])
        return canonical(out)==canonical(expected) and verify(req,out['certificate'])
    except (KeyError,ValueError,TypeError,ZeroDivisionError,IndexError,OverflowError):return False
if __name__=='__main__':
    with open(sys.argv[1]) as f:obj=json.load(f)
    need(check(obj['raw'],obj['record']))
    print('verified against supplied raw observations')
