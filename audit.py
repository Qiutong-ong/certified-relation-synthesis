"""Stand-alone verification. No code from the solver is imported."""
from fractions import Fraction as R
from itertools import combinations
from hashlib import sha256
import json,sys

from functools import lru_cache

@lru_cache(maxsize=512)
def curve(f,t):
    a,b,c={'PT385':(39083,5775,4183),'PT392':(39827,5875,4171)}[f]
    return 1+t*(R(a,10**7)-t*(R(b,10**10)+(R(c,10**15)*t*(t-100) if t<0 else 0)))
def canonical(obj):return json.dumps(obj,allow_nan=False,separators=(',',':'),sort_keys=True).encode()
def need(v):
    if not v:raise ValueError('mismatch')
def branches(data):
    rows=[tuple(map(R,x)) for x in data['rows']]
    for a,b,c,d in rows:need(-40<=a<=b<=210 and 0<=c<=d)
    fault=data['faults']
    need(type(fault)==int and 0<=fault<=3 and len(rows)>fault)
    cache={}
    for excluded in combinations(range(len(rows)),fault):
        j=list(excluded) if fault>=2 else excluded[0] if fault else None
        # Only the tightest parallel inequalities affect the feasible set.
        lower,upper={},{}
        for i,(a,b,c,d) in enumerate(rows):
            if i not in excluded:
                lower[b]=max(c,lower.get(b,c))
                upper[a]=min(d,upper.get(a,d))
        key=(tuple(sorted(lower.items())),tuple(sorted(upper.items())))
        if key not in cache:cache[key]=list(extremes(*key))
        for family,vs in cache[key]:yield j,family,vs

def extremes(lower,upper):
    for f in ('PT385','PT392'):
        left=[(curve(f,t),c) for t,c in lower]
        right=[(curve(f,t),d) for t,d in upper]
        candidates=[R(95),R(105)]+[y/x for x,y in left+right]
        hits=[g for g in candidates if 95<=g<=105 and all(g*x>=y for x,y in left) and all(g*x<=y for x,y in right)]
        if hits:yield f,[(min(hits),),(max(hits),)]
    edges=[(R(1),0,R('0.5')),(-R(1),0,-R('0.3')),(0,R(1),R(115)),(0,-R(1),-R(85))]
    edges.extend((t,1,d) for t,d in upper)
    edges.extend((-t,-1,-c) for t,c in lower)
    vertices=set()
    for (a,b,c),(x,y,z) in combinations(edges,2):
        det=a*y-b*x
        if not det:continue
        m=(c*y-z*b)/det;h=(a*z-x*c)/det
        if all(i*m+j0*h<=k for i,j0,k in edges):vertices.add((m,h))
    if vertices:yield 'affine',sorted(vertices)
def verify(request,record):
    try:
        comps=list(branches(request))
        kinds=sorted(set(k for _,k,_ in comps))
        label='unique' if len(kinds)==1 else 'ambiguous' if kinds else 'inconsistent'
        expected=dict(contract='CRS58-v1' if request['faults']==3 else 'CRS56-v1',request_sha256=sha256(canonical(request)).hexdigest(),
               families=kinds,status=label,components=[dict(drop=j,family=k,vertices=[list(map(str,v)) for v in vs]) for j,k,vs in comps],outputs=record['outputs'])
        need(canonical(expected)==canonical(record))
        results=record['outputs']
        need(type(results)==list and len(results)==len(request['queries']))
        for (u,v),bound in zip(request['queries'],results):
            x,y=R(u),R(v)
            need(0<x<=y)
            if label!='unique':
                need(bound is None);continue
            f=kinds[0]
            vs=[pair for j,k,vertices in comps for pair in vertices]
            def responses(t):
                return [a*t+b for a,b in vs] if f=='affine' else [g*curve(f,t) for g, in vs]
            if max(responses(R(-40)))>x or min(responses(R(210)))<y:
                need(bound is None);continue
            l,h=bound
            need(type(l)==type(h)==int and -40000000<=l<=h<=210000000)
            need(max(responses(R(l,10**6)))<=x and min(responses(R(h,10**6)))>=y)
            if l<210000000:need(max(responses(R(l+1,10**6)))>x)
            if h> -40000000:need(min(responses(R(h-1,10**6)))<y)
        return True
    except (ValueError,KeyError,ZeroDivisionError,TypeError,OverflowError,IndexError,AttributeError):return False
def verify_batch(raw,out):
    """Verify against trusted raw groups. Count ranks independently of the issuer."""
    try:
        k=raw['faults']
        need(type(k)==int and k in (1,2) and type(raw['groups'])==list and len(raw['groups'])==4)
        rows=[]
        for i,g in enumerate(raw['groups']):
            need(type(g)==list and len(g)==2*k+1)
            vals=[]
            for z in g:
                need(z is None or type(z) in (str,int))
                v=R(0) if z is None or z=='NA' else R(z)
                need(0<=v<=400 and (100*v).denominator==1)
                vals.append(v)
            mid=next(v for v in vals if sum(x<v for x in vals)<=k and sum(x>v for x in vals)<=k)
            l=mid*R(19997,20000)-R(2,25)
            h=mid*R(20003,20000)+R(2,25)
            need(l>0)
            if i<3:rows.append(list(map(str,[100*i-R(2,25),100*i+R(2,25),l,h])))
        req=dict(rows=rows,faults=0,queries=[[str(l),str(h)]])
        expected=dict(contract='CRS56-batch-v1',raw_sha256=sha256(canonical(raw)).hexdigest(),
                      request=req,certificate=out['certificate'])
        return canonical(out)==canonical(expected) and verify(req,out['certificate'])
    except (TypeError,ValueError,ZeroDivisionError,KeyError,IndexError,StopIteration,OverflowError):
        return False


if __name__=='__main__':
    for path in sys.argv[1:]:
        with open(path) as stream:obj=json.load(stream)
        if 'raw' in obj:
            need(verify_batch(obj['raw'],obj['record']))
        else:
            need(verify(obj['request'],obj['certificate']))
        print(path,'verified against embedded inputs')
