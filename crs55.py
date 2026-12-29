"""Replayable formula-family decoder. All inputs and outputs are rational."""
from fractions import Fraction as F
from itertools import combinations
from hashlib import sha256
import json
from design import q, P, D, U, PLAN
NAMES=('PT385','PT392','affine')
def pack(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(obj):return sha256(pack(obj)).hexdigest()
def point(t,dt,r,dr):
    t,dt,r,dr=map(F,(t,dt,r,dr))
    if min(dt,dr)<0 or t-dt < -40 or t+dt>210 or r-dr<=0:
        raise ValueError('outside contract')
    return list(map(str,(t-dt,t+dt,r-dr,r+dr)))
def field(readings):
    if len(readings)!=len(PLAN):raise ValueError('expected seven values')
    out=[]
    for t,v in zip(PLAN,readings):
        if v is None:
            out.append(point(t,U,1,0))  # impossible in all families, consumes the fault
            continue
        r=F(v)
        if not 0<=r<=400 or (100*r).denominator!=1:raise ValueError("display out of contract")
        d=D+P*r
        out.append(list(map(str,(t-U,t+U,max(0,r-d),r+d))))
    return out
def models(rows):
    # Return the extreme parameters for each convex component. For affine,
    # eliminate b, then evaluate b at slope endpoints and envelope crossings.
    ans={}
    for k in (0,1):
        lo=max([F(95)]+[r/q(k,t1) for t,t1,r,s in rows])
        hi=min([F(105)]+[s/q(k,t) for t,t1,r,s in rows])
        if lo<=hi:ans[NAMES[k]]=[(lo,),(hi,)]
    low=[(F(0),F(85))]+[(-t1,r) for t,t1,r,s in rows]
    high=[(F(0),F(115))]+[(-t,s) for t,t1,r,s in rows]
    l,h=F('.3'),F('.5')
    for m,c in low:
        for n,d in high:
            if m==n and c>d:return ans
            if m<n:l=max(l,(d-c)/(m-n))
            if m>n:h=min(h,(d-c)/(m-n))
    if l<=h:
        vertices=set()
        for lines,choose in ((low,max),(high,min)):
            slopes={l,h}
            for (m,c),(n,d) in combinations(lines,2):
                if m!=n and l<=(a:=(d-c)/(m-n))<=h:slopes.add(a)
            for a in slopes:
                b=choose(m*a+c for m,c in lines)
                if a==l or a==h or sum(m*a+c==b for m,c in set(lines))>=2:vertices.add((a,b))
        ans['affine']=sorted(vertices)
    return ans
def inverse(k,g,y,up):
    # Outward rounded on a 1 microdegree grid. The certified operational
    # range is -40..210 C. Search uses a monotone law throughout that range.
    den=10**6
    a,b=-40*den,210*den
    if not g*q(k,F(-40))<=y<=g*q(k,F(210)):raise ValueError('out of range')
    if y==g*q(k,F(210)):return b
    while a+1<b:
        m=(a+b)//2
        if g*q(k,F(m,den))<=y:a=m
        else:b=m
    if g*q(k,F(a,den))==y:return a
    return b if up else a
def bound(name,params,r,s):
    if name=='affine':
        lo=min((r-b)/a for a,b in params);hi=max((s-b)/a for a,b in params)
        if lo< -40 or hi>210:raise ValueError('out of range')
        return [lo*10**6//1,-(-hi*10**6//1)]
    k=NAMES.index(name)
    return [inverse(k,params[-1][0],r,False),inverse(k,params[0][0],s,True)]
def issue(request):
    faults=request['faults']
    rows=[tuple(map(F,v)) for v in request['rows']]
    if not rows or type(faults)!=int or faults not in (0,1,2,3) or faults>=len(rows):raise ValueError('invalid fault budget')
    for t,u,r,s in rows:
        if not (-40<=t<=u<=210 and 0<=r<=s):raise ValueError('invalid row')
    items=[]
    cache={}
    for removed in combinations(range(len(rows)),faults):
        skip = list(removed) if faults>=2 else removed[0] if faults else None
        # Retain extremal lower and upper readings per identical temperature band.
        group={}
        for i,(a,b,c,d) in enumerate(rows):
            if i in removed:continue
            l,h=group.get((a,b),(c,d))
            group[a,b]=max(l,c),min(h,d)
        key=tuple(sorted((a,b,c,d) for (a,b),(c,d) in group.items()))
        if key not in cache:cache[key]=models(key)
        for name,params in cache[key].items():
            items.append(dict(drop=skip,family=name,vertices=[list(map(str,x)) for x in params]))
    names=sorted({it['family'] for it in items})
    result=dict(contract='CRS58-v1' if faults==3 else 'CRS56-v1',request_sha256=digest(request),families=names,components=items,
                status=['inconsistent','unique','ambiguous'][min(2,len(names))],outputs=[])
    for x,y in request['queries']:
        r,s=map(F,(x,y))
        if r<=0 or r>s:raise ValueError('invalid query')
        if len(names)!=1:
            result['outputs'].append(None);continue
        try:
            vertices=sorted({tuple(map(F,v)) for it in items for v in it['vertices']})
            parts=[bound(names[0],vertices,r,s)]
            result['outputs'].append([min(v[0] for v in parts),max(v[1] for v in parts)])
        except ValueError:result['outputs'].append(None)
    return result
