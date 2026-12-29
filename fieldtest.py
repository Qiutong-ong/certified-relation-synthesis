from field60 import *
from fielddata import pt,runs
from replay60 import projection,verify_pt
from audit import curve,need
from statistics import mean
from math import sqrt
import json

def metrics(err):
    return dict(n=len(err),mae=float(mean(map(abs,err))),rmse=sqrt(mean(x*x for x in err)),worst=float(max(map(abs,err))))

def platinum():
    X=sorted(set(t for t,y in pt))
    first={t:y for t,y in reversed(pt)}
    radius,plan=design(X,3,0)
    def run(s):
        data={t:first[t] for t in s}
        g=sum(y*curve('PT385',t) for t,y in data.items())/sum(curve('PT385',t)**2 for t in data)
        qg=lambda y:invert(lambda x:g*curve('PT385',x),y)
        inv=lambda y:sum(a*t for a,t in zip(weights(tuple(data.values()),y),s))
        quad=lambda y:invert(lambda x:sum(w*data[t] for w,t in zip(weights(s,x),s)),y)
        ans=[]
        for t,y in pt:
            if t in s:continue
            v=pt_predict(data,y)
            need(verify_pt(data,y,v))
            ans.append((t,y,qg(y)-t,inv(y)-t,quad(y)-t,v-t))
        return ans
    def score(rows):
        return {name:metrics([r[i] for r in rows]) for i,name in enumerate(('gain','inverse_quad','forward_quad','crs'),2)}
    a=run(plan)
    others=[run(s) for s in combinations(X,3)]
    # Feasibility of the fixed-gain law, extrapolating the input window only.
    u=Q('.08')
    low=max((y-Q('.08')-y*Q('.00015'))/curve('PT385',t+u) for t,y in pt)
    high=min((y+Q('.08')+y*Q('.00015'))/curve('PT385',t-u) for t,y in pt)
    return dict(plan=list(map(float,plan)),amplification=float(radius),gain_feasible=[float(low),float(high)],
                primary=score(a),rows=[list(map(float,r)) for r in a],
                all35=score(sum(others,[])),wins_vs_quad=sum(score(r)['crs']['mae']<score(r)['forward_quad']['mae'] for r in others))

X=tuple(range(1,21))
def load(s,e,attack=None):
    a,b=runs
    obs={i:a[i-1] for i in s}
    if attack:
        i,v=attack
        obs[i]+=v
    ref=projection(obs,X,e,1)
    try:z=envelope(obs,X,e,1)
    except ValueError:
        need(ref is None)
        return None
    need(ref==z)
    errors=[(l+h)/2-y for (l,h),y in zip(z,b)]
    return dict(**metrics(errors),covered=sum(l-e<=y<=h+e for (l,h),y in zip(z,b)),
                avg_width=float(mean(h-l+2*e for l,h in z)),max_width=float(max(h-l+2*e for l,h in z)))
def test():
    out={'pt':platinum()}
    radius,s=design(X,6,1)
    out['plan']=s
    out['factor']=str(radius)
    for label,plan in [('selected',s),('uniform',(1,5,9,12,16,20))]:
        r=max(min(sum(map(abs,weights(t,x))) for t in combinations(c,3)) for x in X for c in combinations(plan,4))
        d={'factor':str(r)}
        for e in map(Q,('.0003','.0005','.001')):
            d[str(e)]=load(plan,e)
        cases=[load(plan,Q('.0005'),(i,v)) for i in plan for v in map(Q,('-.01','-.0005','.0005','.01'))]
        d['faults']={'rejected':cases.count(None),'covered':sum(z['covered'] for z in cases if z),
                     'max_width':max(z['max_width'] for z in cases if z)}
        out[label]=d
    return out
if __name__=='__main__':print(json.dumps(test(),indent=2))
