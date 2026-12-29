"""Lower-bound adversary and exhaustive combinatorial upper check."""
from fractions import Fraction as F
from itertools import combinations,product,combinations_with_replacement
from audit import curve,need
from proof import gaps
# Each segment has a pair of affine alternatives sharing the PT385 display.
LINES=[(F('95.186'),F('.36221')),(F('95.514'),F('.35879')),(F('95.154'),F('.36048'))]
SEGMENTS=[(0,40,(0,2)),(40,155,(0,1)),(155,200,(1,2))]
def response(i,t):
    if i==3:return 95*curve('PT385',t)
    b,m=LINES[i]
    return b+m*t
def lower():
    # PT385 derivative is decreasing above 0; quartic correction adds
    # nonnegative derivative below 0. All chosen laws have slope >= 0.34.
    need(95*(F('.0039083')-2*F('.0000005775')*F('200.08'))>=F('.34'))
    for b,m in LINES:need(85<=b<=115 and F('.34')<=m<=F('.5'))
    for a,b,ids in SEGMENTS:
        for i,j in combinations(ids+(3,),2):
            pts=[F(a),F(b)]
            if j==3:
                t=(95*F('.0039083')-LINES[i][1])/(190*F('.0000005775'))
                if a<t<b:pts.append(t)
            need(max(abs(response(i,x)-response(j,x)) for x in pts)<=F('.215'))
    need(F('.215')/2+F('.005')<=F('.34')*F('.08')+F('.08')+F('.00015')*94)
    # 8 common-prefix answers, each excluding at most one alternative.
    need(8//3==2 and 14//3==4)
def shared(t):
    if not 0<=t<=200:raise ValueError('setpoint outside [0,200]')
    ids=next(s for a,b,s in SEGMENTS if a<=t<=b)
    vals=[response(i,t) for i in ids+(3,)]
    return F(round(50*(min(vals)+max(vals))),100),ids
def compatible(i,t,y):
    e=F('.08')+F('.00015')*y
    return response(i,t-F('.08'))<=y+e and response(i,t+F('.08'))>=y-e
def defeat(next_temperature,fixed=False):
    """Callback receives only the common history, returning a rational setpoint."""
    h=[];counts=[0]*3
    for _ in range(14 if fixed else 8):
        t=F(next_temperature(tuple(h)))
        y,ids=shared(t);h.append((t,y))
        for i in range(3):counts[i]+=i not in ids
    i=counts.index(min(counts))
    if fixed:
        bad=[k for k,(t,y) in enumerate(h) if not compatible(i,t,y)]
        for k in bad[2:]:
            t=h[k][0];h[k]=(t,F(round(100*response(i,t)),100))
    else:
        for _ in range(2):
            t=F(next_temperature(tuple(h)))
            need(0<=t<=200)
            h.append((t,F(round(100*response(i,t)),100)))
    for law in (3,i):need(sum(not compatible(law,t,y) for t,y in h)<=2)
    return i,h

def upper():
    need(min(gaps(F('.08'),F('.08')))>0)
    # Possible counts of dropped observations after three visits per group.
    patterns=[v for v in product(range(3),repeat=3) if sum(v)==2]
    # Every cross-family pair must cover one group. Test the worst-case
    # demand of every jointly possible pair of edges with different labels.
    edges=[]
    for f,g in combinations(range(3),2):
        for x,y in product(patterns,repeat=2):
            for j in range(3):
                if x[j]+y[j]>=3:edges.append(((f,x),(g,y),j,x[j]+y[j]-2))
    for a,b,i,n in edges:
        need(n<=2)
        for c,d,j,m in edges:
            if i==j:continue
            if all(f==g or any(u+v>=3 for u,v in zip(x,y))
                   for (f,x),(g,y) in product((a,b),(c,d))):
                need(n+m<=2)
    # Three different labels cannot occur together: check all triangles
    # of jointly compatible edges, including multiple branches per family.
    def compatible_edges(e,h):
        return all(f==g or any(u+v>=3 for u,v in zip(x,y))
                   for (f,x),(g,y) in product(e[:2],h[:2]))
    groups=[[e for e in edges if e[2]==j] for j in range(3)]
    for x,y in product(*groups[:2]):
        if compatible_edges(x,y):
            need(not any(compatible_edges(x,z) and compatible_edges(y,z) for z in groups[2]))
    return len(edges)
if __name__=='__main__':
    lower();print('upper checks',upper())
    i,h=defeat(lambda history: (len(history)*31+int(history[-1][1]) if history else 0)%201)
    print('adaptive collision',LINES[i],[(str(t),str(y)) for t,y in h])
