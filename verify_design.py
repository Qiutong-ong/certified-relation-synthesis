"""Second arithmetic check for the final seven temperatures and the lower bound.
The separation and lower-bound checks are independent of the planner and decoder.
The equal-spacing checks generate fresh witness records. All comparisons use fractions."""
from fractions import Fraction as R
from itertools import combinations,combinations_with_replacement as triples
from audit import curve,need
dt=R(1,25)
p=R(3,20000)
d=R(1,20)
def window(f,t,cap):
    lo=95*curve(f,t-dt)
    hi=95*curve(f,t+dt)
    left=(lo-cap)/(1+p)
    right=(hi+cap)/(1-p)
    return left*(1-p)-cap,right*(1+p)+cap
def separation(grid):
    for f in ['PT385','PT392']:
        w={x:window(f,x,d) for x in grid}
        for seq in combinations(grid,len(grid)-2):
            # Two incompatible secants exclude every increasing affine law.
            bottom=[(w[j][0]-w[i][1],j-i+2*dt) for i,j in combinations(seq,2)]
            top=[(w[j][1]-w[i][0],j-i-2*dt) for i,j in combinations(seq,2)]
            need(all(v>0 for _,v in bottom+top))
            need(any(a*y>b*x for a,b in bottom for x,y in top))
            if f=='PT385':
                need(any(w[i][0]*curve('PT392',j-dt)>w[j][1]*curve('PT392',i+dt)
                         for i in seq for j in seq))
def proved(x,y,a,b):
    # Construct affine from the upper envelope on [x,y]. Show lower
    # envelope is below its top on [a,b] by testing a quadratic's sign.
    cap=d-(1+p)/200
    left=window('PT385',x,cap)[1]
    right=window('PT385',y,cap)[1]
    m=(right-left)/(y-x)
    c=left-m*(x-dt)
    need(R('.3')<=m<=R('.5') and 85<=c<=115 and x<=a<=b<=y)
    def difference(t):
        h=t-dt
        quadratic=95*(1+h*(R('0.0039083')-R('0.0000005775')*h))
        return m*(t+dt)+c+cap-(quadratic-cap)*(1-p)/(1+p)
    A=difference(a)
    B=difference(b)
    M=difference(R(a+b,2))
    # For interpolation on [0,1], H = A(1-u)^2 + 2J u(1-u)+ B u^2.
    J=2*M-(A+B)/2
    return min(A,B)>=0 and (J>=0 or A*B>=J**2)
def six():
    need(proved(0,130,0,130) and proved(70,200,70,200))
    left=list(range(0,70,5));right=list(range(130,200,5))
    cover=[]
    for x in left:
        for y in right:
            cover.append({v for v in left+right if x<=v<=y and proved(x,y+5,v,v+5)})
    # Keep only maximal sets. Verify a common line covers four or more
    # entire bins (with repetitions) for every combination of the tails.
    largest=[z for z in cover if not any(z<q for q in cover)]
    largest=list(set(map(frozenset,largest)))
    def counts(side):return {tuple(sum(t in q for t in ts) for q in largest) for ts in triples(side,3)}
    r=counts(right)
    for u in counts(left):
        for v in r:need(any(x+y>=4 for x,y in zip(u,v)))
    print('six impossible, maximal coverage sets',len(largest))
def equal(n):
    from design import witness
    from crs55 import issue, point
    from audit import verify
    readings = witness(n)['readings']
    req = dict(rows=[point(R(i*200,n-1),dt,v,p*R(v)+d)
                     for i,v in enumerate(readings)],faults=1,queries=[['120','120']])
    cert = issue(req)
    need(len(req['rows'])==n and req['faults']==1)
    for i,vec in enumerate(req['rows']):
        a,b,x,y=map(R,vec)
        t=R(200*i,n-1)
        r=(x+y)/2
        need(a==t-dt and b==t+dt and y-r==r*p+d and (r*100).denominator==1 and 0<=r<=400)
    need(verify(req,cert) and cert['status']=='ambiguous')
if __name__=='__main__':
    separation(list(map(R,'0 1 36.4 94.9 159.8 199 200'.split())))
    separation([R(20*i) for i in range(11)])
    print('seven and uniform eleven verified')
    six()
    for n in range(7,11):equal(n)
    print('equal-spacing failures verified at 7 through 10')
