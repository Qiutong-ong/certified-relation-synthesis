"""Analytic reduction of the one-fault experiment to exact interval checks."""
from fractions import Fraction as F
from itertools import combinations as choose, combinations_with_replacement as tuples
import json
P=F('0.00015')
D=F('.05')
U=F('.04')
A=(F('.0039083'), F('.0039827'))
B=(F('.0000005775'),F('.0000005875'))
C=(F('4.183e-12'),F('4.171e-12'))
def q(k,t):
    return 1+A[k]*t-B[k]*t*t-C[k]*min(t,0)**3*(t-100)
def check(x):
    if not x:raise ArithmeticError('certificate invalid')
def band(k,t,floor=D):
    # Reading compatible with PT(k), normalized to 95 ohms, then
    # resistance compatible with this same reading on the second device.
    return ((95*q(k,t-U)-floor)*(1-P)/(1+P)-floor,
            (95*q(k,t+U)+floor)*(1+P)/(1-P)+floor)
def margin(s):
    # Existence of a common resistance display for each row, after applying
    # both error budgets and eliminating intercept, or unknown gain.
    gaps=[]
    for k in (0,1):
        z={t:band(k,t) for t in s}
        low=max((z[j][0]-z[i][1])/(j-i+2*U) for i,j in choose(s,2))
        high=min((z[j][1]-z[i][0])/(j-i-2*U) for i,j in choose(s,2))
        gaps.append(low-high)
        if not k:
            gaps.append(max(z[i][0]/q(1,i+U) for i in s)-min(z[i][1]/q(1,i-U) for i in s))
    return gaps
def upper(plan):
    return [min(v) for v in zip(*(margin(s) for s in choose(plan,len(plan)-2)))]
# Shrink the absolute budget so a common continuous display can be rounded
# to the nearest 0.01 ohm without exceeding the actual accuracy contract.
FLOOR=D-(1+P)/200
def line(a,b):
    # At the two ends of the span, the affine upper envelope is attained
    # at the temperature t-U. Concavity then covers the full span.
    h1=band(0,a,FLOOR)[1];h2=band(0,b,FLOOR)[1]
    m=(h2-h1)/(b-a);c=h1-m*(a-U)
    check(F('.3')<=m<=F('.5') and 85<=c<=115)
    return m,c
def covers(m,c,a,b):
    # For t in [a,b], bound L(t) above by omitting the negative quartic
    # correction. Minimize line(t+U)-L(t) at the clipped quadratic vertex.
    z=(1-P)/(1+P)
    x=max(a,min(b,U+(95*z*A[0]-m)/(190*z*B[0])))
    return m*(x+U)+c>=z*(95*(1+A[0]*(x-U)-B[0]*(x-U)**2)-FLOOR)-FLOOR
def lower(w=5,edge=70):
    for a,b in [(0,200-edge),(edge,200)]:
        check(covers(*line(a,b),a,b))
    # Otherwise exactly three points in each tail. A mask marks each
    # entire bin on which a single affine can share displays with PT385.
    masks={}
    for a in range(0,edge,w):
        for r in range(200-edge,200,w):
            b=r+w
            m,c=line(a,b)
            masks[a,r]=sum(1<<(i//w) for i in range(a,b,w) if covers(m,c,i,i+w))
    L=list(tuples(range(0,edge,w),3))
    R=list(tuples(range(200-edge,200,w),3))
    n=0
    for l in L:
        for r in R:
            xs=l+r
            for i,j in ((0,3),(2,5),(1,4),(0,4),(1,5),(0,5)):
                bits=masks[xs[i],xs[j]]
                if sum((bits>>(x//w))&1 for x in xs)>=4:break
            else:raise ArithmeticError(('unproved',xs))
            n+=1
    return n
PLAN=tuple(map(F,'0 1 36.4 94.9 159.8 199 200'.split()))
if __name__=='__main__':
    gaps=upper(PLAN)
    print('strict gaps (385/affine,385/392,392/affine)',list(map(float,gaps)))
    check(min(gaps)>0)
    for n in range(7,12):
        s=[F(200*i,n-1) for i in range(n)]
        gaps=upper(s)
        print('equal spacing',n,list(map(float,gaps)))
        if n==11:check(min(gaps)>0)
    print('continuous six-point lower bound, split cases',lower())
def witness(n):
    s=[F(200*i,n-1) for i in range(n)]
    # Use the middle n-2 displays for both laws. Intersect on the
    # actual hundredth-ohm grid and construct one shared affine model.
    t=s[1:-1]
    lo=[-(-(95*q(0,a-U)-D)*100/(1+P)//1)/F(100)*(1-P)-D for a in t]
    hi=[((95*q(0,a+U)+D)*100/(1-P)//1)/F(100)*(1+P)+D for a in t]
    l=max((lo[y]-hi[x])/(t[y]-t[x]+2*U) for x,y in choose(range(n-2),2))
    h=min((hi[y]-lo[x])/(t[y]-t[x]-2*U) for x,y in choose(range(n-2),2))
    check(l<=h)
    m=(l+h)/2
    c=max(a-m*(r+U) for a,r in zip(lo,t))
    check(F('.3')<=m<=F('.5') and 85<=c<=115)
    readings=[]
    for i,t in enumerate(s):
        x=(95*q(0,t-U)-D)/(1+P),(95*q(0,t+U)+D)/(1-P)
        y=(m*(t-U)+c-D)/(1+P),(m*(t+U)+c+D)/(1-P)
        v=max(x[0],y[0]) if 0<i<n-1 else (x if i==0 else y)[0]
        r=F(-(-v*100//1),100)
        readings.append(r)
        check(i==n-1 or x[0]<=r<=x[1])
        check(i==0 or y[0]<=r<=y[1])
    return dict(n=n,slope=str(m),intercept=str(c),readings=list(map(str,readings)))
if __name__=='__main__':
    for n in range(7,11):print(witness(n))
