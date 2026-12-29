"""Continuous lower certificate by exact Bernstein subdivision."""
from polynomial import *
def mul(a,b):
    c=[F(0)]*(len(a)+len(b)-1)
    for i,r in enumerate(a):
        for j,s in enumerate(b):c[i+j]+=r*s
    return c
def polynomials(n):
    a,b=[F(1)],[F(0),F(1)]
    for _ in range(1,n):
        c=[F(0)]+[2*y for y in b]
        for j,x in enumerate(a):c[j]-=x
        a,b=b,c
    yield b
    for i in range(n+1):
        p=[F(2**(n-1))]
        for j,x in enumerate(nodes(n)):
            if j!=i:p=mul(p,[-x,1])
        need(b[-1]==p[-1]==2**(n-1))
        yield [(x-y)/(10 if n<=6 else 20) for x,y in zip(b,p)]
def bern(c,l,h):
    n=len(c)-1
    a=[(h-l)**i*sum(c[j]*comb(j,i)*l**(j-i) for j in range(i,n+1)) for i in range(n+1)]
    return [sum(a[i]*F(comb(j,i),comb(n,i)) for i in range(j+1)) for j in range(n+1)]
def bound(ps,l,h,depth=0):
    B=list(zip(*(bern(p,l,h) for p in ps)))
    if all(max(row)-min(row)<=2*EPS for row in B):return 1
    need(depth<12)
    return bound(ps,l,(l+h)/2,depth+1)+bound(ps,(l+h)/2,h,depth+1)
def prove(n):
    X=nodes(n);W=weights(n)
    need(2*EPS*sum(map(abs,W))<1)
    ps=list(polynomials(n))
    for p,i in zip(ps,[None,*range(n+1)]):
        for x in X:need(sum(c*x**j for j,c in enumerate(p))==law(n,i,x))
    cuts=[F(-1)]+[(x+y)/2 for x,y in zip(X,X[1:])]+[F(1)]
    return sum(bound(ps[:j+1]+ps[j+2:],a,b) for j,(a,b) in enumerate(zip(cuts,cuts[1:])))
if __name__=='__main__':
    for n in range(2,9):print(n,prove(n),float(2*EPS*sum(map(abs,weights(n)))))
