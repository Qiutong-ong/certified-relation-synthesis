from itertools import product,combinations
def explore(k,d,extra):
    # Omitted coordinates combined into one. This only adds compatibility.
    N=[k+1+i for i in extra]+[k+1]
    V=[v+(k-sum(v),) for v in product(range(k+1),repeat=d) if sum(v)<=k]
    def ok(x,y):return any(a+b>=n for a,b,n in zip(x,y,N))
    def meet(e,b):return all(f==g or ok(x,y) for f,x in e[:2] for g,y in b[:2])
    E=[[((f,x),(g,y),x[i]+y[i]-N[i]+1) for f,g in combinations(range(3),2) for x in V for y in V if x[i]+y[i]>=N[i]] for i in range(d)]
    def rec(S):
        if len(S)==d:yield tuple(e[2] for e in S);return
        for e in E[len(S)]:
            if all(meet(e,s) for s in S):yield from rec(S+[e])
    return set(rec([]))
if __name__=='__main__':
 for k in [1,2,3]:
    for n in range(1,k+2):print(k,n,explore(k,n,[0]*n))
 print(explore(3,2,[1,0]))

def verify():
    for k in (1,2,3):
        for n in range(1,k+2):
            choices=explore(k,n,[0]*n)
            if n==k+1 and choices:raise ArithmeticError('too many coordinates')
            for v in choices:
                if sum(v)>k and not (k==3 and len(v)==2):raise ArithmeticError(v)
    if explore(3,2,[1,0])!={(1,1)}:raise ArithmeticError('residual budget')
    return True
if __name__=='__main__':print('verified',verify())
