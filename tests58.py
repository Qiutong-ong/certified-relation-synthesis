from polynomial import *
from audit58 import check
from random import Random
from copy import deepcopy
from bound import verify
from poly_proof import prove
def run():
    rng=Random(5721)
    need(verify())
    for n in range(2,9):
        prove(n)
        for k in range(4):
            X=nodes(n)
            # First d(k+1)-1 readings shared; final group has k replies
            # from T and k from the matching lower-degree law.
            for i in [None,n]:
                calls=[]
                def adversary(t):
                    j=len(calls);calls.append(t)
                    if j<(n+1)*(k+1)-1:return shared(n,t)[0]
                    return law(n,n if j<len(X)*(k+1)+k-1 else i,t)
                c=solve(n,k,adversary)
                need(len(calls)==len(X)*(k+1)+k and c['family']==('positive' if i is None else 'absent'))
                need(check(c,c['trace']))
                fake=deepcopy(c);fake['hull'][0]='wrong'
                need(not check(fake,c['trace']))
            for sign,f in enumerate(('absent','negative','positive')):
                coeff=[F(rng.randrange(-100,101),13) for _ in range(n)]
                amp=[0,-1,1][sign];idx=set(rng.sample(range(len(X)*(k+1)),k));ii=[]
                def instrument(t):
                    j=len(ii);ii.append(t)
                    if j in idx:return F(10000)
                    return amp*T(n,t)+sum(z*t**a for a,z in enumerate(coeff))+F(rng.choice([-49,49]),100)
                c=solve(n,k,instrument)
                need(c['family']==f and F(c['hull'][0])<=amp<=F(c['hull'][1]) and check(c,c['trace']))
            print(n,k,len(calls),flush=True)
if __name__=='__main__':run()
