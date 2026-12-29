from adaptive import FIRST,schedule,certify
from minimax import response,need,F,defeat
from audit import curve
from robust import certify as fixed
from demo57 import decimal
from random import Random
from time import perf_counter
from collections import Counter
from statistics import mean,median
from replay57 import check
from copy import deepcopy

def measure():
    rng=Random(5729)
    def display(z):
        lo=-(-(z-F('.08'))*100/F('1.00015')//1)
        hi=(z+F('.08'))*100/F('.99985')//1
        return decimal(F(rng.choice([lo,hi,rng.randint(lo,hi)]),100))
    rec=[]
    for k,f in enumerate(['PT385','PT392','affine']):
        for j in range(12):
            g=F(rng.choice([9500,10500,rng.randint(9500,10500)]),100)
            a=F(rng.choice([300,500,rng.randint(300,500)]),1000)
            b=F(rng.choice([8500,11500,rng.randint(8500,11500)]),100)
            def fn(t):return g*curve(f,t) if k<2 else a*t+b
            truth=F(rng.randint(100,19900),100)
            groups=[[display(fn(F(t)+rng.choice([-1,1])*F('.08'))) for _ in range(5)] for t in [0,100,200]]
            query=[display(fn(truth)) for _ in range(5)]
            query[1]=None;query[3]='250'
            for i in rng.sample(range(9),j%3):
                y=groups[i//3][i%3]
                groups[i//3][i%3]=rng.choice(['NA','400',decimal(F(y)+F('.20'))])
            start=perf_counter()
            old=fixed(dict(groups=groups+[query],faults=2))['certificate']
            t0=perf_counter()-start
            first=sum([q[:3] for q in groups],[])
            start=perf_counter()
            plan=schedule(first)
            extra=[groups[t//100][3+plan[:i].count(t)] for i,t in enumerate(plan)]
            raw=dict(first=first,extra=extra,query=query)
            out=certify(raw);new=out['certificate']
            t1=perf_counter()-start
            for v in (old,new):
                need(v['families']==[f])
                l,h=v['outputs'][0];need(l<=truth*1000000<=h)
            widths=[(v['outputs'][0][1]-v['outputs'][0][0])/1e6 for v in (old,new)]
            rec.append((9+len(extra),*widths,t0,t1))
        print(f,len(rec),flush=True)
    print('counts',Counter(r[0] for r in rec))
    print('mean n, old/new mean widths C',*[mean(x) for x in list(zip(*rec))[:3]])
    print('median old/new seconds',*[median(x) for x in list(zip(*rec))[3:]])
if __name__=='__main__':measure()
