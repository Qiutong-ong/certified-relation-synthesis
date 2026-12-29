from thermo59 import run
from replay_thermo59 import verify
from minimax import compatible,lower,response,shared,need,F
from proof import gaps
from demo57 import decimal
from copy import deepcopy
from random import Random
from audit import curve
rng=Random(590)
def test(k):
    X=[]
    for i in (0,3):
        trace=[]
        def sensor(t):
            j=len(trace)
            if j<3*k+2:y=shared(F(t))[0]
            else:y=response(0 if j<4*k+2 else i,F(t))
            v=decimal(y);trace.append([t,v]);return v
        query=['NA']*k+['120']*(k+1)
        c=run(sensor,query,k)
        need(len(trace)==4*k+3 and c['family']==('affine' if i==0 else 'PT385'))
        need(sum(not compatible(i,F(t),F(y)) for t,y in trace)<=k)
        X.append(trace[:-1])
        fake=deepcopy(c);fake['microdegrees'][0]+=1
        need(not verify(k,trace,query,fake))
    need(X[0]==X[1])
    print(k,6*k+3,4*k+3,flush=True)
if __name__=='__main__':
    lower();need(min(gaps(F('.08'),F('.08')))>0)
    for k in (0,1,2,3,4,5,8,12,20):test(k)
    for k in range(6):
        for name in ('PT385','PT392','affine'):
            def fn(t):return 100*curve(name,t) if name!='affine' else F('.4')*t+100
            seen=[]
            bad=set(rng.sample(range(3*k+3),k))
            def read(t):
                j=len(seen);seen.append(t)
                return '400' if j in bad else decimal(fn(F(t)+rng.choice((-1,1))*F('.08')))
            c=run(read,['0']*k+[decimal(fn(F(50)))]*(k+1),k)
            l,h=c['microdegrees']
            need(c['family']==name and l<=50000000<=h)
    print('18 mixed cases passed')
