from random import Random
from fractions import Fraction as F
from test59 import example
from bands59 import solve, bands, EPS
from verify59 import replay
from polynomial import T
from audit import need
rng=Random(591)
spec={str(i):(F(2*i-1),F(2*i-1)+F(1,4)) for i in range(1,100)}
spec['0']=(-F(1,4),F(0))
if __name__=='__main__':
    example(8,8,100,spec)
    for n,k in ((2,4),(5,4),(8,8)):
        for label in ('0','1','50','99'):
            for a in (*spec[label],sum(spec[label])/2):
                faults=set(rng.sample(range((n+1)*(k+1)),k))
                seq=[]
                def read(x):
                    j=len(seq);seq.append(x)
                    return a*T(n,x)+3*x**(n-1)-7+(1000 if j in faults else rng.choice((-EPS,EPS)))
                c=solve(n,k,read,spec)
                need(c['family']==label and any(F(l)<=a<=F(h) for l,h in c['intervals']))
                need(replay(n,k,spec,c['trace'],c))
    try:bands({'a':[0,0],'b':['.98',1]},2)
    except ValueError:pass
    else:raise AssertionError('touching uncertainty must not pass')
    print('36 mixed cases passed, touching uncertainty rejected')
