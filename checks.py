from fractions import Fraction as F
from itertools import combinations
from crs55 import point,issue,NAMES
from audit import curve,verify,verify_batch,need
from robust import certify
from copy import deepcopy
from random import Random
import json
def edges():
    n=0
    for name in NAMES:
        for g in (95,100,105):
            def law(t):return g*curve(name,t) if name!='affine' else g+F('.4')*t
            rows=[point(t,0,law(F(t)),0) for t in (0,100,200)]
            for b in (-40,0,210):
                for offset in (-10,-1,0,1,10):
                    t=b+F(offset,10**7)
                    req=dict(rows=rows,faults=0,queries=[[str(law(t))]*2])
                    c=issue(req)
                    expect=[t*10**6//1,-(-t*10**6//1)] if -40<=t<=210 else None
                    need(c['outputs']==[expect] and verify(req,c));n+=1
                    if expect:
                        fake=deepcopy(c);fake['outputs'][0][0]-=1
                        need(not verify(req,fake))
    print('edge cases',n)
def batches():
    rng=Random(5601);n=0
    for k in (1,2):
        for name in NAMES:
            for g in (95,100,105):
                def law(t):return g*curve(name,t) if name!='affine' else g+F('.4')*t
                for broken in combinations(range(2*k+1),k):
                    for sign in (-1,1):
                        groups=[]
                        for i,t in enumerate((0,100,200,52)):
                            group=[]
                            for j in range(2*k+1):
                                real=law(F(t)+(sign*F('.08') if i<3 else 0))
                                low=-(-(real-F('.08'))*100/F('1.00015')//1)
                                high=(real+F('.08'))*100/F('.99985')//1
                                cent=low if sign<0 else high
                                group.append(rng.choice(['NA','0','400',str(F(cent,100)+F('.25'))]) if j in broken else str(F(cent,100)))
                            groups.append(group)
                        data=dict(groups=groups,faults=k);out=certify(data)
                        c=out['certificate'];lo,hi=c['outputs'][0]
                        need(c['families']==[name] and lo<=52000000<=hi)
                        fake=deepcopy(data);fake['groups'][0][0]='1'
                        need(not verify_batch(fake,out))
                        c['outputs'][0][1]+=1
                        need(not verify_batch(data,out));n+=1
    print('protected batches',n)
if __name__=='__main__':
    edges();batches()
