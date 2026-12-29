from thermo58 import run,check
from minimax import response,shared,need,lower
from demo57 import decimal
from fractions import Fraction as F
from copy import deepcopy
from proof import gaps
lower();need(min(gaps(F('.08'),F('.08')))>0)
for f in (3,0):
    ts=[]
    def hard(t):
        i=len(ts);ts.append(t)
        if i<11:return decimal(shared(F(t))[0])
        return decimal(response(0 if i<14 else f,F(t)))
    rec=run(hard,['NA','0','400']+['120']*4)
    print(ts,rec['certificate']['families'],rec['certificate']['outputs'],flush=True)
    need(len(ts)==15 and rec['certificate']['families']==['PT385' if f==3 else 'affine'])
    fake=deepcopy(rec);fake['trace'][-1][0]=0
    need(not check(fake,rec['trace'],rec['query']))
