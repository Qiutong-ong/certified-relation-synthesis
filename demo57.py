from minimax import *
from adaptive import FIRST,schedule,certify
from replay57 import check
from copy import deepcopy
import json
def decimal(y):return f'{float(y):.2f}'
def adversarial():
    def policy(h):
        return FIRST[len(h)] if len(h)<9 else schedule([decimal(y) for t,y in h[:9]])[0]
    i,h=defeat(policy)
    first=[decimal(y) for t,y in h[:9]]
    plan=schedule(first)
    need(len(plan)==2 and plan[0]==h[-1][0])
    for law in (3,i):
        raw=dict(first=first,extra=[decimal(h[-1][1]),decimal(response(law,F(plan[1])))],query=['120']*5)
        out=certify(raw)
        need(out['certificate']['families']==['PT385' if law==3 else 'affine'])
        print(raw,plan,out['certificate']['families'],out['certificate']['outputs'])
        fake=deepcopy(out);fake['extra_setpoints'][0]=99;need(not check(raw,fake))
        fake=deepcopy(out);fake['certificate']['outputs'][0][0]+=1;need(not check(raw,fake))
if __name__=='__main__':adversarial()

def tenth():
    first=['95.25','95.09','95.09']+['131.49']*3+['167.17']*2+['167.63']
    need(schedule(first)==[200])
    for last,f in [('167.06','PT385'),('167.63','affine')]:
        out=certify(dict(first=first,extra=[last],query=['120']*5))
        need(out['certificate']['families']==[f])
        print('ten',f,last)
if __name__=='__main__':tenth()
