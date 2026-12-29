"""Three-fault adaptive RTD calibration. Query protection uses seven same-temperature readings."""
from adaptive import row
from robust import reduce_group
from crs55 import issue
from polynomial import demands
from audit import branches,verify,need,canonical,R
from replay57 import read,window
import json,sys

FIRST=[0]*4+[100]*4+[200]*4
def run(sensor,query):
    hist=[]
    def take(t):
        val=sensor(t);row(t,val);hist.append([t,val])
    for t in FIRST:take(t)
    y,e=reduce_group(query,3)
    while True:
        req=dict(rows=[row(t,v) for t,v in hist],faults=3,queries=[[str(y-e),str(y+e)]])
        c=issue(req)
        if c['status']=='inconsistent':raise ValueError('no feasible family')
        if c['status']=='unique':break
        need(len(hist)<15)
        parts=[(item['family'],tuple(sum(hist[i][0]==t for i in item['drop']) for t in (0,100,200))) for item in c['components']]
        ds=demands(parts,[sum(z==t for z,_ in hist) for t in (0,100,200)])
        need(max(ds)>0)
        take(100*ds.index(max(ds)))
    record=dict(trace=hist,query=query,certificate=c)
    need(check(record,hist,query))
    return record

def check(rec,hist,query):
    try:
        need(canonical(rec['trace'])==canonical(hist) and canonical(query)==canonical(rec['query']))
        need(len(query)==7 and 12<=len(hist)<=15 and all(type(t)==int and t in (0,100,200) for t,v in hist))
        need([t for t,v in hist[:12]]==FIRST)
        rows=[window(t,read(v)) for t,v in hist]
        for n in range(12,len(rows)):
            poss=list(branches(dict(rows=rows[:n],faults=3)))
            by={}
            for drops,name,_ in poss:
                x=by.setdefault(name,[0]*3)
                for j in range(3):x[j]=max(x[j],sum(hist[i][0]==j*100 for i in drops))
            need(len(by)>1)
            d=[]
            for j in range(3):
                counts=sorted(v[j] for v in by.values())
                d.append(sum(counts[-2:])+1-sum(t==j*100 for t,v in hist[:n]))
            need(max(d)>0 and hist[n][0]==100*d.index(max(d)))
        req=dict(rows=rows,faults=3,queries=[window(0,sorted(map(read,query))[3])[2:]])
        need(verify(req,rec['certificate']) and rec['certificate']['status']=='unique')
        return True
    except (ValueError,KeyError,TypeError,IndexError,ZeroDivisionError,OverflowError):return False
if __name__=='__main__':
    def sensor(t):
        print('Setpoint',t,'C, enter ohms or NA',file=sys.stderr)
        return input().strip()
    print(json.dumps(run(sensor,sys.argv[1:]),indent=2))
