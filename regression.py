from crs55 import *
from audit import verify,curve
import random
rng=random.Random(261218)
def make(f,plan,mode='random',fault='none',nq=1):
    if f<2:
        g=F(rng.randint(9500,10500),100)
        if mode=='edge':g=rng.choice([F(95),F(105)])
        fun=lambda t:g*curve(NAMES[f],t)
    else:
        m=F(rng.randint(300,500),1000);b=F(rng.randint(8500,11500),100)
        if mode=='edge':m=rng.choice([F('.3'),F('.5')]);b=rng.choice([F(85),F(115)])
        fun=lambda t:m*t+b
    def disp(z,i):
        lo=-(-100*(z-D)/(1+P)//1);hi=100*(z+D)/(1-P)//1
        return F((rng.choice([lo,hi]) if mode=='edge' else rng.randint(lo,hi)),100)
    vals=[disp(fun(t+(rng.choice([-U,U]) if mode=='edge' else U*F(rng.randint(-100,100),100))),i) for i,t in enumerate(plan)]
    if fault!='none':
        i=rng.randrange(len(vals))
        if fault=='missing':vals[i]=None
        elif fault=='gross':vals[i]=rng.choice([F(0),F(400)])
        elif fault=='stealth':vals[i]=max(F(0), vals[i]+F(rng.choice([-1,1])*rng.randint(8,60),100))
        elif fault=='two':
            vals[i]=F(0); vals[(i+1)%len(vals)]=F(400)
    rows=[point(t,U,1,0) if v is None else list(map(str,(t-U,t+U,max(0,v-D-P*v),v+D+P*v))) for t,v in zip(plan,vals)]
    truth=[F(rng.randint(0,20000),100) for _ in range(nq)]
    qs=[]
    for i,t in enumerate(truth):
        v=disp(fun(t),i);qs.append(list(map(str,(v-D-P*v,v+D+P*v))))
    return dict(rows=rows,faults=1,queries=qs),NAMES[f],list(map(float,truth))
def cases():
    _=[make(f,PLAN,mode,fault) for f in range(3) for mode in ['random','edge'] for fault in ['none','gross','stealth']]
    scenarios={}
    cases=[make(f,PLAN,'random','two') for f in range(3) for i in range(30)]
    scenarios['two_gross']=cases
    cases=[]
    for f in range(3):
        for i in range(50):
            req,name,truth=make(f,PLAN,'random','none')
            for j in rng.sample(range(7),2):
                d=F(rng.choice([-1,1])*rng.randint(8,25),100)
                req['rows'][j][2]=str(max(F(0),F(req['rows'][j][2])+d));req['rows'][j][3]=str(max(F(0),F(req['rows'][j][3])+d))
            cases.append((req,name,truth))
    scenarios['two_subtle_perturbations']=cases
    cases=[]
    for f in range(3):
        for i in range(50):
            req,name,truth=make(f,PLAN,'random','none')
            d=F(rng.choice([-1,1])*rng.randint(10,40),100)
            req['queries'][0]=[str(F(x)+d) for x in req['queries'][0]]
            cases.append((req,name,truth))
    scenarios['query_bad']=cases

    return scenarios
if __name__=='__main__':
    for label,group in cases().items():
        if label=='query_bad':continue
        old=[];miss=[];ret=0;fixed=0; widths=[]
        for i,(req,name,truth) in enumerate(group):
            y=F(str(truth[0]))*10**6
            r=issue(req)['outputs'][0]
            if r and not r[0]<=y<=r[1]:old.append(i)
            req['faults']=2
            cert=issue(req)
            assert verify(req,cert) and name in cert['families']
            z=cert['outputs'][0]
            if z:
                ret+=1; widths.append(z[1]-z[0])
                if not z[0]<=y<=z[1]:miss.append(i)
                elif i in old:fixed+=1
        print(label,len(group),old,ret,miss,fixed,sum(widths)/max(1,ret)/1e6,flush=True)
        assert not miss and len(old)==(5 if label.startswith('two_subtle') else 0)
