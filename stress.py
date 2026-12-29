"""Test the seven-point field contract, including wrong readings and forged outputs."""
import random,copy
from crs55 import issue,field,point,NAMES
from design import F,PLAN,U,P,D,witness,check
from audit import verify,curve
rng=random.Random(55001)
def display(r,side):
    low= -(-100*(r-D)/(1+P)//1)
    high= 100*(r+D)/(1-P)//1
    check(high>=low)
    z=F([low,high,rng.randint(low,high)][side],100)
    check(abs(z-r)<=P*z+D)
    return z
def tests():
    total=mut=0
    for k,name in enumerate(NAMES):
        for j in range(12):
            if k<2:
                g=[F(95),F(105),F(rng.randrange(9500,10501),100)][j%3]
                def function(t):return g*curve(name,t)
            else:
                m=[F('.3'),F('.5'),F(rng.randrange(300,501),1000)][j%3]
                b=[F(85),F(115),F(rng.randrange(8500,11501),100)][j//4]
                def function(t):return m*t+b
            readings=[display(function(t+(-1)**(i+j)*U),(i+j)%3) for i,t in enumerate(PLAN)]
            tq=F(rng.randint(100,19900),100)
            v=display(function(tq),j%3)
            query=[str(v-P*v-D),str(v+P*v+D)]
            for index in range(7):
                for replacement in (None,F(0),F(400),F(rng.randint(9300,18000),100)):
                    values=readings.copy()
                    values[index]=replacement
                    req=dict(rows=field(values),queries=[query],faults=1)
                    rec=issue(req)
                    check(rec['families']==[name] and verify(req,rec))
                    lo,hi=rec['outputs'][0]
                    check(lo<=tq*1000000<=hi)
                    total+=1
                    tamper=copy.deepcopy(rec)
                    tamper['outputs'][0][rng.randrange(2)]+=rng.choice([-1,1])
                    check(not verify(req,tamper));mut+=1
            print(name,j+1,total,'verified',flush=True)
    print('verified',total,'single-fault tests, rejected',mut,'altered endpoints')
    for n in range(7,11):
        z=witness(n)
        req=dict(rows=[point(F(i*200,n-1),U,v,P*F(v)+D) for i,v in enumerate(z['readings'])],faults=1,queries=[['120','120']])
        rec=issue(req)
        check(verify(req,rec) and rec['status']=='ambiguous' and rec['outputs']==[None])
        print('equal spacing',n,rec['families'])
    req=dict(rows=field([F(round(10000*curve('PT385',t)),100) for t in PLAN]),
             faults=1,queries=[['119.932','120.068']])
    rec=issue(req)
    check(rec['status']=='unique' and verify(req,rec))
    for key,x in [('families',['PT392']),('components',[]),('request_sha256',''),('outputs',[None]),('status','ambiguous')]:
        check(not verify(req,{**rec,key:x}))
    bad=copy.deepcopy(req);bad['rows'][0][0]='0';check(not verify(bad,rec))
    print('additional record alterations rejected',6)
if __name__=='__main__':tests()
