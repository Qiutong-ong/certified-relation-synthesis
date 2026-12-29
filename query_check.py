from regression import cases,issue,F,verify,P
from audit import need
if __name__=='__main__':
    old=returned=misses=0
    widths=[]
    for req,name,truth in cases()['query_bad']:
        y=F(str(truth[0]))*10**6
        a,b=issue(req)['outputs'][0]
        old+=int(not a<=y<=b)
        lo,hi=map(F,req['queries'][0])
        budget=F('.40')*(1+P)
        req['queries']=[[str(lo-budget),str(hi+budget)]]
        req['faults']=2
        c=issue(req)
        need(verify(req,c))
        if c['outputs'][0]:
            a,b=c['outputs'][0]
            returned+=1
            widths.append(b-a)
            misses+=int(not a<=y<=b)
    print('old misses, returned, new misses, mean width',old,returned,misses,sum(widths)/returned/1e6)
    need(old==134 and misses==0)
