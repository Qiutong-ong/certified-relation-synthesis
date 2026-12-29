from bands59 import *
from verify59 import replay
from polynomial import T,law,shared
from audit import need
import copy
def example(n,k,m,spec=None):
    X=nodes(n);d=len(X)
    if spec is None:spec={str(i):[i,i] for i in range(m)}
    prefix={t:shared(n,t)[0] for t in X}
    prefixes=[]
    for truth in (0,1):
        log=[]
        def ask(t):
            i=len(log)
            y=prefix[t] if i<d*(k+1)-1 else law(n,n if i<d*(k+1)+k-1 or not truth else None,t)
            log.append([X.index(t),str(y)])
            return y
        result=solve(n,k,ask,spec)
        need(len(log)==d*(k+1)+k and result['family']==str(truth))
        need(sum(abs(F(y)-law(n,None if truth else n,X[i]))>EPS for i,y in log)<=k)
        prefixes.append(log[:-1])
        need(replay(n,k,spec,log,result))
        fake=copy.deepcopy(result);fake['intervals'][0][0]='42'
        need(not replay(n,k,spec,log,fake))
    need(prefixes[0]==prefixes[1])
    print('pair',n,k,m,len(log),flush=True)
if __name__=='__main__':
    for k in (0,1,2,3,4,5,8):example(2,k,4)
    for n in range(3,9):example(n,4,10)
    example(8,8,100)
