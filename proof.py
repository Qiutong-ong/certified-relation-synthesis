"""Independent checks of the reduced three-position experiment."""
from audit import curve,need,R
from itertools import combinations
def gaps(d,u):
    result=[]
    for f in ('PT385','PT392'):
        p=R(3,20000)
        pts=[0,100,200]
        lo={t:(95*curve(f,t-u)-d)*(1-p)/(1+p)-d for t in pts}
        hi={t:(95*curve(f,t+u)+d)*(1+p)/(1-p)+d for t in pts}
        result.append(max((lo[y]-hi[x])/(y-x+2*u) for x,y in combinations(pts,2))-
                      min((hi[y]-lo[x])/(y-x-2*u) for x,y in combinations(pts,2)))
        if f=='PT385':
            result.append(max(lo[t]/curve('PT392',t+u) for t in pts)-
                          min(hi[t]/curve('PT392',t-u) for t in pts))
    return result
if __name__=='__main__':
    for d in ('.050','.051','.055','.060','.070','.080'):
        for u in ('.04','.05','.08'):
            z=gaps(R(d),R(u))
            need(min(z)>0)
            print(d,u,*map(float,z))
