from curvature60 import plans,classify
from replay60 import curvature
from fielddata import Q,runs
from audit import need
from collections import Counter
from itertools import product,combinations
import json
def check():
    cost,ps=plans(range(1,21))
    out={'cost':str(cost),'ties':ps}
    for s in [ps[0],(1,5,9,12,16,20)]:
        a=[]
        for run in runs:
            data={i:run[i-1] for i in s}
            e=Q('.0005')
            full=curvature(data,e,0)
            hull=curvature(data,e,2)
            need(full is not None and hull[1]<-e/Q(".49"))
            count=Counter()
            for i,v in product(s,map(Q,('-.01','-.0005','.0005','.01'))):
                d={**data,i:data[i]+v}
                label,b=classify(d,e)
                need(b==curvature(d,e,1))
                need(b[1]<-e/Q(".49"))
                count[label]+=1
            a.append(dict(feasible=bool(full),all_fault_upper=float(hull[1]),cases=dict(count)))
        out[str(s)]=a
    return out
if __name__=='__main__':print(json.dumps(check()))
