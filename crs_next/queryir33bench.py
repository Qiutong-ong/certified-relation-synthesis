"""Query-only real tasks and diverse-kernel stress replay, paired dev24 reference."""
import json,sys,time
from pathlib import Path
from copy import deepcopy
import numpy as np
from threadpoolctl import threadpool_limits
from crs_next.relationirbench import panel,timed
from crs_v05 import solve,SplitLawSpace,propose_geometry_family,predict_geometry_family
from crs_v05.relationir32_reference import predict_geometry_family as old_predict
from crs_v05.relationir import _TaskGeometry
from crs_v05.metricspace import MetricModel,MetricResult
from crs_v05.placedkernel import PlacedModel
from crs_v05.conditionedkernel import ConditionedModel

def stream(name,x,ys,seed):
    rng=np.random.default_rng(seed);a,b,c,d=np.array_split(rng.permutation(len(x)),4);s=SplitLawSpace([str(i) for i in range(x.shape[1])])
    for i,block in enumerate((a,b)):
        tr,va,te=np.array_split(block[:120],3)
        if len(tr)<8 or ys[i][te].std()==0:continue
        zz=x[tr]-x[tr].mean(0);r=ys[i][tr]-ys[i][tr].mean();score=np.abs(zz.T@r)/np.maximum(np.linalg.norm(zz,axis=0),1e-12)
        ports=tuple(map(int,np.sort(np.argsort(-score,kind='stable')[:min(12,x.shape[1])])));m=solve(x[tr][:,ports],ys[i][tr],x[va][:,ports],ys[i][va],mode='stable');s.remember_ports(m,ports,x[te],ys[i][te],max_error=1.)
    rows=[]
    for block in (c,d):
        for n in (16,32,64,128):
            tr,te=block[:n],block[n:]
            if len(tr)!=n or len(te)<8 or ys[2][te].std()==0:continue
            X,y,T=x[tr],ys[2][tr],x[te];o=propose_geometry_family(s,X,y)
            def check(o,mode):
                (a,b),ts=timed(lambda:old_predict(o,T),lambda:predict_geometry_family(o,T,share_query=True),rng,9)
                default=predict_geometry_family(o,T)
                for k in a:
                    np.testing.assert_array_equal(a[k],b[k]);np.testing.assert_array_equal(a[k],default[k])
                rows.append(dict(dataset=name,seed=seed,labels=n,mode=mode,old=ts[0],new=ts[1],maxdiff=0,query_rows=len(T),routes={k:v.route for k,v in o.items()}))
            check(o,'selected')
            if n==32 and s.laws:
                task=_TaskGeometry(s,X,y,dict(seed=431,groups=None,chronological=False,use_history=True));a=task.anchor
                if not task.trace['laws']:continue
                o={}
                for k,kind,g in [('m0','metric',(0.,.5)),('m1','metric',(1.,2.)),('p','placed',(1.,.5)),('c','conditioned',(1.,2.))]:
                    cls={'metric':MetricModel,'placed':PlacedModel,'conditioned':ConditionedModel}[kind];m=cls(deepcopy(a.model),deepcopy(task.refit(kind,g)),2,.6);o[k]=MetricResult(m,kind,.6,(),a)
                check(o,'forced_diverse')
    return dict(name=name,seed=seed,rows=rows)
if __name__=='__main__':
    p=Path(sys.argv[1]);out=[]
    with threadpool_limits(limits=1):
        for name,x,ys in panel():
            for seed in map(int,sys.argv[2:] or ['3301','3302']):
                o=stream(name,x,ys,seed);out.append(o);p.write_text(json.dumps(out,indent=2,allow_nan=False));print(name,seed,len(o['rows']),flush=True)
