"""SECA.31: task-scoped family replay on real observations."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.datasets import load_digits,load_breast_cancer,load_wine,load_diabetes
from crs_v05 import solve
from crs_v05 import splitspace as ss
from crs_v05.metricspace import propose_metric
from crs_next.splitimagebench import tasks as photos

def panel():
    d=load_digits();x=d.data;yield 'digits',x[:,:48],[x[:,50],x[:,53],x[:,58]]
    d=load_breast_cancer();x=d.data;yield 'wdbc',x[:,:28],[x[:,28],x[:,29],d.target.astype(float)]
    d=load_wine();x=d.data;yield 'wine',x[:,:8],[x[:,8],x[:,9],x[:,10]]
    d=load_diabetes();yield 'diabetes',d.data,[d.target]*3
    for name,x,ys,_,_ in photos():
        if name.endswith('_cross'):yield name,x,ys

def timed(fn0,fn1,rng,reps=7):
    ts=[[],[]];out=[None,None]
    for _ in range(reps):
        for j in rng.permutation(2):
            t=time.perf_counter();out[j]=(fn0,fn1)[j]();ts[j].append(time.perf_counter()-t)
    return out,[median(x) for x in ts]


from crs_v05 import propose_placed,propose_conditioned,propose_position,propose_geometry_family
METHODS=dict(metric=propose_metric,placed=propose_placed,conditioned=propose_conditioned,position=propose_position)
def stream(name,x,ys,seed):
    rng=np.random.default_rng(seed);a,b,c,d=np.array_split(rng.permutation(len(x)),4);space=ss.SplitLawSpace([str(i) for i in range(x.shape[1])]);start=time.perf_counter()
    for i,block in enumerate((a,b)):
        tr,va,te=np.array_split(block[:120],3)
        if len(tr)<8 or ys[i][te].std()==0:continue
        zz=x[tr]-x[tr].mean(0);r=ys[i][tr]-ys[i][tr].mean();score=np.abs(zz.T@r)/np.maximum(np.linalg.norm(zz,axis=0),1e-12)
        ports=tuple(map(int,np.sort(np.argsort(-score,kind='stable')[:min(12,x.shape[1])])))
        model=solve(x[tr][:,ports],ys[i][tr],x[va][:,ports],ys[i][va],mode='stable');space.remember_ports(model,ports,x[te],ys[i][te],max_error=1.)
    prep=time.perf_counter()-start;rows=[]
    for block in (c,d):
        for n in (16,32,64,128):
            tr,te=block[:n],block[n:]
            if len(tr)!=n or len(te)<8 or ys[2][te].std()==0:continue
            X,y,T,z=x[tr],ys[2][tr],x[te],ys[2][te]
            def execute(j):
                o={k:f(space,X,y) for k,f in METHODS.items()} if j==0 else propose_geometry_family(space,X,y)
                return o,{k:v.model.predict(T) for k,v in o.items()}
            (old,new),ts=timed(lambda:execute(0),lambda:execute(1),rng,5)
            diff={};errors={}
            for k in METHODS:
                u,v=old[0][k],new[0][k];p,q=old[1][k],new[1][k]
                assert (u.route,u.config,u.weight)==(v.route,v.config,v.weight)
                np.testing.assert_array_equal(p,q);assert np.isfinite(q).all()
                diff[k]=float(np.max(np.abs(p-q)));errors[k]=float(np.sqrt(np.mean((q-z)**2))/z.std())
            rows.append(dict(dataset=name,seed=seed,labels=n,dimension=x.shape[1],laws=len(space.laws),old=ts[0],new=ts[1],maxdiff=diff,nrmse=errors,route={k:v.route for k,v in new[0].items()}))
    return dict(name=name,seed=seed,prep=prep,rows=rows)

if __name__=='__main__':
    p=Path(sys.argv[1]);out=json.loads(p.read_text()) if p.exists() else [];seeds=list(map(int,sys.argv[2:])) or [3101,3102];done={(o['name'],o['seed']) for o in out}
    with threadpool_limits(limits=1):
        for name,x,ys in panel():
            for seed in seeds:
                if (name,seed) in done:continue
                o=stream(name,x,ys,seed);out.append(o);p.write_text(json.dumps(out,indent=2,allow_nan=False));print(name,seed,len(o['rows']),sum(r['old'] for r in o['rows']),sum(r['new'] for r in o['rows']),flush=True)
