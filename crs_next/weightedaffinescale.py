"""Larger real-data source libraries, compare reweighting to vectorized full rebuild."""
import sys,json,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import WeightedAffineBank,learn_historical_relations
from .invarianttabularbench import panel
from .affinecompilebench import timepair

def main(path):
    rng=np.random.default_rng(4109);rows=[]
    for name,X,Y,env,target in panel():
        if name not in ('digits_0','wdbc_0'):continue
        ports=(tuple(f'x{i}' for i in range(X.shape[1])),tuple(f'y{i}' for i in range(Y.shape[1])));src=np.concatenate(env);v=X[target];zs=[];ws=[];start=time.perf_counter()
        for i in range(2048):
            ids=rng.choice(src,40,replace=False);m=learn_historical_relations(X[ids],Y[ids],seed=4109+i);A=m.coef/m.scale[:,None];zs.append(np.vstack((A,m.offset-m.mean@A)));ws.append(float(rng.uniform(.25,2)))
        fit=time.perf_counter()-start;zs=np.array(zs);ws=np.array(ws)
        for k in (128,512,2048):
            bank=WeightedAffineBank(scope=name,ports=ports);start=time.perf_counter()
            for i in range(k):bank.append(zs[i,:-1],zs[i,-1],source_id=str(i),scope=name,ports=ports,weight=ws[i])
            build=time.perf_counter()-start;w=ws[:k].copy();f=[];g=[];diff=0.
            for j in range(61):
                i=int(rng.integers(k));a=float(rng.uniform(.25,2));ts,ps=timepair(lambda:(w.__setitem__(i,a),np.average(zs[:k],axis=0,weights=w))[1],lambda:(bank.reweight(str(i),a),bank.snapshot().matrix)[1],rng,1);f.append(ts[0]);g.append(ts[1]);diff=max(diff,float(np.max(np.abs(ps[0]-ps[1]))));np.testing.assert_allclose(*ps,atol=1e-12,rtol=1e-12)
            s=bank.snapshot();t,pp=timepair(lambda:sum(w[i]*(v@zs[i,:-1]+zs[i,-1]) for i in range(k))/w.sum(),lambda:s.predict(v),rng,9);np.testing.assert_allclose(*pp,atol=1e-10,rtol=1e-10)
            rows.append(dict(name=name,k=k,fit_2048_seconds=fit,build_seconds=build,update_seconds=[float(np.median(f)),float(np.median(g))],predict_seconds=t,coefdiff=diff,maxdiff=float(np.max(np.abs(pp[0]-pp[1])))));Path(path).write_text(json.dumps(rows,indent=2));print(name,k,rows[-1],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
