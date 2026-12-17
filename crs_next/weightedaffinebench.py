"""Matched real held-out environments; independent empirical audit, no risk claim."""
import sys,json,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import WeightedAffineBank,fit_group_corrections,learn_historical_relations,audit_transfer,apply_audit
from .invarianttabularbench import panel
from .crossfitnewbench import panel as new_panel
from .affinecompilebench import timepair

def main(path):
    rows=[];scale=[];out={'tasks':rows,'updates':scale};rng=np.random.default_rng(4141)
    for seed in (4141,4207):
        for name,X,Y,env,target in list(panel())+list(new_panel()):
            rg=np.random.default_rng(seed);ports=(tuple(f'x{i}' for i in range(X.shape[1])),tuple(f'y{i}' for i in range(Y.shape[1])));groups=[];models=[];prep=time.perf_counter()
            for j,ids in enumerate(env):
                ids=rg.permutation(ids);bank=WeightedAffineBank(scope=name,ports=ports,bounds=True);m=learn_historical_relations(X[ids[:min(96,len(ids)*2//3)]],Y[ids[:min(96,len(ids)*2//3)]],seed=seed);models.append(m);bank.append_history(m,source_id=str(j),scope=name,ports=ports);groups.append(bank.snapshot())
            prep=time.perf_counter()-prep;target=rg.permutation(target)
            for n in (24,48):
                if len(target)<n+12:continue
                t=target[:3*n//4];a=target[3*n//4:n];h=target[n:];start=time.perf_counter();base,glob,group,w=fit_group_corrections(groups,X[t],Y[t],seed=seed);fit_time=time.perf_counter()-start
                b=base.predict(X[a]);p=[m.predict(X[a]) for m in (glob,group)];aud=[audit_transfer(Y[a],b,[v],scope=name) for v in p];both=audit_transfer(Y[a],b,p,scope=name)
                B=base.predict(X[h]);P=[m.predict(X[h]) for m in (glob,group)];preds=[B,*P,*[apply_audit(B,[v],c) for v,c in zip(P,aud)],apply_audit(B,P,both)];sd=max(np.sqrt(np.mean((Y[h]-Y[h].mean(0))**2)),1e-12)
                # Independently compare compiled affine history with explicit weighted group evaluation.
                diff=0.;speed=None;check=None
                if group.history is not None:
                    ww=w/w.sum();tt,ps=timepair(lambda:sum(v*g.predict(X[h]) for v,g in zip(ww,groups)),lambda:group.history.predict(X[h]),rng,11);diff=float(np.max(np.abs(ps[0]-ps[1])));np.testing.assert_allclose(*ps,atol=1e-10,rtol=1e-10);speed=tt
                    _,e=group.history.predict_checked(X[h],scope=name);check=float(e.max())
                rows.append(dict(seed=seed,name=name,n=n,test=len(h),groups=len(groups),rmse=[float(np.sqrt(np.mean((z-Y[h])**2))/sd) for z in preds],weights=w.tolist(),audits=[c.__dict__ for c in aud+[both]],fit_seconds=fit_time,source_seconds=prep,hot_seconds=speed,maxdiff=diff,bound=check))
            # Real fitted source histories at scale, repeated sampling may overlap.
            if seed==4141 and name in ('digits_0','wdbc_0','randhie_0'):
                src=np.concatenate(env);zs=[];vs=[];kmax=128
                for i in range(kmax):
                    ii=rg.choice(src,min(40,len(src)),replace=False);m=learn_historical_relations(X[ii],Y[ii],seed=seed+i);A=m.coef/m.scale[:,None];z=np.vstack((A,m.offset-m.mean@A));zs.append(z);vs.append(float(rg.uniform(.25,2.)))
                zs=np.array(zs);vs=np.array(vs)
                for k in (8,32,128):
                    bank=WeightedAffineBank(scope=name,ports=ports,bounds=False)
                    for i in range(k):bank.append(zs[i,:-1],zs[i,-1],source_id=str(i),scope=name,ports=ports,weight=vs[i])
                    weights=vs[:k].copy();v=X[target];j=k//2
                    def direct():return np.average(zs[:k],axis=0,weights=weights)
                    def tree():return bank.snapshot().matrix
                    # same weighted mean, strong vectorized recomputation, alternating updates.
                    t1=[];t2=[];maxdiff=0.
                    for i in range(41):
                        w=float(rg.uniform(.25,2.));start=time.perf_counter();weights[j]=w;d=direct();t1.append(time.perf_counter()-start);start=time.perf_counter();bank.reweight(str(j),w);z=tree();t2.append(time.perf_counter()-start);maxdiff=max(maxdiff,float(np.max(np.abs(d-z))))
                    bank.revoke(str(j));keep=np.arange(k)!=j;np.testing.assert_allclose(bank.snapshot().matrix,np.average(zs[:k][keep],axis=0,weights=weights[keep]),rtol=1e-10,atol=1e-10)
                    ss,ps=timepair(lambda:sum(weights[i]*(v@zs[i,:-1]+zs[i,-1]) for i in range(k) if i!=j)/weights[keep].sum(),lambda:bank.snapshot().predict(v),rng,21);np.testing.assert_allclose(*ps,atol=1e-10,rtol=1e-10)
                    scale.append(dict(name=name,k=k,update_seconds=[float(np.median(t1)),float(np.median(t2))],predict_seconds=ss,maxdiff=maxdiff,querydiff=float(np.max(np.abs(ps[0]-ps[1])))))
            Path(path).write_text(json.dumps(out,indent=2,allow_nan=False));print(seed,name,len(rows),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
