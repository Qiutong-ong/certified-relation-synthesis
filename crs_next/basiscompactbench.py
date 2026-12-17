"""SECA.44 exact replay on real fitted histories, plus untouched target tests.
All source fitting shared by both bank implementations. Timings are interleaved.
"""
import sys,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits
from statsmodels import datasets
from crs_v05.basiscompile import BasisBank
from crs_v05.basiscompile_reference35 import BasisBank as OldBank
from .basiscompilebench import source_bank,rmse,ridge,transfer
from .invarianttabularbench import panel
from .crossfitnewbench import panel as old_new_panel
from .affinecompilebench import timepair


def fresh_panel():
    a=datasets.fair.load_pandas().data
    X=a[['rate_marriage','age','yrs_married','children','religious','educ','occupation','occupation_husb']].to_numpy(); Y=np.log1p(a[['affairs']].to_numpy());groups=np.array_split(np.argsort(X[:,1],kind='stable'),4)
    # fixed subsampling per environment; no test value used to determine subsample
    rng=np.random.default_rng(4320);groups=[rng.choice(g, min(500,len(g)),replace=False) for g in groups]
    for k in range(4):yield f'fair_{k}',X,Y,[g for i,g in enumerate(groups) if i!=k],groups[k]
    a=datasets.macrodata.load_pandas().data
    X=a[['realgdp','realdpi','unemp','tbilrate','infl']].to_numpy()[:-1];Y=np.diff(np.log(a[['realcons','realinv']].to_numpy()),axis=0)
    groups=np.array_split(np.arange(len(X)),4)
    yield 'macrodata_forward',X,Y,groups[:2],np.concatenate(groups[2:])


def equal(a,b):
    for k in ('terms','coefficients','lower','upper','reference','residual','plan','version','count'):
        assert getattr(a,k)==getattr(b,k),k


def build(cls,models,scope,ports):
    bank=cls(scope=scope,ports=ports,max_degree=3)
    for j,(t,c,w) in enumerate(models):bank.append(t,c,source_id=str(j),scope=scope,ports=ports,weight=w)
    return bank


def snapshots(bank,radius):return [bank.snapshot()]+[bank.snapshot(radius=radius,tolerance=t) for t in (.01,.05,.1,.25)]


def measure(name,X,Y,env,target,seed,k=None):
    rng=np.random.default_rng(seed);trng=np.random.default_rng(seed+991);src=np.concatenate(env);m=X[src].mean(0);s=np.max(np.abs(X[src]-m),axis=0);X=(X-m)/np.where(s>1e-8,s,1.);ym=Y[src].mean(0);ys=Y[src].std(0);Y=(Y-ym)/np.where(ys>1e-8,ys,1.)
    ids=np.asarray(target) if name.startswith('macrodata') else rng.permutation(target);n=min(48,len(ids)-12);T,C,H=ids[:n*3//4],ids[n*3//4:n],ids[n:];v=X[H];z=Y[H];radius=np.full(X.shape[1],1.5);k=k or (64 if name in ('digits_0','wdbc_0','randhie_0') else 24)
    _,models,lin,fit,_=source_bank(X,Y,env,name,rng,k);ports=(tuple(f'x{i}' for i in range(X.shape[1])),tuple(f'y{i}' for i in range(Y.shape[1])))
    def cold(cls):
        b=build(cls,models,name,ports);return b,snapshots(b,radius)
    times,outputs=timepair(lambda:cold(OldBank),lambda:cold(BasisBank),trng,3);(old,a),(new,b)=outputs
    for aa,bb in zip(a,b):equal(aa,bb)
    p=a[0].predict(v,scope=name);q=b[0].predict(v,scope=name);np.testing.assert_array_equal(p,q)
    good=np.all(np.abs(v)<=radius,axis=1);bound=0.
    if good.any():
        pc,ec=a[-1].predict_checked(v[good],scope=name);pd,ed=b[-1].predict_checked(v[good],scope=name);np.testing.assert_array_equal(pc,pd);np.testing.assert_array_equal(ec,ed);bound=float(ed.max())
    # Fresh build for each update timing, not included in update measurements.
    edits=[(str(i),float(rng.uniform(.2,2.))) for i in range(min(8,k//2))];rev=[str(k-1-i) for i in range(min(3,k//2))]
    ts=[[],[]];final=[None,None]
    for _ in range(3):
        for j in trng.permutation(2):
            bank=build((OldBank,BasisBank)[j],models,name,ports);start=time.perf_counter()
            for i,w in edits:bank.reweight(i,w)
            for i in rev:bank.revoke(i)
            final[j]=bank.snapshot();ts[j].append(time.perf_counter()-start)
    equal(*final)
    # Fixed budget target adaptation. Same frozen source and target observations.
    W=sum(w for _,_,w in lin);aa=sum(w*a for a,b,w in lin)/W;bb=sum(w*b for a,b,w in lin)/W
    coldp,ap,wa=transfer(X,Y,T,C,H,lambda x:x@aa+bb);_,pp,wp=transfer(X,Y,T,C,H,lambda x:b[0].predict(x,scope=name))
    # Existing nonlinear/affine/target references. A 2D simplex candidate
    # chosen only by audit SSE (empirical, not a statistical certificate).
    A,B=ridge(X[T],Y[T],1.)
    refs=[lambda x:x@aa+bb,lambda x:b[0].predict(x,scope=name)]
    corr=[]
    for ref in refs:
        D,E=ridge(X[T],ref(X[T]),1.);corr.append((ref,D,E))
    def ds(x):return np.stack([ref(x)-x@D-E for ref,D,E in corr],axis=-1)
    d=ds(X[C]).reshape(-1,2);r=(Y[C]-X[C]@A-B).ravel();w=nnls(d,r)[0]
    cand=[np.zeros(2),np.array([wa,0]),np.array([0,wp])]
    if w.sum()<=1:cand.append(w)
    e=d[:,0]-d[:,1];den=e@e;t=np.clip((r-d[:,1])@e/den,0,1) if den>0 else 0.;cand.append(np.array([t,1-t]));
    w=min(cand,key=lambda w:np.sum((r-d@w)**2));mp=coldp+ds(v)@w
    return dict(name=name,seed=seed,k=k,n=len(v),terms=len(b[0].terms),cold_seconds=times,edit_seconds=[float(np.median(t)) for t in ts],source_fit=fit,identical=True,cert_bound=bound,in_domain=int(good.sum()),rmse=[rmse(p,z) for p in (coldp,ap,pp,mp)],weights=w.tolist())


def run(path,seed,scale=False):
    out=[];tasks=list(panel())+list(old_new_panel())+list(fresh_panel())
    if scale:tasks=[a for a in tasks if a[0] in ('digits_0','wdbc_0','star98_0')]
    for a in tasks:
        r=measure(*a,seed,k=256 if scale else None);out.append(r);Path(path).write_text(json.dumps(out,indent=2,allow_nan=False));print(r['name'],r['k'],r['cold_seconds'],r['edit_seconds'],r['rmse'],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1],int(sys.argv[2]),'scale' in sys.argv[3:])
