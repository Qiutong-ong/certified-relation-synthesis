"""SECA.11 reproducible screening and disjoint-task evaluations."""
import json,time,sys
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.datasets import load_digits,load_breast_cancer,load_diabetes
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
import statsmodels.api as sm
from crs_v05 import GrowthLawSpace,QuotientLawSpace,solve
from crs_v05.growthspace import pair_scores

def timed(fn,n=3):
    ts=[]
    for _ in range(n):
        t=time.perf_counter(); out=fn();ts.append(time.perf_counter()-t)
    return out,median(ts)

def kernel(quick=False):
    rows=[]
    for n in ((2048,) if quick else (256,2048,4096)):
        for p in (16,64,128):
            for seed in (1041,1042,1043):
                rng=np.random.default_rng(seed); Z=rng.normal(size=(n,p)); r=rng.normal(size=n); times=[[],[]]
                for rep in range(3 if quick else 5):
                    for k in rng.permutation(2):
                        t=time.perf_counter(); out=pair_scores(Z,r,materialize=bool(k)); times[k].append(time.perf_counter()-t)
                        if k==0: a=out
                        else: b=out
                np.testing.assert_allclose(a[2],b[2],rtol=1e-10,atol=1e-10)
                rows.append(dict(n=n,p=p,seed=seed,contract=median(times[0]),explicit=median(times[1]),max_abs_diff=float(np.max(np.abs(a[2]-b[2]))),pairs=len(a[2])))
    return rows

def datasets():
    for name in ('fair','randhie'):
        d=getattr(sm.datasets,name).load_pandas(); x=np.asarray(d.exog,float); y=np.asarray(d.endog,float); yield name,x,[y]*3
    x=load_digits().data; ids=[9,10,11,12,17,18,19,20,25,26,27,28,33,34,35,36]
    yield 'digits_same',x[:,ids],[x[:,13]]*3
    yield 'digits_cross',x[:,ids],[x[:,13],x[:,37],x[:,43]]
    x=load_breast_cancer().data;ids=list(range(10));yield 'wdbc_same',x[:,ids],[x[:,24]]*3
    yield 'wdbc_cross',x[:,ids],[x[:,20],x[:,21],x[:,24]]
    x,y=load_diabetes(return_X_y=True);yield 'diabetes',x,[y]*3

def metrics(m,X,y): return float(np.sqrt(np.mean((m.predict(X)-y)**2))/max(y.std(),1e-15))

def streams():
    rows=[]
    for name,x,ys in datasets():
        for seed in (6021,6022,6023):
            rng=np.random.default_rng(seed); ids=np.array_split(rng.permutation(len(x)),6); d=len(x[0]); cols=[f'x{i}' for i in range(d)]; space=GrowthLawSpace(cols); old=QuotientLawSpace(cols)
            # Three tasks on disjoint rows: discover, confirm, frozen future.
            a,b,c,e,f,g=ids
            if min(map(len,ids))<8 or min(ys[0][b].std(),ys[1][e].std(),ys[2][g].std())<=1e-12: continue
            def run_growth(): return space.propose_growth(x[a],ys[0][a],x[b],ys[0][b])
            proposal,gt=timed(run_growth); dense,dt=timed(lambda:space.propose_growth(x[a],ys[0][a],x[b],ys[0][b],materialize=True)); base,bt=timed(lambda:old.propose_quotient(x[a],ys[0][a],x[b],ys[0][b]).model)
            if proposal.candidate!=dense.candidate: print('screen tie',name,seed,flush=True)
            row=dict(name=name,seed=seed,discovery=dict(growth=metrics(proposal.model,x[b],ys[0][b]),old=metrics(base,x[b],ys[0][b]),seconds=gt,dense_seconds=dt,base_seconds=bt,pairs=proposal.screened_pairs,verified=proposal.verified_pairs,route=proposal.route,candidate=proposal.candidate),admitted=False,admission_seconds=0.)
            # Matched baseline stores its own independently assessed ordinary
            # source model, if eligible. The new path stores a confirmed
            # augmented model and its incremental direction, or the ordinary law.
            t=time.perf_counter(); base2=old.propose_quotient(x[c],ys[1][c],x[e],ys[1][e]).model; ok=old.remember(base2,x[e],ys[1][e],max_error=1.); row['old_admission_seconds']=time.perf_counter()-t
            t=time.perf_counter()
            # Confirmation against pre-admission empty memory, then store the
            # same ordinary law only when no candidate was admitted.
            if proposal.candidate is not None:
                adm=space.confirm_growth(proposal.candidate,x[c],ys[1][c],x[e],ys[1][e]); row['admitted']=adm.accepted;row['admission_gain']=adm.relative_gain if np.isfinite(adm.relative_gain) else None
            if not row['admitted']:
                fallback=space.propose_quotient(x[c],ys[1][c],x[e],ys[1][e]).model
                space.remember(fallback,x[e],ys[1][e],max_error=1.)
            row['admission_seconds']=time.perf_counter()-t
            # Future assessment g is untouched by all fitting and selection.
            ft,fv=np.split(f,[int(.75*len(f))])
            def assessed(fn):
                m=fn();m.predict(x[g]);return m
            cold,ct=timed(lambda:assessed(lambda:solve(x[ft],ys[2][ft],x[fv],ys[2][fv],mode='stable')))
            oldm,ot=timed(lambda:assessed(lambda:old.propose_quotient(x[ft],ys[2][ft],x[fv],ys[2][fv]).model))
            newm,nt=timed(lambda:assessed(lambda:space.propose_quotient(x[ft],ys[2][ft],x[fv],ys[2][fv]).model))
            def poly(): return assessed(lambda:make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),StandardScaler(),Ridge(alpha=.01*len(ft))).fit(x[ft],ys[2][ft]))
            pm,pt=timed(poly)
            row['future']={k:dict(nrmse=metrics(m,x[g],ys[2][g]),seconds=t) for k,m,t in [('old',oldm,ot),('new',newm,nt),('cold',cold,ct),('poly_ridge',pm,pt)]}
            rows.append(row); print(name,seed,row['discovery']['route'],row['admitted'],round(row['future']['old']['nrmse'],4),round(row['future']['new']['nrmse'],4),flush=True)
    return rows


def controlled():
    """Unannounced interaction, fully independent samples and coefficient shifts.
    Known generative structure is used only to create labels, not given to CRS.
    """
    rows=[]
    for seed in (9101,9102,9103,9104,9105,9106):
        rng=np.random.default_rng(seed); d=16; cols=[f'x{i}' for i in range(d)]
        space=GrowthLawSpace(cols); old=QuotientLawSpace(cols)
        i,j=rng.choice(d,2,replace=False); tasks=[]
        for k in range(10):
            X=rng.normal(size=(400,d)); beta=rng.normal(size=d)*.08; gain=rng.choice([-1.,1.])*rng.uniform(1.,2.)
            y=X@beta+gain*X[:,i]*X[:,j]+rng.normal(size=len(X))*.15
            tasks.append((X[:200],y[:200],X[200:300],y[200:300],X[300:],y[300:]))
        def poly(t):
            X,y,V,v,T,u=t
            m=make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),StandardScaler(),Ridge(alpha=.01*len(X))).fit(X,y);m.predict(T);return m
        t=tasks[0]; prop,discover=timed(lambda:space.propose_growth(*t[:4]))
        _,base_first=timed(lambda:old.propose_quotient(*tasks[0][:4]))
        t=tasks[1]; base,old_cost=timed(lambda:old.propose_quotient(*t[:4]).model)
        start=time.perf_counter(); old.remember(base,t[2],t[3],max_error=1.); old_cost+=time.perf_counter()-start
        start=time.perf_counter(); admission=space.confirm_growth(prop.candidate,*t[:4]) if prop.candidate is not None else None; admit=time.perf_counter()-start
        if not admission or not admission.accepted:
            start=time.perf_counter();fallback=space.propose_quotient(*t[:4]).model;space.remember(fallback,t[2],t[3],max_error=1.);admit+=time.perf_counter()-start
        # Future tasks are frozen-memory; assessment is a third untouched set.
        outcomes=[]; poly_initial=sum(timed(lambda t=t:poly(t))[1] for t in tasks[:2])
        for t in tasks[2:]:
            def warm(store):
                m=store.propose_quotient(*t[:4]).model;m.predict(t[4]);return m
            a,at=timed(lambda:warm(old)); b,bt=timed(lambda:warm(space)); c,ct=timed(lambda:poly(t))
            outcomes.append({k:dict(nrmse=metrics(m,t[4],t[5]),seconds=sec) for k,m,sec in [('old',a,at),('new',b,bt),('poly_ridge',c,ct)]})
        rows.append(dict(seed=seed,hidden_pair=[int(i),int(j)],admitted=bool(admission and admission.accepted),candidate=prop.candidate,discovery_seconds=discover,admission_seconds=admit,old_initial_seconds=old_cost+base_first,poly_initial_seconds=poly_initial,future=outcomes))
    return rows

if __name__=='__main__':
    with threadpool_limits(limits=1):
        mode=sys.argv[1]; rows=kernel(quick=mode=='kernel-quick') if mode.startswith('kernel') else controlled() if mode=='controlled' else streams(); Path(sys.argv[2]).write_text(json.dumps(rows,indent=2,allow_nan=False))
