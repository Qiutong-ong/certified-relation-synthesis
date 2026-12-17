"""SECA.17: independent source learning, frozen targets, dense ablation."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import AbstractRelationSpace,AccuracyLawSpace,solve
from crs_v05.separablespace import moment_scores,cross_form_templates
from crs_next.growthbench import datasets,metrics

FAMILIES={'ratio':lambda a,b:a/(1+b*b),'product':lambda a,b:np.sin(a)*np.cos(b),'mixed_form':lambda a,b:np.sin(a)/(1+b*b)}

def compare(lib,space,args,T,u,rng):
    fs=[lambda:lib.propose(space,*args,budget=8192),lambda:lib.propose_separable(space,*args,budget=8192,pair_budget=8192),lambda:lib.propose_separable(space,*args,budget=8192,pair_budget=8192,reference_rank=True)]
    times=[[],[],[]]; outs=[None,None,None]
    for _ in range(3):
        for i in rng.permutation(3):
            t=time.perf_counter();o=fs[i]();o.model.predict(T);times[i].append(time.perf_counter()-t);outs[i]=o
    a,b,c=outs
    return dict(dense=metrics(c.model,T,u),dense_seconds=median(times[2]),dense_route=c.route,dense_delta=float(np.max(abs(c.model.predict(T)-b.model.predict(T)))),old=metrics(a.model,T,u),new=metrics(b.model,T,u),old_seconds=median(times[0]),new_seconds=median(times[1]),old_route=a.route,new_route=b.route,pairs=b.pairs,replayed=b.replayed,gate_error=b.gate_error,expression=b.model.expression,old_candidates=a.candidates)

def controlled(seeds):
    for seed in seeds:
        rng=np.random.default_rng(seed)
        for name,fn in FAMILIES.items():
            t=time.perf_counter();lib=AbstractRelationSpace();source=[]
            for k,(i,j) in enumerate(((0,1),(2,3))):
                x=rng.uniform(-2,2,(300,4));y=fn(x[:,i],x[:,j]);m=solve(x[:160],y[:160],x[160:230],y[160:230],mode='symbolic');ok=lib.remember(str(k),m,x[230:],y[230:],max_error=1e-7)
                source.append(dict(accepted=ok,expression=m.expression))
            templates=len(lib.templates); cross=len(cross_form_templates(lib)); prep=time.perf_counter()-t
            for d,kind in ((16,'raw'),(32,'raw'),(24,'composite')):
                space=AccuracyLawSpace([str(i) for i in range(d)]); op_prep=0.
                if kind=='composite':
                    t=time.perf_counter(); xx=rng.uniform(-2,2,(300,d));yy=xx[:,0]*xx[:,1]
                    m=solve(xx[:160,:4],yy[:160],xx[160:230,:4],yy[160:230],mode='symbolic'); assert space.remember(m,xx[230:],yy[230:],max_error=1e-7);op_prep=time.perf_counter()-t
                x=rng.uniform(-2,2,(620,d)); z=x[:,0]*x[:,1] if kind=='composite' else x[:,-2]; y=rng.uniform(1.,2.)*fn(z,x[:,-1])+rng.uniform(-1,1)+rng.normal(0,.025,len(x))
                args=(x[:220],y[:220],x[220:340],y[220:340]); yield dict(seed=seed,family=name,kind=kind,d=d,source=source,templates=templates,cross_templates=cross,prep_seconds=prep,operand_prep=op_prep,**compare(lib,space,args,x[340:],y[340:],rng))
            if name=='ratio':
                for kind in ('linear','two_laws'):
                    d=16;space=AccuracyLawSpace([str(i) for i in range(d)]);x=rng.uniform(-2,2,(620,d));y=(x[:,4]-2*x[:,8] if kind=='linear' else fn(x[:,3],x[:,4])+fn(x[:,5],x[:,6]))+rng.normal(0,.025,len(x));args=(x[:220],y[:220],x[220:340],y[220:340]);yield dict(seed=seed,family=name,kind=kind,d=d,source=source,templates=templates,cross_templates=cross,prep_seconds=prep,operand_prep=0.,**compare(lib,space,args,x[340:],y[340:],rng))

def natural(seeds,skip=()):
    for name,x,ys in datasets():
        for seed in seeds:
            if (name,seed) in skip: continue
            rng=np.random.default_rng(seed); a,b,c,d,e,f,g,h=np.array_split(rng.permutation(len(x)),8)
            lib=AbstractRelationSpace(); space=AccuracyLawSpace([str(i) for i in range(x.shape[1])]); t=time.perf_counter();source=[]
            for i,(tr,va,asmt) in enumerate(((a,b,c),(d,e,f))):
                if np.std(ys[i][asmt])<=1e-12: continue
                m=solve(x[tr],ys[i][tr],x[va],ys[i][va],mode='stable');source.append(lib.remember(str(i),m,x[asmt],ys[i][asmt],max_error=1.));space.remember(m,x[asmt],ys[i][asmt],max_error=1.)
            templates=len(lib.templates);cross=len(cross_form_templates(lib));prep=time.perf_counter()-t;ft,fv=np.split(g,[int(.75*len(g))]);args=(x[ft],ys[2][ft],x[fv],ys[2][fv]);T,u=x[h],ys[2][h]
            if len(ft)<8 or len(fv)<3 or np.std(u)<=1e-12: continue
            yield dict(name=name,seed=seed,source=source,templates=templates,cross_templates=cross,prep_seconds=prep,**compare(lib,space,args,T,u,rng))

def kernel(seeds):
    for seed in seeds:
        rng=np.random.default_rng(seed)
        for n in (512,2048):
            for m in (32,64,128):
                A=rng.normal(size=(n,m));B=np.sin(rng.normal(size=(n,m)));y=A[:,-3]*B[:,-1]+rng.normal(0,.03,n);ts=[[],[]];out=[None,None]
                for _ in range(5):
                    for j in rng.permutation(2):
                        t=time.perf_counter();out[j]=moment_scores(A,B,y,reference=bool(j));ts[j].append(time.perf_counter()-t)
                np.testing.assert_allclose(*out,rtol=1e-9,atol=1e-9);yield dict(seed=seed,n=n,m=m,pairs=m*m,contract=median(ts[0]),explicit=median(ts[1]),max_abs_diff=float(np.max(abs(out[0]-out[1]))),winner=tuple(map(int,np.unravel_index(out[0].argmax(),out[0].shape))))

if __name__=='__main__':
    path=Path(sys.argv[1]);rows=[];seeds=tuple(map(int,sys.argv[3:])) or (72101,72102,72103)
    with threadpool_limits(limits=1):
        for r in {'controlled':controlled,'natural':natural,'kernel':kernel}[sys.argv[2]](seeds):
            rows.append(r);path.write_text(json.dumps(rows,indent=2,allow_nan=False));print(r.get('family',r.get('name',r.get('m'))),r.get('kind',r.get('n')),r['seed'],r.get('old',r.get('explicit')),r.get('new',r.get('contract')),r.get('new_route'),flush=True)
