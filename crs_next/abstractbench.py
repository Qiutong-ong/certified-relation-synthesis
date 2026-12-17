"""Disjoint source discovery, source assessment and frozen target evaluation."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import solve,AccuracyLawSpace,AbstractRelationSpace
from crs_next.growthbench import datasets,metrics

def timed(fn):
    times=[]
    for _ in range(3):
        t=time.perf_counter(); out=fn(); times.append(time.perf_counter()-t)
    return out,median(times)

def controlled(seeds):
    for seed in seeds:
        rng=np.random.default_rng(seed); library=AbstractRelationSpace(); t=time.perf_counter(); source=[]
        for family,fn in [('sin-product',lambda a,b:np.sin(a*b)),('cos-sum',lambda a,b:np.cos(a+b)),('rational',lambda a,b:a/(1+a*a))]:
            for k,(i,j) in enumerate(((0,1),(2,3))):
                x=rng.uniform(-2,2,(240,4)); y=fn(x[:,i],x[:,j]); m=solve(x[:140],y[:140],x[140:190],y[140:190],mode='symbolic')
                ok=library.remember(f'{family}-{k}',m,x[190:],y[190:],max_error=1e-7)
                source.append(dict(family=family,accepted=ok,expression=m.expression))
        space=AccuracyLawSpace([f'x{i}' for i in range(8)]); x=rng.uniform(-2,2,(240,8)); y=x[:,0]*x[:,1]
        m=solve(x[:140],y[:140],x[140:190],y[140:190],mode='symbolic'); ok=space.remember(m,x[190:],y[190:],max_error=1e-7)
        templates=[dict(template=a.template,sources=a.sources,arity=a.arity) for a in library.templates]; prep=time.perf_counter()-t
        for family in ('rebound-product','rebound-rational','composite-product','composite-rational','unrelated-linear'):
            x=rng.uniform(-2,2,(460,8)); p=x[:,0]*x[:,1]
            if family=='rebound-product': z=np.sin(x[:,4]*x[:,6])
            elif family=='rebound-rational': z=x[:,5]/(1+x[:,5]**2)
            elif family=='composite-product': z=np.sin(p*x[:,5])
            elif family=='composite-rational': z=p/(1+p*p)
            else: z=x[:,3]-.7*x[:,6]
            y=rng.uniform(.7,2.)*z+rng.normal(size=len(x))*.05; args=(x[:100],y[:100],x[100:160],y[100:160]); T,u=x[160:],y[160:]
            def assess(fn):
                r=fn(); m=r.model if hasattr(r,'model') else r; m.predict(T); return r
            old,ot=timed(lambda:assess(lambda:space.propose_accuracy(*args)))
            raw,rt=timed(lambda:assess(lambda:library.propose(space,*args,composite=False)))
            new,nt=timed(lambda:assess(lambda:library.propose(space,*args)))
            stable,st=timed(lambda:assess(lambda:solve(*args,mode='stable')))
            yield dict(seed=seed,family=family,source=source,templates=templates,operand=ok,prep_seconds=prep,baseline=metrics(old.model,T,u),raw_ports=metrics(raw.model,T,u),abstract=metrics(new.model,T,u),stable=metrics(stable,T,u),baseline_seconds=ot,raw_seconds=rt,abstract_seconds=nt,stable_seconds=st,route=new.route,raw_route=raw.route,candidates=new.candidates,expression=new.model.expression)

def natural(seeds):
    for name,x,ys in datasets():
        for seed in seeds:
            ids=np.random.default_rng(seed).permutation(len(x)); a,b,c,d,e,f,g,h=np.array_split(ids,8)
            if min(map(len,(a,b,c,d,e,f,g,h)))<8: continue
            lib=AbstractRelationSpace(); space=AccuracyLawSpace([f'x{i}' for i in range(x.shape[1])]); t=time.perf_counter(); source=[]
            for i,(tr,va,asmt) in enumerate(((a,b,c),(d,e,f))):
                if np.std(ys[i][asmt])<=1e-12: continue
                m=solve(x[tr],ys[i][tr],x[va],ys[i][va],mode='stable'); ok=lib.remember(str(i),m,x[asmt],ys[i][asmt],max_error=1.0); space.remember(m,x[asmt],ys[i][asmt],max_error=1.0); source.append(ok)
            templates=len(lib.templates); prep=time.perf_counter()-t
            ft,fv=np.split(g,[int(.75*len(g))]); args=(x[ft],ys[2][ft],x[fv],ys[2][fv]); T,u=x[h],ys[2][h]
            if len(ft)<8 or len(fv)<3 or np.std(u)<=1e-12: continue
            old,ot=timed(lambda:space.propose_accuracy(*args)); new,nt=timed(lambda:lib.propose(space,*args))
            yield dict(name=name,seed=seed,source=source,templates=templates,prep_seconds=prep,baseline=metrics(old.model,T,u),abstract=metrics(new.model,T,u),baseline_seconds=ot,abstract_seconds=nt,route=new.route,candidates=new.candidates)

if __name__=='__main__':
    path=Path(sys.argv[1]); rows=[]; seeds=tuple(map(int,sys.argv[3:])) or (21831,21832,21833)
    with threadpool_limits(limits=1):
        for r in (controlled(seeds) if sys.argv[2]=='controlled' else natural(seeds)):
            rows.append(r); path.write_text(json.dumps(rows,indent=2,allow_nan=False)); print(r.get('family',r.get('name')),r['seed'],r['route'],r['baseline'],r['abstract'],r['candidates'],flush=True)
