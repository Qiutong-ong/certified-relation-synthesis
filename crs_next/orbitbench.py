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
            yield dict(seed=seed,family=family,source=source,templates=templates,prep_seconds=prep,**compare(library,space,args,T,u,np.random.default_rng(seed+len(family))))

def compare(lib,space,args,T,u,rng,budget=1024):
    f=[lambda:lib.propose(space,*args,budget=budget,reference=True),lambda:lib.propose(space,*args,budget=budget,legacy_budget=True),lambda:lib.propose(space,*args,budget=budget)]
    times=[[],[],[]]; outs=[None]*3
    for _ in range(3):
        for k in rng.permutation(3):
            t=time.perf_counter(); o=f[k](); o.model.predict(T); times[k].append(time.perf_counter()-t); outs[k]=o
    a,b,c=outs; st=c.binding_stats
    return dict(old=metrics(a.model,T,u),same_budget=metrics(b.model,T,u),new=metrics(c.model,T,u),old_s=median(times[0]),same_budget_s=median(times[1]),new_s=median(times[2]),old_route=a.route,same_route=b.route,new_route=c.route,old_n=a.candidates,new_n=c.candidates,max_delta=float(np.max(np.abs(a.model.predict(T)-b.model.predict(T)))),same_config=a.baseline.config==b.baseline.config and (a.augmented is None and b.augmented is None or a.augmented is not None and b.augmented is not None and a.augmented.config==b.augmented.config),raw_bindings=st.raw_bindings,orbits=st.orbit_bindings,skipped=st.skipped_templates,signed_replays=st.signed_replays,fold_diff=float(np.max(np.abs(a.augmented.fold_sse-b.augmented.fold_sse))) if a.augmented is not None and b.augmented is not None and a.augmented.fold_sse.size else 0.)

def wide(seeds,budget=600):
    for seed in seeds:
        rng=np.random.default_rng(seed); lib=AbstractRelationSpace(); t=time.perf_counter()
        for k,(i,j) in enumerate(((0,1),(2,3))):
            x=rng.uniform(-2,2,(240,4)); y=np.sin(x[:,i]*x[:,j]); m=solve(x[:140],y[:140],x[140:190],y[140:190],mode='symbolic'); assert lib.remember(str(k),m,x[190:],y[190:],max_error=1e-7)
        prep=time.perf_counter()-t
        for d in (16,24,32):
            x=rng.uniform(-2,2,(600,d)); y=np.sin(x[:,-2]*x[:,-1])+rng.normal(0,.03,len(x)); args=(x[:180],y[:180],x[180:300],y[180:300]); T,u=x[300:],y[300:]; space=AccuracyLawSpace([str(i) for i in range(d)])
            yield dict(seed=seed,d=d,prep_seconds=prep,**compare(lib,space,args,T,u,rng,budget=budget))


def signed(seeds):
    for seed in seeds:
        rng=np.random.default_rng(seed); lib=AbstractRelationSpace(); t=time.perf_counter(); source=[]
        for op in (np.sin,np.cos):
            for i,j in ((0,1),(2,3)):
                x=rng.uniform(-2,2,(240,4)); y=op(x[:,i]-x[:,j]); m=solve(x[:140],y[:140],x[140:190],y[140:190],mode='symbolic'); ok=lib.remember(f'{op.__name__}-{i}',m,x[190:],y[190:],max_error=1e-7); source.append(dict(expression=m.expression,accepted=ok))
        prep=time.perf_counter()-t
        for d in (8,16):
            x=rng.uniform(-2,2,(600,d)); y=np.sin(x[:,-2]-x[:,-1])+.7*np.cos(x[:,1]-x[:,2])+rng.normal(0,.03,len(x));args=x[:180],y[:180],x[180:300],y[180:300];T,u=x[300:],y[300:];space=AccuracyLawSpace([str(i) for i in range(d)])
            yield dict(seed=seed,d=d,source=source,prep_seconds=prep,templates=[a.template for a in lib.templates],**compare(lib,space,args,T,u,rng))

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
            yield dict(name=name,seed=seed,source=source,templates=templates,prep_seconds=prep,**compare(lib,space,args,T,u,np.random.default_rng(seed)))

if __name__=='__main__':
    path=Path(sys.argv[1]); rows=[]; seeds=tuple(map(int,sys.argv[3:])) or (21831,21832,21833)
    with threadpool_limits(limits=1):
        for r in ({'controlled':controlled,'natural':natural,'wide':wide,'wide_full':lambda seeds:wide(seeds,1024),'signed':signed}[sys.argv[2]](seeds)):
            rows.append(r); path.write_text(json.dumps(rows,indent=2,allow_nan=False)); print(r.get('family',r.get('d',r.get('name'))),r['seed'],r['old'],r['new'],r['old_s'],r['new_s'],r['max_delta'],flush=True)
