"""Paired real-data benchmark; run with v0.5 and SECA.5 source directories."""
import sys, json, time, importlib.util
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import solve
from crs_v05.synth import cost
from .seca5bench import data, confirm_data, load_reference, splits
import statsmodels.api as sm

def load_old(path):
    root=Path(path)
    spec=importlib.util.spec_from_file_location('seca5_reference',root/'__init__.py',submodule_search_locations=[str(root)])
    m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m; spec.loader.exec_module(m); return m.solve

def fresh():
    seen=set()
    for name,x,y,g in list(data())+list(confirm_data()):
        if name in seen: continue
        seen.add(name)
        yield name,x,y,g,(1001,1002,1003) if name!='macrodata' else (811,812,813)
    for name in ('spector','anes96'):
        d=getattr(sm.datasets,name).load_pandas()
        yield name,np.asarray(d.exog,float),np.asarray(d.endog,float),None,(1001,1002,1003)

def main(out, ref, olddir, repeats='2'):
    old=load_old(olddir); original=load_reference(ref); rows=[]
    with threadpool_limits(limits=1):
        for name,x,y,g,seeds in fresh():
            for seed in seeds:
                a,b,c=splits(x,y,g,seed)
                if len(b)<3 or len(c)<3: continue
                mth={'v05':(original,'stable'),'seca5':(old,'stable'),'seca5_adaptive':(old,'adaptive'),'seca6':(solve,'stable'),'seca6_adaptive':(solve,'adaptive'),'structural':(solve,'structural')}
                record={'data':name,'seed':seed,'sizes':list(map(len,(a,b,c))),'outcomes':{}}
                for rep in range(int(repeats)):
                    for key in np.random.default_rng(seed+rep).permutation(list(mth)):
                        f,mode=mth[key]; t=time.perf_counter(); m=f(x[a],y[a],x[b],y[b],mode=mode); p=m.predict(x[c]); dt=time.perf_counter()-t
                        d=record['outcomes'].setdefault(key,{'nrmse':float(np.sqrt(np.mean((p-y[c])**2))/max(y[c].std(),1e-15)), 'validation':float(m.validation),'complexity':sum(map(cost,m.nodes))+2*len(m.nodes),'times':[]}); d['times'].append(dt)
                for d in record['outcomes'].values(): d['seconds']=median(d['times'])
                rows.append(record); Path(out).write_text(json.dumps(rows,indent=2)); print(name,seed,[(k,round(v['nrmse'],4),round(v['seconds'],4)) for k,v in record['outcomes'].items()],flush=True)
if __name__=='__main__': main(*sys.argv[1:])
