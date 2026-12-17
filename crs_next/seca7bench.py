"""Paired new real-data panel, fixed seeds; v0.5 source hash checked."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import solve
from crs_v05.synth import cost
from .seca5bench import load_reference,splits
from .seca6bench import fresh,load_old
import statsmodels.api as sm


def panel():
    for name,x,y,g,_ in fresh():
        yield name,x,y,g,(1201,1202,1203) if name!='macrodata' else (811,812,813)
    for name in ('ccard','committee','cpunish'):
        d=getattr(sm.datasets,name).load_pandas()
        yield name,np.asarray(d.exog,float),np.asarray(d.endog,float),None,(1201,1202,1203)


def main(out,ref,oldpath,repeats='2'):
    old=load_old(oldpath); original=load_reference(ref); records=[]
    with threadpool_limits(limits=1):
        for name,x,y,g,seeds in panel():
            for seed in seeds:
                a,b,c=splits(x,y,g,seed)
                if min(len(b),len(c))<3: continue
                methods={'v05':(original,'stable'),'seca6':(old,'stable'), 'seca7':(solve,'stable'), 'adaptive6':(old,'adaptive'), 'structural6':(old,'structural'),'compact7':(solve,'compact')}
                row={'data':name,'seed':seed,'sizes':list(map(len,(a,b,c))),'outcomes':{}}
                for rep in range(int(repeats)):
                    for key in np.random.default_rng(seed+rep).permutation(list(methods)):
                        f,mode=methods[key]; start=time.perf_counter(); m=f(x[a],y[a],x[b],y[b],mode=mode); p=m.predict(x[c]); elapsed=time.perf_counter()-start
                        d=row['outcomes'].setdefault(key,{'nrmse':float(np.sqrt(np.mean((p-y[c])**2))/max(y[c].std(),1e-15)),'validation':float(m.validation),'complexity':sum(map(cost,m.nodes))+2*len(m.nodes),'nodes':len(m.nodes),'times':[]}); d['times'].append(elapsed)
                for d in row['outcomes'].values(): d['seconds']=median(d['times'])
                records.append(row); Path(out).write_text(json.dumps(records,indent=2)); print(name,seed,[(k,round(v['nrmse'],5),round(v['seconds'],4)) for k,v in row['outcomes'].items()],flush=True)
if __name__=='__main__': main(*sys.argv[1:])
