"""Real fitted histories: exact build, repeated snapshots and online edits.
Footprint counts Python objects reachable from the internal ledger, not RSS.
"""
import sys,json,time
from pathlib import Path
from fractions import Fraction
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05.basiscompile import BasisBank
from crs_v05.basiscompile_reference34 import BasisBank as OldBank
from .basisoptimizationbench import build,equal
from .basiscompilebench import source_bank,sequential
from .invarianttabularbench import panel
from .crossfitnewbench import panel as new_panel
from .affinecompilebench import timepair

def footprint(bank):
    seen=set()
    def size(a):
        if id(a) in seen:return 0
        seen.add(id(a));s=sys.getsizeof(a)
        if isinstance(a,dict):s+=sum(size(k)+size(v) for k,v in a.items())
        elif isinstance(a,(tuple,list,set)):s+=sum(size(v) for v in a)
        elif isinstance(a,Fraction):s+=size(a.numerator)+size(a.denominator)
        return s
    return size((bank._sum,bank._sources,bank._weight,bank._used,getattr(bank,'_mean_cache',None)))

def run(path):
    rng=np.random.default_rng(4347);out=[]
    for name,X,Y,env,target in list(panel())+list(new_panel()):
        if name not in ('digits_0','wdbc_0','star98_0'):continue
        src=np.concatenate(env);m=X[src].mean(0);s=np.max(np.abs(X[src]-m),axis=0);X=(X-m)/np.where(s>1e-8,s,1.);ys=Y[src].std(0);Y=(Y-Y[src].mean(0))/np.where(ys>1e-8,ys,1.)
        _,models,_,fit,_=source_bank(X,Y,env,name,rng,256);v=X[target];ports=(tuple(f'x{i}' for i in range(X.shape[1])),tuple(f'y{i}' for i in range(Y.shape[1])))
        for k in (16,64,256):
            tt,banks=timepair(lambda:build(OldBank,models[:k],name,ports),lambda:build(BasisBank,models[:k],name,ports),rng,3)
            mem=[footprint(b) for b in banks]
            # The first snapshot is measured on fresh equivalent banks, not a cached repeat.
            st=[[],[]];snaps=[None,None]
            for _ in range(3):
                for j in rng.permutation(2):
                    bank=build((OldBank,BasisBank)[j],models[:k],name,ports);start=time.perf_counter();snaps[j]=bank.snapshot();st[j].append(time.perf_counter()-start)
            equal(*snaps)
            ts,p=timepair(lambda:sequential(models[:k],v),lambda:snaps[1].predict(v,scope=name),rng,7);np.testing.assert_allclose(*p,rtol=1e-11,atol=1e-11)
            # All four tolerances use identical history and input domain.
            R=np.full(X.shape[1],1.5);ct,ss=timepair(lambda:[banks[0].snapshot(radius=R,tolerance=t) for t in (.01,.05,.1,.25)],lambda:[banks[1].snapshot(radius=R,tolerance=t) for t in (.01,.05,.1,.25)],rng,3)
            for a,b in zip(*ss):equal(a,b)
            out.append(dict(name=name,k=k,n=len(v),terms=len(snaps[0].terms),build=tt,first_snapshot=[float(np.median(t)) for t in st],four_snapshots=ct,hot=ts,ledger_bytes=mem,ledger_with_cache=[footprint(b) for b in banks],source_fit_256=fit,maxdiff=float(np.max(np.abs(p[0]-p[1])))))
            Path(path).write_text(json.dumps(out,indent=2,allow_nan=False));print(out[-1],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1])
