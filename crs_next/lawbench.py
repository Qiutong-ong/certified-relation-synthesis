"""Paired disjoint source/target evaluation; run python -m crs_next.lawbench results/seca9.json."""
import json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import solve,LawSpace
from crs_v05.continual import _fit
from .seca8finalbench import datasets


def main(out):
    rows=[]
    with threadpool_limits(limits=1):
        for name,x,ys,yt,kind in datasets():
            for seed in (2741,2742,2743):
                n=len(x); order=np.random.default_rng(seed).permutation(n)
                a,b,c,d,e,f=np.split(order,[int(n*k) for k in (.30,.40,.50,.70,.85)])
                if min(len(a),len(d))<8 or min(len(b),len(c),len(e),len(f))<3 or min(ys[c].std(),yt[f].std(),yt[d].std())<1e-12: continue
                t=time.perf_counter(); src=solve(x[a],ys[a],x[b],ys[b],mode='stable'); source_fit=time.perf_counter()-t
                s=LawSpace([f'x{i}' for i in range(x.shape[1])]); t=time.perf_counter(); ok=s.remember(src,x[c],ys[c],max_error=1.); admission=time.perf_counter()-t
                def cold(): return solve(x[d],yt[d],x[e],yt[e],mode='stable'),None
                def raw(): return _fit(list(range(x.shape[1])),x[d],yt[d]),None
                def history():
                    r=s.propose_innovation(x[d],yt[d],x[e],yt[e]); return r.model,r
                def law(expand=False):
                    r=s.propose_law(x[d],yt[d],x[e],yt[e],expand=expand);return r.model,r
                methods={'cold':cold,'raw':raw,'seca8':history,'law':law,'law_expand':lambda:law(True)}
                row=dict(name=name,kind=kind,seed=seed,source_fit=source_fit,admission=admission,accepted=ok,stored_operands=len(s.nodes),stored_laws=len(s.laws),outcomes={})
                for rep in range(3):
                    for k in np.random.default_rng(seed+rep).permutation(list(methods)):
                        t=time.perf_counter(); m,r=methods[k](); p=m.predict(x[f]); dt=time.perf_counter()-t
                        q=row['outcomes'].setdefault(k,dict(nrmse=float(np.sqrt(np.mean((p-yt[f])**2))/yt[f].std()),times=[],route=getattr(r,'route',None),dimension=getattr(r,'fitted_dimension',x.shape[1]+getattr(r,'history_columns',0))))
                        q['times'].append(dt)
                for q in row['outcomes'].values(): q['seconds']=median(q['times'])
                rows.append(row); Path(out).write_text(json.dumps(rows,indent=2,allow_nan=False)); print(name,seed,ok,len(s.nodes),[(k,round(q['nrmse'],4),round(q['seconds'],4),q['route']) for k,q in row['outcomes'].items()],flush=True)
if __name__=='__main__': main(*sys.argv[1:])
