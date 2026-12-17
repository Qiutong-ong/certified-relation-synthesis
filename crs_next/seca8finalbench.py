"""Disjoint historical and target rows, fixed service threshold, no test tuning."""
import json, sys, time
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.datasets import load_digits
from crs_v05 import solve, RelationSpace
from crs_v05.continual import _fit, _Values
from crs_v05.innovation import propose_innovation
from crs_v05.synth import cost
from .seca7bench import panel
from .seca5bench import load_reference


def datasets():
    for name,x,y,g,_ in panel():
        if len(y)>=120 and g is None:
            yield name,x,y,y,'same_target'
    X=load_digits().data
    ids=[9,10,11,12,17,18,19,20,25,26,27,28,33,34,35,36]
    for a,b in [(13,21),(37,45),(43,44)]:
        yield f'digits_pixel_{a}_to_{b}',X[:,ids],X[:,a],X[:,b],'cross_target'


def main(out,ref=None):
    rows=[]; original=load_reference(ref) if ref else None
    with threadpool_limits(limits=1):
        for name,x,ys,yt,kind in datasets():
            for seed in (1901,1902,1903):
                rng=np.random.default_rng(seed); n=len(x); order=rng.permutation(n)
                a,b,c,d,e,f=np.split(order,[int(n*k) for k in (.30,.40,.50,.70,.85)])
                if min(len(a),len(d))<8 or min(len(b),len(c),len(e),len(f))<3 or min(ys[c].std(),yt[f].std(),yt[d].std())<1e-12: continue
                start=time.perf_counter(); source=solve(x[a],ys[a],x[b],ys[b],mode='stable'); space=RelationSpace([f'x{i}' for i in range(x.shape[1])]); ok=space.remember(source,x[c],ys[c],max_error=1.0); source_sec=time.perf_counter()-start
                coldspace=RelationSpace(space.columns)
                def historical_calibration():
                    p=source.predict(x[d]); q=source.predict(x[f]); scale=p.std()
                    if scale<1e-12 or not np.isfinite(p).all() or not np.isfinite(q).all(): return np.full(len(f),yt[d].mean()),None
                    w=((p-p.mean())@(yt[d]-yt[d].mean()))/((p-p.mean())@(p-p.mean())); return yt[d].mean()+w*(q-p.mean()),None
                def modelrun(m): return m.predict(x[f]),m
                def trans(s,expand=True,gate=False):
                    r=s.learn(x[d],yt[d],x[e],yt[e],max_validation=.80,expand=expand) if gate else s.propose(x[d],yt[d],x[e],yt[e],expand=expand)
                    return r.model.predict(x[f]),r
                def innovation(moments=True):
                    r=propose_innovation(space,x[d],yt[d],x[e],yt[e],moments=moments); return r.model.predict(x[f]),r
                def joint_ridge():
                    nodes=list(range(x.shape[1]))+list(space.nodes); c=_Values(x[d]); z=np.column_stack([c.get(k) for k in nodes]); good=np.isfinite(z).all(0)&(np.max(np.abs(z),axis=0)<1e15); nodes=[k for k,g in zip(nodes,good) if g]; m=_fit(nodes,z[:,good],yt[d]); return m.predict(x[f]),m
                methods={'stable':lambda:modelrun(solve(x[d],yt[d],x[e],yt[e],mode='stable')),
                         'innovation':innovation, 'innovation_direct':lambda:innovation(False), 'joint_ridge':joint_ridge, 'ridge_raw':lambda:modelrun(_fit(list(range(x.shape[1])),x[d],yt[d])),
                         'history_calibration':historical_calibration,
                         'empty':lambda:trans(coldspace), 'warm':lambda:trans(space),
                         'warm_no_expand':lambda:trans(space,False)}
                if original: methods['v05']=lambda:modelrun(original(x[d],yt[d],x[e],yt[e],mode='stable'))
                if kind=='same_target':
                    methods['pooled_stable']=lambda:modelrun(solve(x[np.r_[a,b,c,d]],yt[np.r_[a,b,c,d]],x[e],yt[e],mode='stable'))
                row={'name':name,'kind':kind,'seed':seed,'sizes':[len(z) for z in (a,b,c,d,e,f)],'source_seconds':source_sec,'source_accepted':ok,'stored_nodes':len(space.nodes),'outcomes':{}}
                for rep in range(3):
                    for k in np.random.default_rng(seed+rep).permutation(list(methods)):
                        t=time.perf_counter(); p,m=methods[k](); elapsed=time.perf_counter()-t
                        q={'nrmse':float(np.linalg.norm(p-yt[f])/np.sqrt(len(f))/yt[f].std()),'times':[]}
                        if hasattr(m,'penalty'):
                            q.update(route=m.route,penalty=m.penalty if np.isfinite(m.penalty) else None,history_columns=m.history_columns,complexity=sum(map(cost,m.model.nodes)),validation=m.model.validation)
                        elif hasattr(m,'route'):
                            q.update(route=m.route,inherited=m.inherited,generated=m.generated,candidate_evaluations=m.candidate_evaluations,validation=m.model.validation if np.isfinite(m.model.validation) else None,complexity=sum(map(cost,m.model.nodes)))
                        elif m is not None: q.update(complexity=sum(map(cost,m.nodes)),validation=m.validation if np.isfinite(m.validation) else None)
                        row['outcomes'].setdefault(k,q)['times'].append(elapsed)
                for q in row['outcomes'].values(): q['seconds']=median(q['times'])
                rows.append(row); Path(out).write_text(json.dumps(rows,indent=2,allow_nan=False));print(name,seed,ok,len(space.nodes),[(k,round(v['nrmse'],4),round(v['seconds'],4)) for k,v in row['outcomes'].items()],flush=True)
if __name__=='__main__':main(*sys.argv[1:])
