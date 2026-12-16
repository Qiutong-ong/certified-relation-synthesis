"""Dev6 lead-tiled relation ablation, with a separate 921-channel stress test."""
import csv
import sys
from time import perf_counter
import numpy as np
from .relation import LeadRelationWide, RelationWide
from .wide import PeriodicWide
from .relationbench import cases, synthetic
from .realbench import history, outcome


def run(stress=False):
    panels = [('stable_921',synthetic(17,'stable',921), 'synthetic_stress')] if stress else cases()
    rows=[]
    for name,raw,kind in panels:
        n,d=raw.shape; a,b=int(n*.6),int(n*.8)
        x=((raw-raw[:a].mean(0))/raw[:a].std(0)).astype('f')
        t=np.arange(b,n-95,96); z=history(x,t); y=outcome(x,t)
        tic=perf_counter(); m=LeadRelationWide().fit(x[:a],x[a:b]); fit=perf_counter()-tic
        # Full/local controls share exactly the same fitted coefficients.
        fs = [('lead',m.rollout,int(m.lead_gate.any(1).sum()),int(m.lead_gate.sum())),
              ('coarse',lambda z,t: RelationWide.rollout(m,z,t),int(m.relation_gate.sum()),int(m.relation_gate.sum())*4),
              ('full',lambda z,t: PeriodicWide.rollout(m,z,t),d if d>1 else 0,4*d if d>1 else 0),
              ('local',lambda z,t: PeriodicWide.rollout(m,z,t,coupled=False),0,0)]
        preds={}; times={k:[] for k,*_ in fs}
        def call(fn):
            return np.concatenate([fn(z[i:i+4],t[i:i+4]) for i in range(0,len(t),4)])
        for k,fn,*_ in fs:
            preds[k]=call(fn)
        # Rotate ordering to reduce cache/warm-up bias.
        for i in range(11):
            for k,fn,*_ in fs[i%4:]+fs[:i%4]:
                tic=perf_counter();call(fn);times[k].append(perf_counter()-tic)
        expected=np.where(np.repeat(m.lead_gate.T,24,axis=0),preds['full'],preds['local'])
        maxdiff=float(np.max(abs(expected-preds['lead'])))
        np.testing.assert_allclose(expected,preds['lead'],atol=3e-6,rtol=2e-6)
        for k,fn,active,tiles in fs:
            err=preds[k]-y
            row=dict(case=name,kind=kind,channels=d,origins=len(t),method=k,active=active,tiles=tiles,
                     mse=float(np.mean(err**2)),mse24=float(np.mean(err[:,:24]**2)),mae=float(np.mean(abs(err))),
                     fit_s=fit,predict_s=float(np.median(times[k])),maxdiff=maxdiff if k=='lead' else '')
            rows.append(row);print(row,flush=True)
        with open('results/lead_stress_dev6.csv' if stress else 'results/lead_dev6.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':
    run('--stress' in sys.argv)
