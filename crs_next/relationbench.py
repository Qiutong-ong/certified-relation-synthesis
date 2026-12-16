"""Dev6 chronological benchmark. Synthetic panels and bundled Victoria load.

Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m crs_next.relationbench
Requires pandas, statsmodels (real single-channel fixture), lightgbm.
"""
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from .wide import PeriodicWide
from .relation import RelationWide
from .realbench import history, outcome, predictor


def synthetic(seed, mode, d=64, n=5000):
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None]
    phase = rng.uniform(0, 2*np.pi, d)
    x = (np.sin(2*np.pi*t/24+phase) + .25*np.cos(2*np.pi*t/168+phase)).astype('f')
    # Independent low-frequency innovations and lagged inter-channel responses.
    e = rng.normal(0, .4, (n,d)).astype('f')
    for i in range(1,n):
        e[i] += .85*e[i-1]
    half = d//2
    if mode != 'independent':
        for i in range(6,n):
            weight = -1.2 if mode == 'shift' and i >= 4000 else 1.2
            e[i,half:2*half] += weight*e[i-6,:half]
    return x+e


def cases():
    for seed in (17, 29):
        for mode in ('independent','stable','shift'):
            yield f'{mode}_{seed}', synthetic(seed,mode), 'synthetic'
    try:
        import statsmodels, pandas as pd
        file = Path(statsmodels.__file__).parent/'tsa/stl/tests/results/mstl_elec_vic.csv'
        x = pd.read_csv(file)['y'].to_numpy(dtype='f')[:,None]
        yield 'victoria_load', x, 'real_single_channel'
    except (ImportError, FileNotFoundError) as exc:
        print('Victoria fixture unavailable:', exc)


def run():
    rows=[]
    for name, raw, kind in cases():
        n,d=raw.shape; a,b=int(n*.6),int(n*.8)
        x=((raw-raw[:a].mean(0))/raw[:a].std(0)).astype('f')
        mask=np.ones_like(x,bool)
        t=np.arange(b,n-95,96); valid=np.arange(a,b-95,24)
        z=history(x,t); y=outcome(x,t)
        tic=perf_counter(); new=RelationWide().fit(x[:a],x[a:b]); newfit=perf_counter()-tic
        tic=perf_counter(); old=PeriodicWide().fit(x[:a],x[a:b]); oldfit=perf_counter()-tic
        def evaluate(key, fn, fit, active):
            # identical 4-origin batches; warm-up then median of 7 repeats
            def call():
                return np.concatenate([fn(z[i:i+4],t[i:i+4]) for i in range(0,len(t),4)])
            pred=call(); timings=[]
            for _ in range(7):
                tic=perf_counter(); call(); timings.append(perf_counter()-tic)
            row=dict(case=name,kind=kind,channels=d,origins=len(t),method=key,
                active=active,mse=float(np.mean((pred-y)**2)),mae=float(np.mean(abs(pred-y))),
                fit_s=fit,predict_s=float(np.median(timings)))
            rows.append(row); print(row,flush=True)
        evaluate('dev6',new.rollout,newfit,int(new.relation_gate.sum()))
        evaluate('same_fit_full',lambda z,t: PeriodicWide.rollout(new,z,t),newfit,d if d>1 else 0)
        evaluate('same_fit_local',lambda z,t: PeriodicWide.rollout(new,z,t,coupled=False),newfit,0)
        evaluate('dev5_full_validation',old.rollout,oldfit,d if d>1 else 0)
        for method in ('weekly_ridge','tree'):
            tic=perf_counter(); fn=predictor(method,x,mask,24,a,valid,np.array([b])); fit=perf_counter()-tic
            evaluate(method,fn,fit,'')
        with open('results/relation_dev6.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':
    run()
