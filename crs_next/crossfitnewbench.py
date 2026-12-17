"""Previously unused real public benchmark datasets shipped with statsmodels.
Hold out covariate-defined environments; no iid population claim.
"""
import sys,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from statsmodels import datasets
from .crossfitbench import stream

def panel():
    a=datasets.engel.load_pandas().data; X=np.log(a[['income']].to_numpy()); Y=np.log(a[['foodexp']].to_numpy()); groups=np.array_split(np.argsort(X[:,0]),3)
    for k,t in enumerate(groups):yield f'engel_{k}',X,Y,[g for j,g in enumerate(groups) if j!=k],t
    a=datasets.star98.load_pandas().data; X=a[['LOWINC','AVYRSEXP','AVSALK','PERSPENK','PTRATIO','PCTAF','PCTCHRT','PCTYRRND']].to_numpy(); Y=(a.NABOVE/(a.NABOVE+a.NBELOW)).to_numpy()[:,None];groups=np.array_split(np.argsort(X[:,0]),4)
    for k,t in enumerate(groups):yield f'star98_{k}',X,Y,[g for j,g in enumerate(groups) if j!=k],t
    a=datasets.randhie.load_pandas().data;X=a[['lncoins','lpi','fmde','physlm','hlthg','hlthf','hlthp']].to_numpy();Y=np.column_stack((np.log1p(a.mdvis),a.disea));g=a.idp.to_numpy();rng=np.random.default_rng(38)
    for k in (0,1):
        t=rng.permutation(np.flatnonzero(g==k))[:600];s=np.flatnonzero(g!=k);groups=np.array_split(s[np.argsort(X[s,1])],3);Yz=(Y-Y[s].mean(0))/np.maximum(Y[s].std(0),1e-12);yield f'randhie_{k}',X,Yz,groups,t

if __name__=='__main__':
    out=Path(sys.argv[1]);rows=[]
    with threadpool_limits(limits=1):
        for seed in map(int,sys.argv[2:]):
            for task in panel():
                r=list(stream(*task,seed));rows.extend(r);out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,task[0],[(a['n'],[round(v,4) for v in a['nrmse'][:8]]) for a in r],flush=True)
