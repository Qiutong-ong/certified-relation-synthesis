import numpy as np,json
from .predictiveledgerbench import panel
from crs_v05.localtransfer import pooled,predict_scalar
from pathlib import Path
rows=[]
for seed in (4863,4919,4951,4981):
 for name,X,Y,env,hold in panel('fresh'):
  if Y.shape[1]!=1:continue
  rng=np.random.default_rng(seed)
  S=np.concatenate([np.sort(rng.choice(g,min(96,len(g)),replace=False)) for g in env])
  m=X[S].mean(0)
  s=np.abs(X[S]-m).max(0)
  X=(X-m)/np.where(s>1e-8,s,1)
  Y=(Y-Y[S].mean(0))/Y[S].std(0)
  ids=rng.permutation(hold)
  for n in (24,48):
   t,h=ids[:n],ids[n:]
   z=Y[h]
   score=lambda p:float(np.linalg.norm(p-z)/np.linalg.norm(z-z.mean(0)))
   args=X[S],Y[S],X[t],Y[t],X[h]
   rows.append(dict(name=name,n=n,seed=seed,ridge=score(pooled(*args)),scalar=score(predict_scalar(*args,seed))))
 print(seed,np.mean([[r['ridge'],r['scalar']] for r in rows[-12:]],0))
Path('results/seca49/scalar.json').write_text(json.dumps(rows,indent=2))
