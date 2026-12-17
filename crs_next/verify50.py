from .predictiveledgerbench import panel,DEV
from crs_v05.adaptive50 import predict
from pathlib import Path
import numpy as np,json
out=Path('results/seca50')
rows=[]
for kind,seed in [('fresh',4863),('confirm',4891),('new',4891),('fresh',4981)]:
 for name,X,Y,env,hold in panel(kind):
  if kind=='confirm' and name in DEV:continue
  rng=np.random.default_rng(seed)
  S=np.concatenate([np.sort(rng.choice(g,min(96,len(g)),replace=False)) for g in env])
  m=X[S].mean(0)
  s=np.abs(X[S]-m).max(0)
  X=(X-m)/np.where(s>1e-8,s,1)
  Y=(Y-Y[S].mean(0))/np.where(Y[S].std(0)>1e-8,Y[S].std(0),1)
  ids=rng.permutation(hold)
  for n in sorted(set([24,min(48,len(ids)-12)])):
   t,h=ids[:n],ids[n:]
   p,w=predict(X[S],Y[S],X[t],Y[t],X[h],seed)
   z=Y[h]
   score=float(np.linalg.norm(p-z)/np.linalg.norm(z-z.mean(0)))
   rows.append(dict(kind=kind,seed=seed,name=name,n=n,score=score,weights=w.tolist()))
   (out/'final.json').write_text(json.dumps(rows,indent=2))
