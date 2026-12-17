from .predictiveledgerbench import panel,DEV
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from pathlib import Path
import numpy as np,json
out=Path('results/seca49')
rows=[]
for kind,seed in [('fresh',4863),('fresh',4981)]:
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
   j=np.r_[S,t]
   A=X[j].std(0)
   W=X/np.where(A>1e-8,A,1)
   p=ExtraTreesRegressor(n_estimators=128,random_state=seed).fit(X[j],Y[j] if Y.shape[1]>1 else Y[j,0]).predict(X[h]).reshape(len(h),-1)
   ridge=Ridge(alpha=.05*len(j)).fit(W[j],Y[j]).predict(W[h]).reshape(len(h),-1)
   z=Y[h]
   score=float(np.linalg.norm(p-z)/np.linalg.norm(z-z.mean(0)))
   rows.append(dict(kind=kind,seed=seed,name=name,n=n,trees=score,ridge=float(np.linalg.norm(ridge-z)/np.linalg.norm(z-z.mean(0)))))
   (out/'external.json').write_text(json.dumps(rows,indent=2))
