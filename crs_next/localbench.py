import numpy as np,json,sys
from pathlib import Path
from .predictiveledgerbench import panel
from crs_v05.localtransfer import transfer,predict49
from crs_v05.relationatlas import fit_relation_atlas
from crs_v05.multirelation import learn_historical_relations
from crs_v05.referencegeometry import propose_reference_geometry
from crs_v05.predictiveledger import learn_gain_ledger,fit_gain_predictors
from crs_v05.localtransfer import audit,bounded_step
from sklearn.datasets import load_digits
out=Path('results/seca49')
def run(seed,kind):
 rows=[]
 for name,X,Y,env,hold in panel(kind):
  from .predictiveledgerbench import DEV
  if kind=='confirm' and name in DEV:continue
  rng=np.random.default_rng(seed)
  env=[np.sort(rng.choice(g,min(96,len(g)),replace=False)) for g in env]
  S=np.concatenate(env)
  m=X[S].mean(0)
  s=np.abs(X[S]-m).max(0)
  X=(X-m)/np.where(s>1e-8,s,1)
  Y=(Y-Y[S].mean(0))/np.where(Y[S].std(0)>1e-8,Y[S].std(0),1)
  ids=rng.permutation(hold)
  hist=learn_historical_relations(X[S],Y[S],seed=seed)
  for n in sorted(set([24,min(48,len(ids)-12)])):
   t,h=ids[:n],ids[n:]
   a=transfer(X[S],Y[S],X[t],Y[t],X[h])
   b=propose_reference_geometry(hist,X[t],Y[t],seed=seed).predict(X[h])
   c=transfer(X[S],Y[S],X[t],Y[t],X[h],False)
   z=Y[h]
   score=lambda p:float(np.linalg.norm(p-z)/np.linalg.norm(z-z.mean(0)))
   rows.append(dict(name=name,n=n,local=score(a),geometry=score(b),fixed=score(c),blend=score((a+b)/2),constant_blend=score((c+b)/2),cold=score(fit_relation_atlas(None,X[t],Y[t],mode="cold",seed=seed).predict(X[h]))))
 (out/f'{kind}{seed}.json').write_text(json.dumps(rows,indent=2))
 print(kind,seed,[np.mean([r[k] for r in rows]) for k in list(rows[0])[2:]])
def images(seed,final=False):
 a=load_digits()
 x=a.data/16
 mask=np.zeros((8,8),bool)
 mask[2:6,2:6]=1
 X,Y=x[:,~mask.ravel()],x[:,mask.ravel()]
 rows=[]
 for k in range(10):
  rng=np.random.default_rng(seed)
  S=np.concatenate([rng.choice(np.flatnonzero(a.target==i),96,replace=False) for i in range(10) if i!=k])
  ids=rng.permutation(np.flatnonzero(a.target==k))
  for n in (48,96):
   t,c,h=ids[:n//2],ids[n//2:n],ids[n:]
   v=np.r_[c,h]
   cold=lambda t,v:np.clip(fit_relation_atlas(None,X[t],Y[t],mode='cold',seed=seed).predict(X[v]),0,1)
   b=cold(t,v)
   p=np.clip(predict49(X[S],Y[S],X[t],Y[t],X[v],seed) if final else transfer(X[S],Y[S],X[t],Y[t],X[v]),0,1)
   limit=.02 if final else .05
   z=audit(Y[c],b[:len(c)],p[:len(c)],limit)
   ph=bounded_step(b[len(c):],p[len(c):],limit)
   bh=b[len(c):]
   mse=lambda p:float(np.mean((p-Y[h])**2))
   f=cold(ids[:n],h)
   rows.append(dict(deployed=mse(ph if z["mse_pass"] else f),k=k,n=n,**z,base=mse(bh),full=mse(cold(ids[:n],h)),raw=mse(p[len(c):]),step=mse(ph),safe=mse(ph if z['mse_pass'] else bh),majority=mse(ph if z['sign_pass'] else bh)))
 (out/f'images{seed}_{final}.json').write_text(json.dumps(rows,indent=2))
 print(seed,{k:round(np.mean([r[k] for r in rows]),6) for k in list(rows[0])[2:]})
if __name__=='__main__':
 for seed in (4883,4901,4919,4951):images(seed,True)
 for seed in (4863,4919,4951):run(seed,'fresh')
 for kind in ('confirm','new'):run(4891,kind)
