"""Fixed stratified policy. Bonferroni across folds, not per-digit."""
import numpy as np,json,sys
from sklearn.datasets import load_digits
from crs_v05.localtransfer import audit,bounded_step,predict49,approve
from crs_v05.relationatlas import fit_relation_atlas
from pathlib import Path
def run(seed,folds=4):
 a=load_digits()
 x=a.data/16
 mask=np.zeros((8,8),bool)
 mask[2:6,2:6]=1
 X,Y=x[:,~mask.ravel()],x[:,mask.ravel()]
 data=[]
 for n in (48,96):
  records=[]
  for k in range(10):
   rng=np.random.default_rng(seed)
   # Disjoint sources: never allow an audit label in another class's reference.
   ids=rng.permutation(np.flatnonzero(a.target==k))
   T,H=ids[:n],ids[n:]
   # Reserve separate source pool across all classes by reducing test panel.
   S=np.concatenate([np.random.default_rng(seed).permutation(np.flatnonzero(a.target==j))[-48:] for j in range(10) if j!=k])
   H=H[:-48]
   cold=lambda t,v:np.clip(fit_relation_atlas(None,X[t],Y[t],mode='cold',seed=seed).predict(X[v]),0,1)
   full=cold(T,H)
   groups=np.array_split(T,folds)
   bs=[];ps=[];es=[]
   for c in groups:
    t=T[~np.isin(T,c)]
    v=np.r_[c,H]
    b=cold(t,v)
    p=np.clip(predict49(X[S],Y[S],X[t],Y[t],X[v],seed),0,1)
    es.append(audit(Y[c],b[:len(c)],p[:len(c)],.02)['log_e'])
    bs.append(b[len(c):])
    ps.append(bounded_step(b[len(c):],p[len(c):],.02))
   mse=lambda z:float(np.mean((z-Y[H])**2))
   records.append(dict(k=k,n=n,test=len(H),full=mse(full),baseline=mse(np.mean(bs,0)),candidate=mse(np.mean(ps,0)),logs=es))
  logs=np.sum([r['logs'] for r in records],0)
  ok=approve([r["logs"] for r in records])
  print(seed,n,logs,ok,np.mean([[r[k] for k in ('full','baseline','candidate')] for r in records],0),flush=True)
  for r in records:r["deployed"]=r["candidate"] if ok else r["full"]
  data.append(dict(n=n,logs=logs.tolist(),passed=ok,records=records))
  Path(f'results/seca49/cross{seed}.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':
 for s in map(int,sys.argv[1:]):run(s)
