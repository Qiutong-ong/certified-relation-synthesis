"""Use one-coordinate range index to preserve the original ordered, strict L-infinity tolerance dedup.
Tolerance proximity is NOT a mathematical equivalence relation; keep original greedy semantics.
"""
from inverse import *

def unique_kernels(kernels,tol=1e-9):
 K=np.asarray(kernels,dtype=float)
 if len(K)==0:return []
 if not np.all(np.isfinite(K)):
  keep=[]
  for i,k in enumerate(K):
   if not any(np.max(abs(k-K[j]))<tol for j in keep):keep.append(i)
  return keep
 # Choose a coordinate with many distinguishable values; candidate check uses all coordinates.
 # Sorting by value is only an index, not a change in admission order.
 count=np.array([len(np.unique(K[:,j])) for j in range(K.shape[1])]);c=int(np.argmax(count));v=K[:,c];ix=np.argsort(v);s=v[ix];lo=np.searchsorted(s,np.nextafter(v-tol,-np.inf),'left');hi=np.searchsorted(s,np.nextafter(v+tol,np.inf),'right');kept=np.zeros(len(K),bool);out=[]
 for i,(l,h) in enumerate(zip(lo,hi)):
  j=ix[l:h];j=j[kept[j]]
  if len(j) and np.any(np.max(abs(K[j]-K[i]),axis=1)<tol):continue
  kept[i]=True;out.append(i)
 return out

def install_kernels(g,kernels):
 windows=list(g.nodes);g.nodes=[];g.parents=[];g.parentpos={};g.degrees={}
 for j in unique_kernels(kernels):
  i=len(g.nodes);g.nodes.append(('lin',np.array(kernels[j])));g.promote(i)
 for w in windows:
  i=len(g.nodes);g.nodes.append(w);g.promote(i)
class FastInverse(Inverse):
 def __init__(self,kernels,block=64,extremes=True):
  super().__init__([],block,extremes);install_kernels(self,kernels)
class FastPrefix(Prefix):
 def __init__(self,kernels,block=64,budget=2*1024**2):
  super().__init__([],block,budget);install_kernels(self,kernels)
class FastTargeted(Targeted):
 def __init__(self,kernels,block=64):
  super().__init__([],block);install_kernels(self,kernels)

if __name__=='__main__':
 rng=np.random.default_rng(712);rows=[]
 for n in [32,128,512,1024]:
  for seed in range(3):
   K=rng.normal(size=(n,49));K[1]=K[0];K[3]=K[2]+.7e-9;K[4]=K[2]+1.4e-9;K[6]=K[5];K[7]=K[5]+1e-9
   # Include deliberately nontransitive tolerance and identical first coordinates.
   if seed==1:K[:,0]=0
   if seed==2:K[:,:40]=0
   t=time.perf_counter();a=Inverse(K,block=64);old=(time.perf_counter()-t)*1000;t=time.perf_counter();b=FastInverse(K,block=64);new=(time.perf_counter()-t)*1000
   rows.append(dict(n=n,seed=seed,old_ms=old,new_ms=new,same=a.serialize()==b.serialize() and a.parents==b.parents,retained=len(b.parents)))
 pd.DataFrame(rows).to_csv(ROOT/'init_audit.csv',index=False);print(pd.DataFrame(rows).groupby('n')[['old_ms','new_ms','same']].median())
