from inverse import *
from fast_init import FastInverse,FastPrefix,FastTargeted
import gc

def run():
 patches=np.load(ROOT/'test_patches.npz')['patches'];base=[impulse_kernel(f) for _,f in source];ts=nonlinear_targets();rows=[];audit=[]
 for n in (64,256,512,1024):
  for seed in range(2):
   rng=np.random.default_rng(9100+seed);kernels=base+[norm(patches[j%len(patches)]+.05*rng.normal(size=D)) for j in range(n-9-len(base))];a=kernels[-1].reshape(7,7);b=kernels[-2].reshape(7,7)
   def A(x):return cv2.filter2D(x,-1,a,borderType=B)
   def B1(x):return cv2.filter2D(x,-1,b,borderType=B)
   targets0=[ts[0],('late_mul',lambda x:1.7*A(x)*B1(x),'late'),('late_hypot',lambda x:-.8*np.hypot(A(x),B1(x)),'late'),('late_max',lambda x:np.maximum(A(x),B1(x)),'late'),('late_min',lambda x:np.minimum(A(x),B1(x)),'late'),ts[15]]
   X0=np.array([norm(rng.normal(size=D))*rng.uniform(.35,1.7) for _ in range(8)]);X=np.r_[X0,2*X0[:4]];V=rng.normal(size=(8,D))*.2;test=np.r_[patches[:64],rng.normal(size=(32,D))*.3];out={};methods=['prefix','targeted','fast_inverse']
   for m in rng.permutation(methods):
    t=time.perf_counter();g=FastPrefix(kernels,block=64,budget=2*1024**2) if m=='prefix' else FastTargeted(kernels,block=64) if m=='targeted' else FastInverse(kernels,block=64) if m=='fast_inverse' else Inverse(kernels,block=64,extremes=m=='inverse');init=1000*(time.perf_counter()-t);accepted=[];preds=[];elapsed=0
    for name,f,kind in targets0:
     t=time.perf_counter();fit=np.array([observe(f,x) for x in X]);valid=np.array([observe(f,x) for x in V]);hits,*_=g.select2(X,fit);ok=False;pred=None
     if hits:
      j,c=hits[0];ok=np.max(abs(g.evalone(j,V)*c-valid))<=2e-7*(1+max(abs(valid)))
     elapsed+=1000*(time.perf_counter()-t)
     if ok:pred=g.evalone(j,test)*c
     accepted.append(bool(ok));preds.append(pred)
    rows.append(dict(n=n,seed=seed,method=m,init_ms=init,query_ms=elapsed,total_ms=init+elapsed,generated=g.generated,evals=g.work,scanned=g.scans,cache_bytes=g.peak_retained,max_block_bytes=g.max_block_bytes,pair_tests=getattr(g,'pair_tests',0),join_queries=getattr(g,'join_queries',0),inv_queries=getattr(g,'inv_queries',0),inv_pairs=getattr(g,'inv_pairs',0),dom_tests=getattr(g,'dom_tests',0),accepted=sum(accepted)))
    out[m]=(accepted,preds);del g;gc.collect()
   for m in methods[1:]:
    a0,b0=out['prefix'],out[m];ds=[np.max(abs(x-y)) for x,y in zip(a0[1],b0[1]) if x is not None and y is not None];audit.append(dict(n=n,seed=seed,method=m,accept_equal=a0[0]==b0[0],accepts=str(b0[0]),maxdiff=max(ds,default=0)))
   print(n,seed,flush=True);pd.DataFrame(rows).to_csv(ROOT/'fair.csv',index=False);pd.DataFrame(audit).to_csv(ROOT/'fair_audit.csv',index=False)
 print(pd.DataFrame(rows).groupby(['n','method'])[['total_ms','query_ms','generated','pair_tests','dom_tests','inv_queries','accepted']].median().to_string());print(pd.DataFrame(audit).groupby('method').accept_equal.sum())
if __name__=='__main__':run()
