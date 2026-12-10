from experiment import *
# A relation is a normalized executable direction plus parent IDs, not the entire span.
def canon(v):
 v=norm(v); i=np.argmax(abs(v));return v*np.sign(v[i])
def insert(lst,v):
 if np.linalg.norm(v)<1e-10:return False
 v=canon(v)
 if lst and np.max(np.abs(np.array(lst)@v))>1-1e-12:return False
 lst.append(v);return True
def dictionary(lib):
 atoms=[]
 for a in lib:insert(atoms,a)
 for i,a in enumerate(lib):
  for b in lib[i:]:
   q=product(a,b)
   if q is not None:insert(atoms,q)
 return np.array(atoms)
def sparse_run(f,atoms,method,rng):
 X=[]; y=[]; log=[]; start=time.perf_counter(); C=atoms; success=False; mode='fallback'; k=np.zeros(D)
 def take(v,role):
  v=norm(v); z=observe(f,v);X.append(v);y.append(z);log.append((v.copy(),z,role));return z
 yy,xx=np.mgrid[-3:4,-3:4]
 for v in [np.ones(D),xx.ravel(),yy.ravel()]:take(v,'initial')
 def candidates():
  A=np.array(X)@C.T; b=np.array(y); denom=np.sum(A*A,axis=0); scale=np.divide(A.T@b,denom,out=np.zeros_like(denom),where=denom>1e-18)
  errors=np.max(abs(A*scale-b[:,None]),axis=0); viable=np.flatnonzero(errors<=1e-8*(1+max(abs(b))))
  return viable,scale,denom
 def check(k):
  ok=True
  # general signed, positive and negative and sparse probes to test scope; independent of fitting
  for t in range(8):
   v=rng.normal(size=D) if t<4 else (rng.random(D) if t<6 else -rng.random(D))
   v=norm(v); z=take(v,'check');ok &= abs(z-v@k)<=1e-8*(1+abs(z))
  return ok
 for i in range(4):
  v,sc,den=candidates()
  if len(v)==0:break
  if len(v)==1 and den[v[0]]>1e-12:
   k=sc[v[0]]*C[v[0]]
   if check(k):success=True;mode='atom';break
   else:break
  if method.startswith('designed'):
   # if amplitudes remain unobserved, maximize the energy in the unseen directions;
   # otherwise select a separating direction between two competing scaled predictions
   Q=basis(X); W=C[v]-C[v]@Q@Q.T
   if len(v)>1 and np.all(den[v]>1e-12) and np.max(np.abs(sc[v]))>1e-10:
    p=C[v]*sc[v,None]; q=p[0]-p[np.argmax(np.linalg.norm(p-p[0],axis=1))]; q=q-Q@(Q.T@q)
    if np.linalg.norm(q)<1e-10:q=rng.normal(size=D)
   else:
    _,_,V=svd(W,full_matrices=False);q=V[0] if np.linalg.norm(W)>1e-10 else rng.normal(size=D)
   take(q,'discriminate')
  else:take(rng.normal(size=D),'discriminate')
 if not success:
  # refit in full space only when no candidate survives; reuse observations
  A=np.array(X); Z=null_space(A,rcond=1e-9)
  for q in Z.T:take(q,'full')
  k=np.linalg.lstsq(np.array(X),np.array(y),rcond=1e-9)[0];fitok=np.max(np.abs(np.array(X)@k-y))<=1e-8*(1+max(abs(np.array(y))))
  success=check(k) and fitok
 return k,success,len(y),mode,log,time.perf_counter()-start

def main():
 prefix=os.getenv('ORDER_MODE',''); P=np.load(ROOT/'test_patches.npz')['patches'];lib0=[impulse_kernel(f) for _,f in source]; frozen=dictionary(lib0);print('initial atoms',len(frozen));rows=[];ks=[];logs=[]
 for seed in range(8):
  rnd=np.random.default_rng(500+seed);order=rnd.permutation(26) if prefix=='mixed' else np.r_[rnd.permutation(12),12+rnd.permutation(10),22+rnd.permutation(4)]
  methods=['designed_growing','random_growing','designed_frozen','random_frozen','impulse_scalar','impulse_frame'];libs={m:list(lib0) for m in methods[:2]};cache={m:frozen for m in libs}
  for pos,idx in enumerate(order):
   name,f,kind=targets[idx];truth=np.array([observe(f,p) for p in P]);truek=impulse_kernel(f)
   for mi,m in enumerate(methods):
    rng=np.random.default_rng(71234+seed*1000+idx*10+mi);tt=time.perf_counter(); comp=0.;
    if m.startswith('impulse'):
     # frame exposes 49 output values at once, scalar variant uses 49 independent impulse calls; same 8 validation reads.
     k=impulse_kernel(f) if m=='impulse_frame' else np.array([observe(f,q) for q in np.eye(D)])
     log=[(q,z,'impulse') for q,z in zip(np.eye(D),k)];ok=True
     for t in range(8):
      q=norm(rng.normal(size=D) if t<4 else (rng.random(D) if t<6 else -rng.random(D)));z=observe(f,q);log.append((q,z,'check'));ok &= abs(z-q@k)<=1e-8*(1+abs(z))
     reads=57; mode='full';elapsed=time.perf_counter()-tt;calls=9 if m=='impulse_frame' else reads
    else:
     k,ok,reads,mode,log,elapsed=sparse_run(f,cache.get(m,frozen),m,rng);calls=reads
     if ok and m in libs:
      if insert(libs[m],k):
       t=time.perf_counter();cache[m]=dictionary(libs[m]);comp=time.perf_counter()-t
    pred=P@k;rows.append(dict(seed=seed,order=pos,target=name,kind=kind,method=m,accepted=ok,reads=reads,calls=calls,mode=mode,mae=np.mean(abs(truth-pred)),maxerror=np.max(abs(truth-pred)),kernel_error=np.linalg.norm(k-truek),time_ms=(elapsed+comp)*1000,compile_ms=comp*1000,atoms=len(cache.get(m,frozen))));ks.append(k);logs.append(log)
 d=pd.DataFrame(rows);d.to_csv(ROOT/(prefix+'sparse_results.csv'),index=False);np.savez_compressed(ROOT/(prefix+'sparse_kernels.npz'),kernels=ks);np.savez_compressed(ROOT/(prefix+'sparse_probes.npz'),offsets=np.cumsum([0]+[len(p) for p in logs]),inputs=np.array([v for p in logs for v,_,_ in p]),outputs=np.array([z for p in logs for _,z,_ in p]),roles=np.array([r for p in logs for _,_,r in p]));print(d.groupby(['kind','method'])[['reads','calls','accepted','mae','time_ms','compile_ms']].mean().to_string());print(d.groupby(['kind','method','mode']).size().to_string()); print('max accepted error',d[(d.kind!='nonlinear')&d.accepted].maxerror.max());print('nonlinear accepted',d[(d.kind=='nonlinear')&d.accepted][['target','method','mae']])
if __name__=='__main__':main()
