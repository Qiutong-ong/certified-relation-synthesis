from sparse import *
class Bank:
 def __init__(self,base,mode):
  self.mode=mode;self.lib=[];self.atoms=[];self.pairs=0;self.C=np.empty((0,D))
  t=time.perf_counter()
  if mode=='rebuild':
   for a in base:insert(self.lib,a)
   self.C=dictionary(self.lib);n=len(self.lib);self.pairs=n*(n+1)//2
  else:
   for a in base:self.add(a)
  self.init_s=time.perf_counter()-t
 def add(self,k):
  if not insert(self.lib,k):return False
  n=len(self.lib)
  if self.mode=='rebuild':
   self.pairs+=n*(n+1)//2;self.C=dictionary(self.lib)
  else:
   insert(self.atoms,self.lib[-1])
   for a in self.lib:
    self.pairs+=1;q=product(a,self.lib[-1])
    if q is not None:insert(self.atoms,q)
   self.C=np.array(self.atoms)
  return True

def main():
 P=np.load(ROOT/'test_patches.npz')['patches'];truth=[np.array([observe(f,p) for p in P]) for _,f,_ in targets];base=[impulse_kernel(f) for _,f in source];rows=[];audit=[];saved=[];streams=[]
 for ordering in ['course','mixed']:
  for seed in range(8):
   rng=np.random.default_rng(500+seed);order=rng.permutation(26) if ordering=='mixed' else np.r_[rng.permutation(12),12+rng.permutation(10),22+rng.permutation(4)]
   banks={m:Bank(base,m) for m in ['rebuild','delta']}
   for pos,idx in enumerate(order):
    name,f,kind=targets[idx];outcomes={}
    for m in (['rebuild','delta'] if (pos+seed)%2==0 else ['delta','rebuild']):
     b=banks[m];cnt=b.pairs;t=time.perf_counter();k,ok,reads,mode,log,el=sparse_run(f,b.C,'random_growing',np.random.default_rng(98765+seed*1000+idx));ct=time.perf_counter();changed=b.add(k) if ok else False;comp=time.perf_counter()-ct;total=time.perf_counter()-t;err=np.max(abs(P@k-truth[idx]));rows.append(dict(ordering=ordering,seed=seed,pos=pos,target=name,kind=kind,method=m,accepted=ok,reads=reads,mode=mode,ms=1000*total,compile_ms=1000*comp,pairs=b.pairs-cnt,atoms=len(b.C),changed=changed,maxerror=err));saved.append(k);outcomes[m]=(k,ok,reads)
    a,b=banks['rebuild'].C,banks['delta'].C
    gap=max(np.max(1-np.max(abs(a@b.T),axis=1)),np.max(1-np.max(abs(a@b.T),axis=0)))
    x,y=outcomes['rebuild'],outcomes['delta'];audit.append(dict(ordering=ordering,seed=seed,pos=pos,atom_counts_equal=len(a)==len(b),max_direction_gap=gap,accept_equal=x[1]==y[1],reads_equal=x[2]==y[2],kernel_diff=np.max(abs(x[0]-y[0])) if x[1] and y[1] else np.nan))
   for m,b in banks.items():streams.append(dict(ordering=ordering,seed=seed,method=m,init_ms=b.init_s*1000,pairs_total=b.pairs,lib=len(b.lib),atoms=len(b.C)))
 pd.DataFrame(rows).to_csv(ROOT/'linear.csv',index=False);pd.DataFrame(audit).to_csv(ROOT/'linear_audit.csv',index=False);pd.DataFrame(streams).to_csv(ROOT/'linear_stream.csv',index=False);np.savez_compressed(ROOT/'linear_kernels.npz',kernels=saved)
 d=pd.DataFrame(rows);print(d.groupby(['ordering','method'])[['reads','ms','compile_ms','pairs']].mean());print(pd.DataFrame(audit).describe(include='all').to_string());print(pd.DataFrame(streams).groupby(['ordering','method'])[['init_ms','pairs_total']].mean())
if __name__=='__main__':main()
