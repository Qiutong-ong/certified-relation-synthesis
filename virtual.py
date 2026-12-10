from semantic import *
# Virtual recipes are packed descriptors, not executable nodes. Admit only a matching recipe.
OPS=['direct','abs','square','relu','hypot','mul','sum','max','min','sub']
class Virtual(Semantic):
 def __init__(self,kernels,mode='virtual'):
  self.groups2={};self.pvalues=[];self.parentpos={};self.X2=None;self.packed=0;self.skipped=0;self.evaluated=0;self.peak_packed=0;self.blocks=defaultdict(list);self.meta={};self.skip_aliases=[]
  super().__init__(kernels,mode)
 def promote(self,i):
  if i in self.parents:return
  p=len(self.parents);self.parents.append(i);self.parentpos[i]=p
  # Pack one batch of descriptors by degree. 64-bit rank records the original recipe order.
  rows=defaultdict(list); d=self.degree(i)
  rows[d].append((0,p,p,p*100000));
  nonnegative=self.nodes[i][0] in ('abs','relu','square','hypot')
  for k,op in enumerate(U,1):
   self.recipes_count+=1
   if op=='neg' or (nonnegative and op in ('abs','relu')):
    self.skipped+=1;self.skip_aliases.append((p,op,p,'proportional or nonnegative'));continue
   rows[self.rd(op,(i,))].append((OPS.index(op),p,p,p*100000+k))
  k=4
  for j,h in enumerate(self.parents):
   for op in BOPS:
    k+=1;self.recipes_count+=1
    if j==p and op in ('mul','sum','max','min','hypot'):
     self.skipped+=1;self.skip_aliases.append((p,op,j,'self identity or proportional'));continue
    rows[self.rd(op,(i,h))].append((OPS.index(op),p,j,p*100000+k))
   if j!=p:
    for a,b in [(p,j),(j,p)]:
     k+=1;self.recipes_count+=1;rows[self.rd('sub',(i,h))].append((9,a,b,p*100000+k))
  for deg,rr in rows.items():
   arr=np.array(rr,dtype=np.int32);self.blocks[deg].append(arr);self.packed+=len(arr)
 def reset_panel(self):
  # Requeue already packed recipes; retain accepted graph and unmaterialized recipe blocks.
  for deg,(desc,A,den) in self.groups2.items():self.blocks[deg].append(desc)
  self.groups2.clear();self.pvalues=[];self.X2=None
 def select2(self,X,fit):
  tau=2e-7*(1+max(abs(fit)));dmax=2*max([self.degree(i) or 1 for i in self.parents]);allowed={d for d in range(1,dmax+1) if np.max(abs(fit[8:]-2.**d*fit[:4])) <= (1+2.**d)*tau+1e-12}
  if self.X2 is None:self.X2=X.copy()
  elif not np.array_equal(X,self.X2):raise ValueError('new probe panel needs a new index')
  for i in self.parents[len(self.pvalues):]:self.pvalues.append(self.evalone(i,X))
  P=np.asarray(self.pvalues);best=None;scanned=checks=0;ss=fit@fit
  for deg in sorted(allowed)+[None]:
   if self.blocks.get(deg):
    desc=np.concatenate(self.blocks.pop(deg));A=np.empty((len(desc),len(X)))
    for o in np.unique(desc[:,0]):
     ix=np.flatnonzero(desc[:,0]==o);a=P[desc[ix,1]];b=P[desc[ix,2]];op=OPS[o]
     if op=='direct':v=a
     elif op=='abs':v=abs(a)
     elif op=='square':v=a*a
     elif op=='relu':v=np.maximum(a,0)
     else:v={'hypot':np.hypot,'mul':np.multiply,'sum':np.add,'max':np.maximum,'min':np.minimum,'sub':np.subtract}[op](a,b)
     A[ix]=v
    den=np.einsum('ij,ij->i',A,A);self.work+=len(desc)*len(X);self.evaluated+=len(desc)
    if deg in self.groups2:
     old,B,bd=self.groups2[deg];desc=np.concatenate((old,desc));A=np.concatenate((B,A));den=np.r_[bd,den]
    self.groups2[deg]=(desc,A,den)
   if deg not in self.groups2:continue
   desc,A,den=self.groups2[deg];dot=A@fit;sc=np.divide(dot,den,out=np.zeros_like(den),where=den>1e-18);sse=ss-dot*sc;possible=np.flatnonzero((sse<=len(X)*tau*tau+1e-12*(1+ss+abs(dot*sc)))&(den>1e-18));err=np.max(abs(A[possible]*sc[possible,None]-fit),axis=1) if len(possible) else np.empty(0);viable=possible[err<=tau];scanned+=len(desc);checks+=len(possible)
   if len(viable):
    j=viable[np.argmin(desc[viable,3])];rank=desc[j,3]
    if best is None or rank<best[0]:best=(rank,desc[j].copy(),float(sc[j]))
  self.scans+=scanned;self.peak=max(self.peak,sum(a.nbytes for _,a,_ in self.groups2.values()));self.peak_packed=max(self.peak_packed,sum(a.nbytes+v.nbytes+d.nbytes for a,v,d in self.groups2.values())+sum(a.nbytes for chunks in self.blocks.values() for a in chunks))
  hits=[]
  if best is not None:
   _,desc,scale=best;op=OPS[desc[0]];i,j=self.parents[desc[1]],self.parents[desc[2]];node=i if op=='direct' else self.node(op,i) if op in ('abs','square','relu') else self.node(op,i,j);hits=[(node,scale)]
  return hits,scanned,checks,','.join(map(str,sorted(allowed)))

class Strong(Graph):
 def __init__(self,kernels):
  self.peak=0;self.scans=0;self.aliases=[];self.pending={};super().__init__(kernels)
 @property
 def recipes_count(self):
  n=len(self.parents);return 7*n*(n+1)//2+2*n
 def select2(self,X,fit):
  hits,sc,checks=self.select(X,fit,'batch_index');self.peak=max(self.peak,self.cache.nbytes+self.indexA.nbytes+self.indexden.nbytes);self.scans+=len(self.candidates)
  return [(self.candidates[j],float(sc[j])) for j in hits],len(self.candidates),checks,''
def run():
 P=np.load(ROOT/'test_patches.npz')['patches'];ts=nonlinear_targets();truth=np.array([[observe(f,p) for p in P] for _,f,_ in ts]);d=pd.read_csv(ROOT/'linear.csv');K=np.load(ROOT/'linear_kernels.npz')['kernels'];base=[impulse_kernel(f) for _,f in source];rows=[];streams=[];audits=[];regs=[];probes=[]
 methods=['baseline','virtual']
 for seed in range(8):
  rng=np.random.default_rng(7620+seed);X0=np.array([norm(rng.normal(size=D))*rng.uniform(.35,1.7) for _ in range(8)]);X=np.r_[X0,2*X0[:4]];V=np.array([(norm(rng.normal(size=D)) if i<4 else norm(rng.random(D)*(1 if i<6 else -1)))*rng.uniform(.3,2.) for i in range(8)]);extra=rng.normal(size=(64,D))*rng.uniform(.02,2,(64,1));test=np.r_[P,extra];T=np.c_[truth,np.array([[observe(f,p) for p in extra] for _,f,_ in ts])]
  ix=d.index[(d.ordering=='course')&(d.seed==seed)&(d.method=='delta')&d.accepted].tolist();old=base+[K[i] for i in ix];order=np.r_[rng.permutation(7),7+rng.permutation(11)];gs={};init={}
  for m in rng.permutation(methods):
   t=time.perf_counter();gs[m]=Virtual(old,m) if m=='virtual' else Strong(old);init[m]=1000*(time.perf_counter()-t)
  for pos,idx in enumerate(order):
   name,f,kind=ts[idx];out={}
   for m in rng.permutation(methods):
    g=gs[m];before=g.work;t=time.perf_counter();fit=np.array([observe(f,x) for x in X]);valid=np.array([observe(f,x) for x in V]);hits,scanned,checks,degree=g.select2(X,fit);ok=False;j=-1;a=0.;ve=np.nan;pred=None
    if hits:
     j,a=hits[0];ve=float(np.max(abs(g.evalone(j,V)*a-valid)));ok=ve<=2e-7*(1+max(abs(valid)))
     if ok:g.promote(j if abs(a-1)<1e-10 else g.node('scale',j,a))
    ms=1000*(time.perf_counter()-t)
    if ok:pred=g.evalone(j,test)*a
    te=float(np.max(abs(pred-T[idx]))) if ok else np.nan
    rows.append(dict(seed=seed,pos=pos,target=name,kind=kind,method=m,accepted=ok,reads=20,nodes=len(g.nodes),parents=len(g.parents),scanned=scanned,checks=checks,degree=degree,ms=ms,work=g.work-before,validation_error=ve,test_maxerror=te,chosen=j,scale=a,expression=g.expression(j) if ok else ''));out[m]=(ok,pred)
   for m in methods[1:]:
    a,b=out['baseline'],out[m];audits.append(dict(seed=seed,pos=pos,target=name,method=m,accept_equal=a[0]==b[0],max_prediction_difference=np.max(abs(a[1]-b[1])) if a[0] and b[0] else np.nan))
   probes.append(dict(seed=seed,pos=pos,target=name,fit=fit.tolist(),validation=valid.tolist()))
  for m,g in gs.items():
   streams.append(dict(seed=seed,method=m,init_ms=init[m],nodes=len(g.nodes),candidates=len(g.candidates),parents=len(g.parents),work=g.work,recipes=g.recipes_count,aliases=len(g.aliases),pending=sum(map(len,g.pending.values())),packed=getattr(g,'packed',0),skipped=getattr(g,'skipped',0),evaluated=getattr(g,'evaluated',0),packed_peak=getattr(g,'peak_packed',0),cache_bytes=g.peak,scanned=g.scans))
   regs.append(dict(seed=seed,method=m,nodes=g.serialize(),parents=g.parents,aliases=g.aliases,pending=list(g.pending.items()),skip_aliases=getattr(g,'skip_aliases',[])))
  print('seed',seed,flush=True)
 pd.DataFrame(rows).to_csv(ROOT/'virtual_results.csv',index=False);pd.DataFrame(streams).to_csv(ROOT/'virtual_streams.csv',index=False);pd.DataFrame(audits).to_csv(ROOT/'virtual_audit.csv',index=False);(ROOT/'virtual_registry.json').write_text(json.dumps(regs));(ROOT/'virtual_probes.json').write_text(json.dumps(probes));r=pd.DataFrame(rows);s=pd.DataFrame(streams);print(r.groupby(['method','kind']).accepted.sum());print(r.groupby(['method','seed']).ms.sum().groupby('method').median());print(s.groupby('method').mean(numeric_only=True).to_string());print(pd.DataFrame(audits).groupby('method').agg({'accept_equal':'sum','max_prediction_difference':'max'}))
if __name__=='__main__':run()
