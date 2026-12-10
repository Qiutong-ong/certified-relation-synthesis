from nonlinear import *
from collections import defaultdict
U=('abs','square','relu','neg'); BOPS=('hypot','mul','sum','max','min')
class Semantic(Graph):
 def __init__(self,kernels,mode):
  self.mode=mode; self.aliases=[]; self.degrees={}; self.pending=defaultdict(list); self.order={}; self.scans=0; self.peak=0; self.recipes_count=0
  super().__init__(kernels)
 def degree(self,i):
  if i not in self.degrees:
   a=self.nodes[i]; op=a[0]
   self.degrees[i]=1 if op=='lin' or op.endswith('win') else self.degree(a[1]) if op=='scale' else self.rd(op,a[1:])
  return self.degrees[i]
 def rd(self,op,args):
  p=self.degree(args[0]);q=self.degree(args[1]) if len(args)>1 else None
  if op in ('abs','relu','neg'):return p
  if op=='square':return None if p is None else 2*p
  if op=='mul':return None if p is None or q is None else p+q
  return p if p==q else None
 def node(self,op,*args):
  if self.mode!='structural':
   a=self.nodes[args[0]]; b=self.nodes[args[1]] if len(args)>1 and op!='scale' else None
   r=None; rule=None
   if op in ('abs','relu') and a[0] in ('abs','relu','square','hypot'):r=args[0];rule='nonnegative'
   elif op=='abs' and a[0]=='neg':r=self.node('abs',a[1]);rule='abs_neg'
   elif op=='neg' and a[0]=='neg':r=a[1];rule='neg_neg'
   elif op=='square' and a[0] in ('abs','neg'):r=self.node('square',a[1]);rule='square_sign'
   elif op=='square' and a[0]=='hypot':r=self.node('sum',self.node('square',a[1]),self.node('square',a[2]));rule='square_hypot'
   elif op=='mul' and args[0]==args[1]:r=self.node('square',args[0]);rule='self_mul'
   elif op in ('max','min') and args[0]==args[1]:r=args[0];rule='idempotent'
   elif op=='sum' and args[0]==args[1]:r=self.node('scale',args[0],2.);rule='self_sum'
   elif op=='hypot' and (a[0] in ('abs','neg') or b[0] in ('abs','neg')):r=self.node('hypot',a[1] if a[0] in ('abs','neg') else args[0],b[1] if b[0] in ('abs','neg') else args[1]);rule='hypot_sign'
   if r is not None:self.aliases.append(((op,*args),r,rule));return r
  return super().node(op,*args)
 def recipes(self,i):
  for op in U:yield(op,i)
  for j in self.parents:
   for op in BOPS:yield(op,i,j)
   if j!=i:yield('sub',i,j);yield('sub',j,i)
 def add(self,i,key):self.candidate(i);self.order[i]=min(key,self.order.get(i,key))
 def promote(self,i):
  if i in self.parents:return
  p=len(self.parents);self.parents.append(i);self.add(i,(p,0))
  for k,a in enumerate(self.recipes(i),1):
   self.recipes_count+=1
   if self.mode=='lazy':self.pending[self.rd(a[0],a[1:])].append(((p,k),a))
   else:self.add(self.node(*a),(p,k))
 def select2(self,X,fit):
  tau=2e-7*(1+max(abs(fit)));dmax=2*max([self.degree(i) or 1 for i in self.parents]);allowed={d for d in range(1,dmax+1) if np.max(abs(fit[8:]-2.**d*fit[:4])) <= (1+2.**d)*tau+1e-12}
  if self.mode=='lazy':
   for d in sorted(allowed)+[None]:
    for key,a in self.pending.pop(d,[]):self.add(self.node(*a),key)
  V=self.matrix(X,'batchcache');self.peak=max(self.peak,V.nbytes)
  cand=self.candidates if self.mode in ('structural','canonical') else [i for i in self.candidates if self.degree(i) is None or self.degree(i) in allowed]
  if self.mode=='lazy':cand=sorted(cand,key=lambda i:self.order[i])
  A=V[:,cand];den=np.sum(A*A,axis=0);dot=A.T@fit;sc=np.divide(dot,den,out=np.zeros_like(den),where=den>1e-18);ss=fit@fit;sse=ss-dot*sc
  possible=np.flatnonzero((sse<=len(X)*tau*tau+1e-12*(1+ss+abs(dot*sc)))&(den>1e-18));err=np.max(abs(A[:,possible]*sc[possible]-fit[:,None]),axis=0) if len(possible) else np.empty(0)
  viable=possible[err<=tau];self.scans+=len(cand)
  return [(cand[j],float(sc[j])) for j in viable],len(cand),len(possible),','.join(map(str,sorted(allowed)))

def run():
 P=np.load(ROOT/'test_patches.npz')['patches'];ts=nonlinear_targets();truth=np.array([[observe(f,p) for p in P] for _,f,_ in ts]);d=pd.read_csv(ROOT/'linear.csv');K=np.load(ROOT/'linear_kernels.npz')['kernels'];base=[impulse_kernel(f) for _,f in source];rows=[];streams=[];audits=[];regs=[];probes=[]
 methods=['structural','canonical','canonical_gate','lazy']
 for seed in range(8):
  rng=np.random.default_rng(7620+seed);X0=np.array([norm(rng.normal(size=D))*rng.uniform(.35,1.7) for _ in range(8)]);X=np.r_[X0,2*X0[:4]];V=np.array([(norm(rng.normal(size=D)) if i<4 else norm(rng.random(D)*(1 if i<6 else -1)))*rng.uniform(.3,2.) for i in range(8)]);extra=rng.normal(size=(64,D))*rng.uniform(.02,2,(64,1));test=np.r_[P,extra];T=np.c_[truth,np.array([[observe(f,p) for p in extra] for _,f,_ in ts])]
  ix=d.index[(d.ordering=='course')&(d.seed==seed)&(d.method=='delta')&d.accepted].tolist();old=base+[K[i] for i in ix];order=np.r_[rng.permutation(7),7+rng.permutation(11)];gs={};init={}
  for m in rng.permutation(methods):
   t=time.perf_counter();gs[m]=Semantic(old,m);init[m]=1000*(time.perf_counter()-t)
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
    a,b=out['structural'],out[m];audits.append(dict(seed=seed,pos=pos,target=name,method=m,accept_equal=a[0]==b[0],max_prediction_difference=np.max(abs(a[1]-b[1])) if a[0] and b[0] else np.nan))
   probes.append(dict(seed=seed,pos=pos,target=name,fit=fit.tolist(),validation=valid.tolist()))
  for m,g in gs.items():
   streams.append(dict(seed=seed,method=m,init_ms=init[m],nodes=len(g.nodes),candidates=len(g.candidates),parents=len(g.parents),work=g.work,recipes=g.recipes_count,aliases=len(g.aliases),pending=sum(map(len,g.pending.values())),cache_bytes=g.peak,scanned=g.scans))
   regs.append(dict(seed=seed,method=m,nodes=g.serialize(),parents=g.parents,aliases=g.aliases,pending=list(g.pending.items())))
  print('seed',seed,flush=True)
 pd.DataFrame(rows).to_csv(ROOT/'results.csv',index=False);pd.DataFrame(streams).to_csv(ROOT/'streams.csv',index=False);pd.DataFrame(audits).to_csv(ROOT/'audit.csv',index=False);(ROOT/'registry.json').write_text(json.dumps(regs));(ROOT/'probes.json').write_text(json.dumps(probes));r=pd.DataFrame(rows);s=pd.DataFrame(streams);print(r.groupby(['method','kind']).accepted.sum());print(r.groupby(['method','seed']).ms.sum().groupby('method').median());print(s.groupby('method').mean(numeric_only=True).to_string());print(pd.DataFrame(audits).groupby('method').agg({'accept_equal':'sum','max_prediction_difference':'max'}))
if __name__=='__main__':run()
