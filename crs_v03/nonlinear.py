from incremental import *
# This graph is append-only. A candidate may be composed from admitted relations only.
# Cache stores *predictions*, never black-box observations. Each target is queried anew.
from itertools import combinations_with_replacement
from scipy.spatial import cKDTree

def nonlinear_targets():
 sx=sob(1,0); sy=sob(0,1); gx=sch(1,0); gy=sch(0,1); g=gauss(3,0); b=box(3)
 return [
 ('abs_sobel',lambda x:np.abs(sx(x)),'native_expr'),
 ('hypot_sobel',lambda x:np.hypot(sx(x),sy(x)),'native_expr'),
 ('abs_scharr',lambda x:np.abs(gx(x)),'native_expr'),
 ('hypot_scharr',lambda x:np.hypot(gx(x),gy(x)),'native_expr'),
 ('median3',lambda x:cv2.medianBlur(x.astype(np.float32),3),'native_expr'),
 ('dilate3',lambda x:cv2.dilate(x,np.ones((3,3),np.uint8),borderType=B),'native_expr'),
 ('erode3',lambda x:cv2.erode(x,np.ones((3,3),np.uint8),borderType=B),'native_expr'),
 ('morph_gradient3',lambda x:cv2.morphologyEx(x,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8),borderType=B),'compound_expr'),
 ('square_sobel',lambda x:cv2.multiply(sx(x),sx(x)),'compound_expr'),
 ('product_sobel',lambda x:cv2.multiply(sx(x),sy(x)),'compound_expr'),
 ('abs_gauss_scharr',lambda x:np.abs(gx(g(x))),'compound_expr'),
 ('hypot_box_scharr',lambda x:np.hypot(gx(b(x)),gy(b(x))),'compound_expr'),
 ('square_hypot_sobel',lambda x:cv2.multiply(np.hypot(sx(x),sy(x)),np.hypot(sx(x),sy(x))),'compound_expr'),
 ('product_abs_sobel_box',lambda x:cv2.multiply(np.abs(sx(x)),b(x)),'compound_expr'),
 ('relu_scharr',lambda x:np.maximum(gx(x),0),'compound_expr'),
 ('bilateral5',lambda x:cv2.bilateralFilter(x.astype(np.float32),5,.12,2),'negative'),
 ('exp_sobel',lambda x:np.exp(sx(x)),'negative'),
 ('threshold_center',lambda x:cv2.threshold(x,.08,1,cv2.THRESH_BINARY)[1],'negative')]

class Graph:
 def __init__(self,kernels):
  self.nodes=[]; self.ids={};self.parents=[];self.candidates=[];self.cset=set();self.cache=None;self.X=None;self.work=0;self.total_nodes=0;self.indexA=None;self.indexden=None;self.indexids=None;self.indexX=None;self.depths=[];self.groups={};self.trees=[];self.tree_scans=0
  # Kernel scales are physical, not canonical directions. Merge exact-equivalent leaves by tolerance.
  for k in kernels:
   if any(self.nodes[i][0]=='lin' and np.max(abs(k-self.nodes[i][1]))<1e-9 for i in self.parents):continue
   i=len(self.nodes);self.nodes.append(('lin',np.array(k)));self.promote(i)
  # Generic fixed square windows for order statistics, not learned from target source code.
  for size in [3,5,7]:
   sel=np.arange(D).reshape(7,7)[3-size//2:4+size//2,3-size//2:4+size//2].ravel()
   for op in ['minwin','maxwin','medianwin']:
    i=len(self.nodes);self.nodes.append((op,sel));self.promote(i)
 def node(self,op,*args):
  if op in ['hypot','mul','sum','max','min']:args=tuple(sorted(args))
  key=(op,*args)
  if key not in self.ids:self.ids[key]=len(self.nodes);self.nodes.append(key)
  return self.ids[key]
 def candidate(self,i):
  if i not in self.cset:self.cset.add(i);self.candidates.append(i)
 def promote(self,i):
  if i in self.parents:return
  self.parents.append(i);self.candidate(i)
  for op in ['abs','square','relu','neg']:self.candidate(self.node(op,i))
  for j in self.parents:
   for op in ['hypot','mul','sum','max','min']:self.candidate(self.node(op,i,j))
   if j!=i:
    self.candidate(self.node('sub',i,j));self.candidate(self.node('sub',j,i))
 def val(self,i,X,V):
  a=self.nodes[i];op=a[0]
  if op=='lin':return X@a[1]
  if op=='minwin':return X[:,a[1]].min(axis=1)
  if op=='maxwin':return X[:,a[1]].max(axis=1)
  if op=='medianwin':return np.median(X[:,a[1]],axis=1)
  p=V[:,a[1]]
  if op=='abs':return abs(p)
  if op=='square':return p*p
  if op=='relu':return np.maximum(p,0)
  if op=='neg':return -p
  if op=='scale':return p*a[2]
  q=V[:,a[2]]
  return {'hypot':np.hypot,'mul':np.multiply,'sum':np.add,'max':np.maximum,'min':np.minimum,'sub':np.subtract}[op](p,q)
 def batch(self,X,V,start,n):
  # Build the execution schedule once per appended expression, group by DAG depth and operation.
  for i in range(len(self.depths),n):
   a=self.nodes[i];op=a[0];depth=0 if op=='lin' or op.endswith('win') else 1+max(self.depths[j] for j in (a[1:2] if op=='scale' else a[1:]))
   self.depths.append(depth);self.groups.setdefault((depth,op),[]).append(i)
  for depth,op in sorted(self.groups):
   ids=np.array([i for i in self.groups[(depth,op)] if i>=start],dtype=int)
   if not len(ids):continue
   args=[self.nodes[i] for i in ids]
   if op=='lin':V[:,ids]=X@np.array([a[1] for a in args]).T
   elif op.endswith('win'):
    for i in ids:V[:,i]=self.val(i,X,V)
   else:
    p=V[:,[a[1] for a in args]]
    if op=='abs':out=abs(p)
    elif op=='square':out=p*p
    elif op=='relu':out=np.maximum(p,0)
    elif op=='neg':out=-p
    elif op=='scale':out=p*np.array([a[2] for a in args])
    else:
     q=V[:,[a[2] for a in args]];out={'hypot':np.hypot,'mul':np.multiply,'sum':np.add,'max':np.maximum,'min':np.minimum,'sub':np.subtract}[op](p,q)
    V[:,ids]=out
 def matrix(self,X,mode):
  n=len(self.nodes);c=0
  # Same probe panel is reused across tasks, never reuse observed y.
  if mode in ['cache','batchcache'] and self.cache is not None and np.array_equal(X,self.X):c=self.cache.shape[1]
  V=np.empty((len(X),n))
  if c==n and c:
   self.total_nodes+=n*len(X);return self.cache
  if c:V[:,:c]=self.cache
  if mode in ['batchcache','batchfull']:self.batch(X,V,c,n)
  else:
   for i in range(c,n):V[:,i]=self.val(i,X,V)
  if mode in ['cache','batchcache']:self.cache=V;self.X=X.copy()
  self.work+=(n-c)*len(X);self.total_nodes+=n*len(X)
  return V
 def select(self,X,fit,method):
  V=self.matrix(X,{'recompute':'recompute','vectorized':'batchfull','batch_index':'batchcache','tree':'batchcache'}.get(method,'cache'))
  if method in ['indexed','batch_index','tree']:
   if self.indexX is None or not np.array_equal(X,self.indexX):
    self.indexA=None;self.indexden=None;self.indexids=None;self.indexX=X.copy();self.trees=[]
   if self.indexids!=len(self.candidates):
    # Store candidate predictions in columns, and their squared norms. Only new candidate columns are calculated.
    old=0 if self.indexA is None else self.indexA.shape[1]
    a=V[:,self.candidates[old:]];den=np.sum(a*a,axis=0)
    self.indexA=a if old==0 else np.column_stack((self.indexA,a))
    self.indexden=den if old==0 else np.r_[self.indexden,den];self.indexids=len(self.candidates)
    if method=='tree':
     nz=np.flatnonzero(den>1e-18)
     if len(nz):self.trees.append((cKDTree((a[:,nz]/np.sqrt(den[nz])).T),old+nz))
   A=self.indexA;den=self.indexden
  else:A=V[:,self.candidates];den=np.sum(A*A,axis=0)
  if method=='tree':
   tau=2e-7*(1+max(abs(fit)));yn=np.linalg.norm(fit)
   # A fit passing the max-residual bound must lie within this chord radius of ±normalized y.
   radius=np.sqrt(2*len(X))*tau/max(yn,1e-300)+1e-10
   if radius>=2 or yn==0:possible=np.flatnonzero(den>1e-18)
   else:
    q=fit/yn;hits=[]
    for tree,ids in self.trees:
     for sign in [1,-1]:hits.extend(ids[tree.query_ball_point(sign*q,radius,eps=0)])
    possible=np.unique(hits).astype(int)
   self.tree_scans+=len(possible)
   sc=np.zeros(len(den));sc[possible]=(A[:,possible].T@fit)/den[possible]
   err=np.max(abs(A[:,possible]*sc[possible]-fit[:,None]),axis=0) if len(possible) else np.empty(0)
   return possible[err<=tau],sc,len(possible)
  dot=A.T@fit;sc=np.divide(dot,den,out=np.zeros_like(den),where=den>1e-18);tau=2e-7*(1+max(abs(fit)))
  if method in ['indexed','batch_index']:
   # SSE bound is a necessary condition; keep a conservative floating-point margin, then check original max residual.
   ss=fit@fit;sse=ss-dot*sc;possible=np.flatnonzero((sse<=len(X)*tau*tau+1e-12*(1+ss+abs(dot*sc)))&(den>1e-18))
   err=np.max(abs(A[:,possible]*sc[possible]-fit[:,None]),axis=0) if len(possible) else np.empty(0)
   viable=possible[err<=tau];return viable,sc,len(possible)
  err=np.max(abs(A*sc-fit[:,None]),axis=0);return np.flatnonzero((err<=tau)&(den>1e-18)),sc,len(sc)
 def expression(self,i):
  n=self.nodes[i]
  if n[0]=='lin':return 'k'+str(i)
  if n[0].endswith('win'):return n[0]+str(len(n[1]))
  if n[0]=='scale':return f'{n[2]:.9g}*({self.expression(n[1])})'
  return n[0]+'('+','.join(self.expression(j) for j in n[1:])+')'
 def evalone(self,i,X):
  cache={}
  def f(j):
   if j in cache:return cache[j]
   a=self.nodes[j];op=a[0]
   if op=='lin':v=X@a[1]
   elif op=='minwin':v=X[:,a[1]].min(axis=1)
   elif op=='maxwin':v=X[:,a[1]].max(axis=1)
   elif op=='medianwin':v=np.median(X[:,a[1]],axis=1)
   elif op=='abs':v=abs(f(a[1]))
   elif op=='square':v=f(a[1])**2
   elif op=='relu':v=np.maximum(f(a[1]),0)
   elif op=='neg':v=-f(a[1])
   elif op=='scale':v=f(a[1])*a[2]
   else:v={'hypot':np.hypot,'mul':np.multiply,'sum':np.add,'max':np.maximum,'min':np.minimum,'sub':np.subtract}[op](f(a[1]),f(a[2]))
   cache[j]=v;return v
  return f(i)
 def serialize(self):return [list(a[:1])+[x.tolist() if isinstance(x,np.ndarray) else x for x in a[1:]] for a in self.nodes]

def run():
 P=np.load(ROOT/'test_patches.npz')['patches'];ts=nonlinear_targets();truth=[np.array([observe(f,p) for p in P]) for _,f,_ in ts];d=pd.read_csv(ROOT/'linear.csv');K=np.load(ROOT/'linear_kernels.npz')['kernels'];base=[impulse_kernel(f) for _,f in source]; rows=[];streams=[];registries=[];audits=[];panels=[]
 for seed in range(8):
  rng=np.random.default_rng(7620+seed);X=np.array([norm(rng.normal(size=D))*rng.uniform(.35,1.7) for _ in range(8)]);V=np.array([(norm(rng.normal(size=D)) if i<4 else norm(rng.random(D)*(1 if i<6 else -1)))*rng.uniform(.3,2.) for i in range(8)])
  panels.append((X,V))
  # No nonlinear output used to build linear source. The prior experiment actually learned these kernels.
  ix=d.index[(d.ordering=='course')&(d.seed==seed)&(d.method=='delta')&d.accepted].tolist();old=base+[K[i] for i in ix]
  gs={m:Graph(old if m!='source_only' else base) for m in ['recompute','vectorized','cache','indexed','batch_index','tree','source_only','frozen']}
  # Native first, then compound in random order; same for every method. negatives randomly inserted in latter half.
  order=np.r_[rng.permutation(7),7+rng.permutation(11)]
  for pos,idx in enumerate(order):
   name,f,kind=ts[idx];result={}
   # Every method gets the same 8 fit + 8 validation reads even on reject.
   for m in (['recompute','vectorized','cache','indexed','batch_index','tree','source_only','frozen'] if (pos+seed)%2==0 else ['tree','batch_index','indexed','cache','vectorized','recompute','frozen','source_only']):
    g=gs[m];work=g.work;st=time.perf_counter();fit=np.array([observe(f,x) for x in X]);valid=np.array([observe(f,x) for x in V]);t=time.perf_counter();viable,sc,checked=g.select(X,fit,m);pred_ms=(time.perf_counter()-t)*1000
    ok=False;chosen=-1;scale=0.;ve=np.nan;te=np.nan;expr='';added=False
    # Select the earliest matching candidate without looking at validation outputs; validation once only.
    if len(viable):
     j=viable[0];chosen=g.candidates[j];scale=float(sc[j]);ve=float(np.max(abs(g.evalone(chosen,V)*scale-valid)));ok=ve<=2e-7*(1+max(abs(valid)));expr=g.expression(chosen)
     if ok:
      if m!='frozen':
       # Store the exact scaled executable, not a generic span. Avoid redundant scale nodes at unit scale.
       sid=chosen if abs(scale-1)<1e-10 else g.node('scale',chosen,scale);before=len(g.parents);g.promote(sid);added=len(g.parents)>before
    elapsed=(time.perf_counter()-st)*1000
    if ok:te=float(np.max(abs(g.evalone(chosen,P)*scale-truth[idx])))
    rows.append(dict(seed=seed,pos=pos,target=name,kind=kind,method=m,accepted=ok,reads=16,fit_candidates=len(viable),exact_checks=checked,nodes=len(g.nodes),parent_count=len(g.parents),new_parent=added,node_input_evals=g.work-work,search_ms=pred_ms,total_ms=elapsed,validation_error=ve,test_maxerror=te,expression=expr,chosen=chosen,scale=scale));result[m]=(ok,chosen,scale,te)
   a=result['recompute']
   for variant in ['vectorized','cache','indexed','batch_index','tree']:
    b=result[variant];audits.append(dict(seed=seed,pos=pos,target=name,variant=variant,accept_equal=a[0]==b[0],chosen_equal=a[1]==b[1],scale_diff=abs(a[2]-b[2]),test_error_diff=abs(a[3]-b[3]) if a[0] and b[0] else np.nan))
  for m,g in gs.items():streams.append(dict(seed=seed,method=m,node_input_evals=g.work,full_node_input_evals=g.total_nodes,nodes=len(g.nodes),parents=len(g.parents)));registries.append(dict(seed=seed,method=m,nodes=g.serialize(),parents=g.parents))
 pd.DataFrame(rows).to_csv(ROOT/'nonlinear.csv',index=False);pd.DataFrame(streams).to_csv(ROOT/'nonlinear_stream.csv',index=False);pd.DataFrame(audits).to_csv(ROOT/'nonlinear_audit.csv',index=False);(ROOT/'nonlinear_registry.json').write_text(json.dumps(registries));np.savez_compressed(ROOT/'nonlinear_truth.npz',truth=truth,panels=panels)
 r=pd.DataFrame(rows);print(r.groupby(['kind','method'])[['accepted','node_input_evals','search_ms','total_ms','test_maxerror']].mean().to_string());print(r.groupby(['target','method']).accepted.sum().unstack().to_string());print(pd.DataFrame(streams).groupby('method')[['node_input_evals','full_node_input_evals']].mean());print(pd.DataFrame(audits).describe(include='all').to_string())
if __name__=='__main__':run()
