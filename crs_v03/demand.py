from virtual import *
from collections import OrderedDict

class Demand(Virtual):
 """Implicit grammar, incremental per-type watermarks; no descriptor at promotion."""
 def __init__(self,kernels,cache=True):
  self.watermarks={};self.cache_enabled=cache;self.generated=0;self.max_group=0
  super().__init__(kernels,'virtual')
 def promote(self,i):
  if i not in self.parentpos:
   self.parentpos[i]=len(self.parents);self.parents.append(i)
 def descriptors(self,deg,start,stop=None):
  groups=defaultdict(list);chunks=[]
  stop=len(self.parents) if stop is None else stop
  for p,i in enumerate(self.parents):groups[self.degree(i)].append(p)
  for d,ps0 in groups.items():
   ps=np.asarray(ps0,dtype=np.int32);ps=ps[(ps>=start)&(ps<stop)]
   for op,od,k in [('direct',d,0),('abs',d,1),('square',None if d is None else 2*d,2),('relu',d,3)]:
    if od!=deg:continue
    keep=ps
    if op in ('abs','relu'):keep=np.array([p for p in ps if self.nodes[self.parents[p]][0] not in ('abs','relu','square','hypot')],dtype=np.int32)
    if len(keep):chunks.append(np.column_stack((np.full(len(keep),OPS.index(op),np.int32),keep,keep,keep*100000+k)))
  for d,ps0 in groups.items():
   ps=np.asarray(ps0,dtype=np.int32);ps=ps[(ps>=start)&(ps<stop)]
   if not len(ps):continue
   for e,js0 in groups.items():
    same=d if d==e else None;mult=None if d is None or e is None else d+e
    ops=[(4,same,5),(5,mult,6),(6,same,7),(7,same,8),(8,same,9),(9,same,10),(9,same,11)]
    ops=[(o,k) for o,od,k in ops if od==deg]
    if not ops:continue
    js=np.asarray(js0,dtype=np.int32);a,b=np.broadcast_arrays(ps[:,None],js[None,:]);mask=a>b;p=a[mask];j=b[mask]
    if not len(p):continue
    for o,k in ops:
     aa,bb=(j,p) if k==11 else (p,j)
     chunks.append(np.column_stack((np.full(len(p),o,np.int32),aa,bb,p*100000+7*j+k)))
  desc=np.concatenate(chunks) if chunks else np.empty((0,4),np.int32)
  self.generated+=len(desc);self.max_group=max(self.max_group,len(desc));return desc
 def reset_panel(self):
  self.groups2.clear();self.blocks.clear();self.watermarks.clear();self.pvalues=[];self.X2=None
 def select2(self,X,fit):
  tau=2e-7*(1+max(abs(fit)));dmax=2*max([self.degree(i) or 1 for i in self.parents]);allowed={d for d in range(1,dmax+1) if np.max(abs(fit[8:]-2.**d*fit[:4])) <= (1+2.**d)*tau+1e-12}
  for deg in sorted(allowed)+[None]:
   start=self.watermarks.get(deg,0)
   if start<len(self.parents):
    desc=self.descriptors(deg,start)
    if len(desc):self.blocks[deg].append(desc)
    self.watermarks[deg]=len(self.parents)
  hits,scans,checks,typ=super().select2(X,fit)
  if not self.cache_enabled:self.groups2.clear();self.watermarks.clear()
  return hits,scans,checks,typ

class Prefix(Demand):
 """Generate ordered chunks only as needed. Exhaustion = full typed search.
 Cache predictions for completed chunks, extend only the incomplete last chunk.
 """
 def __init__(self,kernels,block=16,budget=None):
  self.block=block;self.chunks=OrderedDict();self.blocks_checked=0;self.fallbacks=0;self.budget=budget;self.retained=0;self.peak_retained=0;self.max_block_bytes=0;self.evicted=0
  super().__init__(kernels)
 def reset_panel(self):
  super().reset_panel();self.chunks.clear();self.retained=0
 def block_values(self,X,P,deg,start,stop):
  key=(deg,start);end,desc,A,den=self.chunks.get(key,(start,np.empty((0,4),np.int32),np.empty((0,len(X))),np.empty(0)))
  if end<stop:
   dd=self.descriptors(deg,end,stop);aa=np.empty((len(dd),len(X)))
   for o in np.unique(dd[:,0]):
    ix=np.flatnonzero(dd[:,0]==o);a=P[dd[ix,1]];b=P[dd[ix,2]];op=OPS[o]
    if op=='direct':v=a
    elif op=='abs':v=abs(a)
    elif op=='square':v=a*a
    elif op=='relu':v=np.maximum(a,0)
    else:v={'hypot':np.hypot,'mul':np.multiply,'sum':np.add,'max':np.maximum,'min':np.minimum,'sub':np.subtract}[op](a,b)
    aa[ix]=v
   self.work+=len(dd)*len(X);self.evaluated+=len(dd)
   desc=np.concatenate((desc,dd));A=np.concatenate((A,aa));den=np.r_[den,np.einsum('ij,ij->i',aa,aa)]
   if key in self.chunks:
    _,a,v,d=self.chunks.pop(key);self.retained-=a.nbytes+v.nbytes+d.nbytes
   size=desc.nbytes+A.nbytes+den.nbytes;self.max_block_bytes=max(self.max_block_bytes,size)
   if self.budget is None or size<=self.budget:
    while self.budget is not None and self.retained+size>self.budget and self.chunks:
     _,(_,a,v,d)=self.chunks.popitem(last=False);self.retained-=a.nbytes+v.nbytes+d.nbytes;self.evicted+=1
    self.chunks[key]=(stop,desc,A,den);self.retained+=size;self.peak_retained=max(self.peak_retained,self.retained)
  elif key in self.chunks:self.chunks.move_to_end(key)
  return desc,A,den
 def select2(self,X,fit):
  tau=2e-7*(1+max(abs(fit)));dmax=2*max([self.degree(i) or 1 for i in self.parents]);allowed={d for d in range(1,dmax+1) if np.max(abs(fit[8:]-2.**d*fit[:4])) <= (1+2.**d)*tau+1e-12}
  if self.X2 is None:self.X2=X.copy()
  elif not np.array_equal(X,self.X2):raise ValueError('reset panel first')
  for i in self.parents[len(self.pvalues):]:self.pvalues.append(self.evalone(i,X))
  P=np.asarray(self.pvalues);best=None;scanned=checks=0;ss=fit@fit
  for start in range(0,len(self.parents),self.block):
   stop=min(start+self.block,len(self.parents));self.blocks_checked+=1
   for deg in sorted(allowed)+[None]:
    desc,A,den=self.block_values(X,P,deg,start,stop)
    if not len(desc):continue
    dot=A@fit;sc=np.divide(dot,den,out=np.zeros_like(den),where=den>1e-18);sse=ss-dot*sc;possible=np.flatnonzero((sse<=len(X)*tau*tau+1e-12*(1+ss+abs(dot*sc)))&(den>1e-18));err=np.max(abs(A[possible]*sc[possible,None]-fit),axis=1) if len(possible) else np.empty(0);viable=possible[err<=tau];scanned+=len(desc);checks+=len(possible)
    if len(viable):
     j=viable[np.argmin(desc[viable,3])];rank=desc[j,3]
     if best is None or rank<best[0]:best=(rank,desc[j].copy(),float(sc[j]))
   if best is not None:break
  self.peak_packed=max(self.peak_packed,sum(a.nbytes+v.nbytes+d.nbytes for _,a,v,d in self.chunks.values()));self.peak=max(self.peak,self.peak_packed);self.scans+=scanned
  hits=[]
  if best is not None:
   _,desc,scale=best;op=OPS[desc[0]];i,j=self.parents[desc[1]],self.parents[desc[2]];node=i if op=='direct' else self.node(op,i) if op in ('abs','square','relu') else self.node(op,i,j);hits=[(node,scale)]
  else:self.fallbacks+=1
  return hits,scanned,checks,','.join(map(str,sorted(allowed)))

class Targeted(Prefix):
 """Observation-conditioned inverse join and necessary cross-product screening.
 No target-dependent candidate matrices are reused between targets. Parent predictions are reused.
 """
 def __init__(self,kernels,block=16):
  self.pair_tests=0;self.join_queries=0;self.join_pairs=0
  super().__init__(kernels,block=block,budget=0)
 def select2(self,X,fit):
  if self.X2 is not None and not np.array_equal(X,self.X2):raise ValueError('reset panel first')
  for i in self.parents[len(self.pvalues):]:self.pvalues.append(self.evalone(i,X))
  self.chunks.clear();self.retained=0 # even empty target-conditioned blocks must not survive a new target
  # Independent, unscaled probe subset. Never use validation observations in search.
  order=np.argsort(-abs(fit[:8]));self.piv=order[:3];self.Z=np.asarray(self.pvalues)[:,self.piv];self.Y=fit[self.piv];self.tau2=2e-7*(1+max(abs(fit)))
  return super().select2(X,fit)
 def filter_cross(self,A):
  y=self.Y;v=y[0]*A[:,1:]-y[1:]*A[:,:1]
  tol=self.tau2*(abs(A[:,1:])+abs(A[:,:1]))+1e-10*(1+abs(y[0]*A[:,1:])+abs(y[1:]*A[:,:1]))
  self.pair_tests+=len(A)
  return np.all((abs(v)<=tol)|~np.isfinite(v)|~np.isfinite(tol),axis=1)
 def descriptors(self,deg,start,stop=None):
  stop=len(self.parents) if stop is None else stop;groups=defaultdict(list);chunks=[];Z=self.Z;y=self.Y
  for p,i in enumerate(self.parents):groups[self.degree(i)].append(p)
  def emit(o,p,j,k,values=None):
   if not len(p):return
   if values is None:
    a,b=Z[p],Z[j];op=OPS[o]
    if op=='direct':values=a
    elif op=='abs':values=abs(a)
    elif op=='square':values=a*a
    elif op=='relu':values=np.maximum(a,0)
    else:values={'hypot':np.hypot,'mul':np.multiply,'sum':np.add,'max':np.maximum,'min':np.minimum,'sub':np.subtract}[op](a,b)
   keep=self.filter_cross(values);p,j,kk=p[keep],j[keep],np.broadcast_to(k,(len(keep),))[keep]
   if len(p):chunks.append(np.column_stack((np.full(len(p),o,np.int32),p,j,kk)).astype(np.int32))
  for d,ps0 in groups.items():
   ps=np.asarray(ps0,dtype=np.int32);ps=ps[(ps>=start)&(ps<stop)]
   for op,od,k in [('direct',d,0),('abs',d,1),('square',None if d is None else 2*d,2),('relu',d,3)]:
    if od!=deg:continue
    keep=ps
    if op in ('abs','relu'):keep=np.array([p for p in ps if self.nodes[self.parents[p]][0] not in ('abs','relu','square','hypot')],dtype=np.int32)
    emit(OPS.index(op),keep,keep,keep*100000+k)
  F=y[0]*Z[:,1]-y[1]*Z[:,0];h=abs(Z[:,0])+abs(Z[:,1]);u=abs(y[0]*Z[:,1])+abs(y[1]*Z[:,0]);finite=np.all(np.isfinite(F)) and np.all(np.isfinite(h)) and np.all(np.isfinite(u))
  for d,ps0 in groups.items():
   ps=np.asarray(ps0,dtype=np.int32);ps=ps[(ps>=start)&(ps<stop)]
   if not len(ps):continue
   for e,js0 in groups.items():
    same=d if d==e else None;mult=None if d is None or e is None else d+e
    ops=[(4,same,5),(5,mult,6),(6,same,7),(7,same,8),(8,same,9),(9,same,10),(9,same,11)]
    ops=[(o,k) for o,od,k in ops if od==deg]
    if not ops:continue
    js=np.asarray(js0,dtype=np.int32);p0,j0=None,None
    for o,k in ops:
     if k==11:continue # both sub directions have equal absolute cross residual, but preserve both ranks
     if o in (6,9) and finite:
      # sorted interval join, broad radius uses max over group; exact cross check afterwards.
      idx=np.argsort(F[js]);sj=js[idx];sf=F[sj];ctr=-F[ps] if o==6 else F[ps]
      rad=self.tau2*(h[ps]+h[js].max())+1e-9*(1+u[ps]+u[js].max())
      lo=np.searchsorted(sf,ctr-rad,'left');hi=np.searchsorted(sf,ctr+rad,'right');self.join_queries+=len(ps)
      pp=[];jj=[]
      for a,l,r in zip(ps,lo,hi):
       j=sj[l:r];j=j[j<a]
       if len(j):pp.append(np.full(len(j),a,np.int32));jj.append(j)
      if not pp:continue
      p=np.concatenate(pp);j=np.concatenate(jj);self.join_pairs+=len(p)
     else:
      if p0 is None:
       a,b=np.broadcast_arrays(ps[:,None],js[None,:]);mask=a>b;p0=a[mask];j0=b[mask]
      p,j=p0,j0
     rank=p*100000+7*j+k;emit(o,p,j,rank)
     if o==9:emit(o,j,p,rank+1)
  desc=np.concatenate(chunks) if chunks else np.empty((0,4),np.int32)
  self.generated+=len(desc);self.max_group=max(self.max_group,len(desc));return desc
