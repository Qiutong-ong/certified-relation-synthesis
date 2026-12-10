"""Observation-conditioned inverse joins; candidates still receive the original full fit and validation."""
from demand import *
from scipy.spatial import cKDTree

def cart(ps,js):
 a,b=np.broadcast_arrays(ps[:,None],js[None,:]);m=a>b;return a[m],b[m]
def collect(parts):
 return (np.concatenate([a for a,b in parts]),np.concatenate([b for a,b in parts])) if parts else (np.empty(0,np.int32),np.empty(0,np.int32))
class Join:
 def __init__(self,Z,y,tau):
  self.Z=np.asarray(Z)[:,:2];self.y=np.asarray(y)[:2];self.tau=tau;self.cache={};self.queries=0;self.returned=0;self.dominance_tests=0
 def interval(self,ps,js,tag,v,ctr,rad):
  key=(tag,js.tobytes());a=self.cache.get(key)
  if a is None:
   ix=np.argsort(v[js]);a=(js[ix],v[js][ix]);self.cache[key]=a
  sj,sf=a;lo=np.searchsorted(sf,ctr-rad,'left');hi=np.searchsorted(sf,ctr+rad,'right');self.queries+=len(ps);parts=[]
  for i,l,r in zip(ps[hi>lo],lo[hi>lo],hi[hi>lo]):
   j=sj[l:r];j=j[j<i]
   if len(j):parts.append((np.full(len(j),i,np.int32),j))
  return collect(parts)
 def product(self,ps,js):
  Z=self.Z;y=self.y;tau=self.tau;scale=np.max(abs(Z),axis=1);S=np.divide(Z,scale[:,None],out=np.zeros_like(Z),where=scale[:,None]>0);yn=max(abs(y))
  if yn<=tau:return cart(ps,js)
  y=y/yn;t=tau/yn;key=('angle',js.tobytes());a=self.cache.get(key)
  if a is None:
   nz=js[scale[js]>0];zero=js[scale[js]==0];v=np.mod(np.arctan2(S[nz,1],S[nz,0]),np.pi);ix=np.argsort(v);v=v[ix];nz=nz[ix];a=(np.r_[nz,nz,nz],np.r_[v-np.pi,v,v+np.pi],zero);self.cache[key]=a
  ids,angles,zero=a;q=np.column_stack((y[0]*S[ps,1],y[1]*S[ps,0]));qn=np.linalg.norm(q,axis=1);good=qn>1e-14;parts=[]
  if good.any():
   p=ps[good];Q=q[good];r=np.minimum(1.,np.sqrt(2)*t/qn[good]+1e-10);rad=np.arcsin(r)+1e-10;ang=np.mod(np.arctan2(Q[:,1],Q[:,0]),np.pi);lo=np.searchsorted(angles,ang-rad,'left');hi=np.searchsorted(angles,ang+rad,'right');self.queries+=len(p)
   for i,l,h in zip(p[hi>lo],lo[hi>lo],hi[hi>lo]):
    j=np.unique(ids[l:h]);j=j[j<i]
    if len(j):parts.append((np.full(len(j),i,np.int32),j))
  if (~good).any():parts.append(cart(ps[~good],js))
  if len(zero) and good.any():parts.append(cart(ps[good],zero))
  return collect(parts)
 def hypot(self,ps,js):
  Z=self.Z;y=self.y;tau=self.tau;ys=max(abs(y));zs=max(np.max(abs(Z)),1e-300)
  if ys<=tau:return cart(ps,js)
  a=Z/zs;b=y/ys;t=tau/ys;F=b[0]**2*a[:,1]**2-b[1]**2*a[:,0]**2;h=np.sum(a*a,axis=1);rad=(np.sqrt(2)*t*np.linalg.norm(b)+1e-10)*(h[ps]+h[js].max())+1e-14
  return self.interval(ps,js,'hypot',F,-F[ps],rad)
 def extreme(self,ps,js,op):
  Z=self.Z*(1 if op=='max' else -1);y=self.y;tau=self.tau;ys=max(abs(y));zs=max(np.max(abs(Z)),1e-300)
  if ys<=tau:return cart(ps,js)
  Z=Z/zs;y=y/ys;tau=tau/ys;F=abs(y[0]*Z[:,1]-y[1]*Z[:,0]);h=np.sum(abs(Z),axis=1);eligible=F<=tau*h+1e-10;parts=[]
  ej=js[eligible[js]]
  for i in ps[eligible[ps]]:
   j=js[js<i]
   if eligible[i]:
    self.dominance_tests+=len(j);b=j[np.all(Z[j]<=Z[i],axis=1)]
    if len(b):parts.append((np.full(len(b),i,np.int32),b))
  for i in (ps if len(ej) else []):
   jj=ej[ej<i];self.dominance_tests+=len(jj);b=jj[np.all(Z[jj]>=Z[i],axis=1)]
   if len(b):parts.append((np.full(len(b),i,np.int32),b))
  for a,b in [(0,1),(1,0)]:
   v=y[a]*Z[:,b];ctr=y[b]*Z[ps,a];rad=tau*(abs(Z[ps,a])+np.max(abs(Z[js,b])))+1e-10
   p,j=self.interval(ps,js,(op,a),v,ctr,rad);self.dominance_tests+=len(p);m=(Z[p,a]>=Z[j,a])&(Z[j,b]>=Z[p,b]);parts.append((p[m],j[m]))
  p,j=collect(parts)
  if len(p):
   k=np.unique(p.astype(np.int64)*len(Z)+j);p=(k//len(Z)).astype(np.int32);j=(k%len(Z)).astype(np.int32)
  return p,j
 def pairs(self,ps,js,op):
  if not len(ps) or not len(js) or not np.all(np.isfinite(self.Z)) or not np.all(np.isfinite(self.y)):return cart(ps,js)
  p,j=self.product(ps,js) if op=='mul' else self.hypot(ps,js) if op=='hypot' else self.extreme(ps,js,op)
  self.returned+=len(p);return p,j
class Inverse(Targeted):
 def __init__(self,kernels,block=16,extremes=True):
  self.inv_queries=0;self.inv_pairs=0;self.dom_tests=0;self.extremes=extremes
  super().__init__(kernels,block)
 def select2(self,X,fit):
  self.join=None;result=super().select2(X,fit)
  if self.join is not None:
   self.inv_queries+=self.join.queries;self.inv_pairs+=self.join.returned;self.dom_tests+=self.join.dominance_tests
  return result

 def descriptors(self,deg,start,stop=None):
  if self.join is None:self.join=Join(self.Z,self.Y,self.tau2)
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
     elif o in (4,5,7,8) and (self.extremes or o in (4,5)):
      p,j=self.join.pairs(ps,js,OPS[o])
     else:
      if p0 is None:
       a,b=np.broadcast_arrays(ps[:,None],js[None,:]);mask=a>b;p0=a[mask];j0=b[mask]
      p,j=p0,j0
     rank=p*100000+7*j+k;emit(o,p,j,rank)
     if o==9:emit(o,j,p,rank+1)
  desc=np.concatenate(chunks) if chunks else np.empty((0,4),np.int32)
  self.generated+=len(desc);self.max_group=max(self.max_group,len(desc));return desc
