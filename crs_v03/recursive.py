"""CRS v0.3 experiment: correlated gain certificates for recursive products.
Run from this directory: python recursive.py. All target graphs and noise are controlled.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np, pandas as pd, cv2, json, time
from scipy.optimize import linprog
from scipy.linalg import cho_factor,cho_solve,qr
from pathlib import Path
from active_v02 import maximal_probe
from experiment import observe,B
ROOT=Path(__file__).parent
OPS={'mul':np.multiply,'hypot':np.hypot,'max':np.maximum,'min':np.minimum}
METHODS=['direct','root_repair','box','joint_lp','witness','witness_lp','sparse_witness','sparse_lp']
ETA=.0005; GOAL=.002; N=10

def unit(X):return X/np.maximum(np.linalg.norm(X,axis=-1,keepdims=True),1e-300)
def intersect(a,b):return np.array([max(a[0],b[0]),min(a[1],b[1])])
def boxbound(q,l,h):return np.array([np.minimum(q*l,q*h).sum(),np.maximum(q*l,q*h).sum()])
def radius(z):return (np.exp(z[1])-np.exp(z[0]))/2

def setup(seed,kind):
 rng=np.random.default_rng(80731+seed);allp=json.load(open(ROOT/'certified_promotions.json'));eligible=[];seen=set()
 for p in allp:
  if p['method']!='hybrid_cert' or p['case'] in seen:continue
  l,h=sorted(abs(np.array(p['interval'])));mid=abs(p['alpha'])
  if l>0 and (h-l)/mid>.004 and (h-l)/mid<.25:
   eligible.append(p);seen.add(p['case'])
 ids=rng.choice(len(eligible),N,replace=False);src=[eligible[i] for i in ids];bounds=[];g=[];norm=[];K=[]
 for p in src:
  a,b=np.array(p['kernel_a']),np.array(p['kernel_b']);o=list(OPS).index(p['operator']);_,M=maximal_probe(np.array([a,b]),[o,0,1]);norm.append(M);K.append([a,b]);lo,hi=sorted(abs(np.array(p['interval']))/abs(p['alpha']));bounds.append(np.log([lo,hi]));g.append(rng.uniform(lo,hi))
 bounds=np.array(bounds);g=np.array(g);K=np.array(K);norm=np.array(norm)
 photos=unit(np.load(ROOT/'test_patches.npz')['patches']);perm=rng.permutation(len(photos));panel=np.r_[photos[perm[:96]],unit(rng.normal(size=(192,49)))];test=np.r_[photos[perm[96:224]],unit(rng.normal(size=(64,49)))];X=np.r_[panel,test]
 shape=[];actual=[]
 for i,p in enumerate(src):
  f=OPS[p['operator']];sign=np.sign(p['alpha']);a,b=K[i];M=norm[i]
  shape.append(sign*f(X@a,X@b)/M)
  def native(im):return sign*f(cv2.filter2D(im,-1,a.reshape(7,7),borderType=B),cv2.filter2D(im,-1,b.reshape(7,7),borderType=B))/M
  actual.append(np.array([observe(native,x) for x in X]))
 shape=np.array(shape);actual=np.array(actual);assert np.max(abs(shape-actual))<1e-12
 exps=list(np.eye(N,dtype=int));parents=[None]*N;seq=[]
 def add(i,j):
  q=exps[i]+exps[j]
  if q.sum()>5 or any(np.array_equal(q,z) for z in exps):return False
  exps.append(q);parents.append((i,j));seq.append(len(exps)-1);return True
 order=rng.permutation(N)
 if kind=='structured':
  # First obtain pair calibrations; later compose already encountered tasks.
  for i in range(N-1):add(int(order[i]),int(order[i+1]))
  for t in range(14):add(N+t%(N-1),int(order[(t+3)%N]))
 # random interleaving still uses only already available relations, no oracle ordering within a pair
 while len(seq)<36:
  i,j=rng.integers(len(exps),size=2)
  add(int(i),int(j))
 Q=np.array(exps);S=np.array([np.prod(shape**q[:,None],axis=0) for q in Q]);T=np.array([np.prod(actual**q[:,None],axis=0) for q in Q]);true_gain=np.exp(Q@np.log(g));
 # A single physical scalar at strongest available common panel input. Fixed per-task absolute noise tau=ETA*|shape(x*)|.
 probes=np.argmax(abs(S[:,:len(panel)]),axis=1);pvals=S[np.arange(len(Q)),probes];truth=T[np.arange(len(Q)),probes]*true_gain;noise=rng.uniform(-1,1,len(Q))*ETA*abs(pvals);y=truth+noise
 gain=y/pvals;measurement=np.log(np.c_[gain-ETA,gain+ETA]);assert np.all(measurement[:,0]<=np.log(true_gain)+1e-12) and np.all(measurement[:,1]>=np.log(true_gain)-1e-12)
 return dict(src=src,bounds=bounds,g=g,Q=Q,parents=parents,seq=seq,S=S,T=T,true_gain=true_gain,measurement=measurement,probes=probes,pvals=pvals,y=y,tau=ETA*abs(pvals),npanel=len(panel),kind=kind,seed=seed)

class State:
 def __init__(self,bounds,method):
  self.orig=bounds.copy();self.l,self.h=bounds.T.copy();self.method=method;self.A=[];self.z=[];self.cache={};self.rootset=set();self.version=0;self.lp_calls=0;self.factor=None;self.nfactor=0;self.sparse_factor=None
 def update(self,q,z):
  self.A.append(q.copy());self.z.append(z.copy());self.cache[tuple(q)]=z.copy();self.version+=1;self.factor=None;self.sparse_factor=None
  if self.method in ('box','witness','witness_lp','root_repair','joint_lp','sparse_witness','sparse_lp'):
   # Sound interval propagation, retaining original joint constraints for LP/witness.
   for _ in range(12):
    old=np.r_[self.l,self.h].copy()
    for a,v in zip(self.A,self.z):
     idx=np.flatnonzero(a);low=a@self.l;high=a@self.h
     for i in idx:
      li,hi=self.l[i],self.h[i];self.l[i]=max(li,(v[0]-(high-a[i]*hi))/a[i]);self.h[i]=min(hi,(v[1]-(low-a[i]*li))/a[i])
    if np.max(abs(np.r_[self.l,self.h]-old))<1e-13:break
 def lp(self,q):
  self.lp_calls+=2;A=np.array(self.A).reshape(-1,N);z=np.array(self.z).reshape(-1,2);B=np.r_[A,-A];b=np.r_[z[:,1],-z[:,0]];bounds=list(zip(self.l,self.h));
  a=linprog(q,A_ub=B if len(B) else None,b_ub=b if len(B) else None,bounds=bounds,method='highs');c=linprog(-q,A_ub=B if len(B) else None,b_ub=b if len(B) else None,bounds=bounds,method='highs');assert a.success and c.success
  # Numerical guard, not directed rounding.
  return np.array([a.fun-1e-9,-c.fun+1e-9])
 def witness(self,q):
  A=np.array(self.A).reshape(-1,N);z=np.array(self.z).reshape(-1,2);m=(self.l+self.h)/2;r=np.maximum((self.h-self.l)/2,1e-12);c=z.mean(axis=1);w=np.maximum((z[:,1]-z[:,0])/2,1e-12)
  if self.factor is None:
   self.factor=cho_factor(np.diag(1/r**2)+(A.T/w**2)@A);self.nfactor+=1
  v=cho_solve(self.factor,q.astype(float));lam=(A@v)/w**2;res=q-A.T@lam;center=lam@c+res@m;rad=abs(lam)@w+abs(res)@r+1e-10
  return np.array([center-rad,center+rad])
 def sparse(self,q):
  A=np.array(self.A).reshape(-1,N);z=np.array(self.z).reshape(-1,2);m=(self.l+self.h)/2;r=(self.h-self.l)/2;c=z.mean(axis=1);w=np.maximum((z[:,1]-z[:,0])/2,1e-12)
  # Weighted pivoted QR chooses independent measurement directions. Remaining
  # unknown directions use the root box, so certificate is valid even if rank deficient.
  if self.sparse_factor is None:
   _,R,piv=qr((A/w[:,None]).T,pivoting=True,mode='economic');diag=abs(np.diag(R));rank=int(np.sum(diag>max(diag.max(),1)*1e-10));ix=piv[:rank];pinv=np.linalg.pinv(A[ix].T);self.sparse_factor=(ix,pinv)
  ix,pinv=self.sparse_factor;lam=pinv@q;res=q-A[ix].T@lam;center=lam@c[ix]+res@m;rad=abs(lam)@w[ix]+abs(res)@r+1e-10
  return np.array([center-rad,center+rad])
 def bound(self,q):
  z=boxbound(q,self.l,self.h);key=tuple(q)
  if key in self.cache:z=intersect(z,self.cache[key])
  if self.A and self.method=='joint_lp':z=intersect(z,self.lp(q))
  if self.A and self.method.startswith('witness'):
   z=intersect(z,self.witness(q))
   if self.method=='witness_lp' and radius(z)>GOAL:z=intersect(z,self.lp(q))
  if self.A and self.method.startswith('sparse'):
   z=intersect(z,self.witness(q));z=intersect(z,self.sparse(q))
   if self.method=='sparse_lp' and radius(z)>GOAL:z=intersect(z,self.lp(q))
  return z

def run(d,method):
 st=State(d['bounds'],method);Q=d['Q'];rows=[];record=[];reads=roots=0;start=time.perf_counter();plan=0.;
 for k,t in enumerate(d['seq']):
  q=Q[t];tic=time.perf_counter();z=st.bound(q);before=radius(z);r0=reads;rr=roots
  if method=='root_repair':
   # Root observations are reused globally; choose largest contribution to uncertainty.
   for _ in range(N):
    if radius(z)<=GOAL:break
    v=q*(st.h-st.l);v[list(st.rootset)]=0;i=int(np.argmax(v))
    if v[i]<=0:break
    st.rootset.add(i);st.update(Q[i],d['measurement'][i]);reads+=1;roots+=1;record.append(dict(step=k,node=i,kind='root'));z=st.bound(q)
  if radius(z)>GOAL:
   st.update(q,d['measurement'][t]);reads+=1;record.append(dict(step=k,node=t,kind='target'));z=intersect(z,d['measurement'][t])
  plan+=1000*(time.perf_counter()-tic)
  assert z[0]<=z[1]+1e-10;gt=d['true_gain'][t];lo,hi=np.exp(z);est=(lo+hi)/2;err=abs(est-gt);r=radius(z);truth=d['T'][t,d['npanel']:]*gt;pred=d['S'][t,d['npanel']:]*est
  rows.append(dict(seed=d['seed'],kind=d['kind'],method=method,step=k,node=t,degree=int(q.sum()),reads=reads-r0,root_reads=roots-rr,initial_radius=before,radius=r,coefficient_error=err,mae=np.mean(abs(pred-truth)),max_error=max(abs(pred-truth)),cert=bool(lo-1e-9<=gt<=hi+1e-9 and r<=GOAL+1e-9 and max(abs(pred-truth))<=r+1e-9),lo=float(z[0]),hi=float(z[1])))
 return rows,dict(seed=d['seed'],kind=d['kind'],method=method,reads=reads,root_reads=roots,weighted=reads+2*roots,elapsed_ms=1000*(time.perf_counter()-start),planning_ms=plan,lp_calls=st.lp_calls,factorizations=st.nfactor),record

def main():
 rows=[];streams=[];records=[]
 for seed in range(8):
  for kind in ['structured','random']:
   d=setup(seed,kind)
   for method in np.random.default_rng(seed).permutation(METHODS):
    a,b,c=run(d,method);rows+=a;streams.append(b);records.append(dict(seed=seed,kind=kind,method=method,observations=c))
   print(seed,kind,flush=True)
 df=pd.DataFrame(rows);s=pd.DataFrame(streams);df.to_csv(ROOT/'recursive_results.csv',index=False);s.to_csv(ROOT/'recursive_streams.csv',index=False);(ROOT/'recursive_trace.json').write_text(json.dumps(records));print(s.groupby(['kind','method'])[['reads','root_reads','weighted','elapsed_ms','lp_calls','factorizations']].mean().to_string());print(df.groupby('method')[['radius','mae','cert']].mean());assert df.cert.all()
if __name__=='__main__':main()
