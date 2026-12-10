import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import numpy as np, cv2, scipy, pandas as pd, time, json
from scipy.linalg import svd, null_space
from scipy.signal import convolve2d
from skimage import data,color
from pathlib import Path
ROOT=Path(__file__).parent; D=49; N=7; C=7; B=cv2.BORDER_CONSTANT
cv2.setNumThreads(1)
def sob(dx,dy,k=3): return lambda x:cv2.Sobel(x,-1,dx,dy,ksize=k,scale=1/(8 if k==3 else 128),borderType=B)
def gauss(k,s): return lambda x:cv2.GaussianBlur(x,(k,k),s,borderType=B)
def box(k): return lambda x:cv2.boxFilter(x,-1,(k,k),borderType=B)
def lap(k): return lambda x:cv2.Laplacian(x,-1,ksize=k,scale=0.25 if k==1 else 0.125,borderType=B)
def sch(dx,dy): return lambda x:cv2.Scharr(x,-1,dx,dy,scale=1/32,borderType=B)
def compose(a,b): return lambda x:b(a(x))
def mix(a,b,w): return lambda x:w*a(x)+(1-w)*b(x)
idf=lambda x:x.copy()
source=[('identity',idf),('box3',box(3)),('gaussian3',gauss(3,0)),('sobel_x3',sob(1,0)),('sobel_y3',sob(0,1)),('laplace1',lap(1))]
# Native API targets, and separately declared pipelines. Hidden target names/functions not given to learner.
targets=[('scharr_x',sch(1,0),'native'),('scharr_y',sch(0,1),'native'),('laplace3',lap(3),'native'),('sobel_xy3',sob(1,1),'native'),('gaussian5_auto',gauss(5,0),'native'),('box5',box(5),'native'),('gaussian5_sigma1.3',gauss(5,1.3),'native'),('sobel_x5',sob(1,0,5),'native'),('sobel_y5',sob(0,1,5),'native'),('laplace5',lap(5),'native'),('gaussian7_sigma1.5',gauss(7,1.5),'native'),('box7',box(7),'native'),('gauss3_scharr_x',compose(gauss(3,0),sch(1,0)),'pipeline'),('gauss3_scharr_y',compose(gauss(3,0),sch(0,1)),'pipeline'),('gauss3_laplace3',compose(gauss(3,0),lap(3)),'pipeline'),('box3_scharr_x',compose(box(3),sch(1,0)),'pipeline'),('box3_scharr_y',compose(box(3),sch(0,1)),'pipeline'),('gauss3_gaussian5',compose(gauss(3,0),gauss(5,1.3)),'pipeline'),('box3_box5',compose(box(3),box(5)),'pipeline'),('gauss3_laplace5',compose(gauss(3,0),lap(5)),'pipeline'),('gauss3_scharrx_box3',compose(compose(gauss(3,0),sch(1,0)),box(3)),'pipeline'),('blend_scharrx_laplace3',mix(sch(1,0),lap(3),.3),'pipeline'),('median3',lambda x:cv2.medianBlur(x.astype(np.float32),3),'nonlinear'),('absolute_sobel',lambda x:np.abs(sob(1,0)(x)),'nonlinear'),('gradient_magnitude',lambda x:np.hypot(sob(1,0)(x),sob(0,1)(x)),'nonlinear'),('dilate3',lambda x:cv2.dilate(x,np.ones((3,3),np.uint8),borderType=B),'nonlinear')]
def img(v):
 x=np.zeros((15,15)); x[C-3:C+4,C-3:C+4]=v.reshape(N,N); return x
def observe(f,v): return float(f(img(v))[C,C])
def impulse_kernel(f):
 x=np.zeros((15,15)); x[C,C]=1.; return np.asarray(f(x)[C-3:C+4,C-3:C+4][::-1,::-1],dtype=float).ravel()
def basis(rows):
 a=np.array(rows).reshape(-1,D); _,s,v=svd(a,full_matrices=False); return v[s>1e-10*s[0]].T if len(s) and s[0]>0 else np.zeros((D,0))
def product(a,b):
 q=convolve2d(a.reshape(N,N),b.reshape(N,N)); outside=q.copy(); outside[3:10,3:10]=0
 if np.max(np.abs(outside))>1e-10: return None
 return q[3:10,3:10].ravel()
def levels(lib):
 prim=[v for v in lib]; p=[]
 for i,a in enumerate(prim):
  for b in prim[i:]:
   k=product(a,b)
   if k is not None and np.linalg.norm(k)>1e-12:p.append(k)
 # pair products then triple using source library, bounded support
 pp=[]
 for a in p:
  for b in prim:
   k=product(a,b)
   if k is not None and np.linalg.norm(k)>1e-12:pp.append(k)
 s0=basis(prim); s1=basis(prim+p); s2=basis(prim+p+pp)
 return [s0,s1,s2,np.eye(D)]
def norm(v):return v/max(np.linalg.norm(v),1e-30)
def run(f,lev,method,rng):
 X=[]; y=[]; probes=[]; accepted=False; k=np.zeros(D); stages=[]; start=time.perf_counter()
 def take(v,role):
  v=norm(v); z=observe(f,v); X.append(v); y.append(z); probes.append((v.copy(),z,role)); return z
 # initial domain: constant, linear ramps; shared across adaptive methods
 yy,xx=np.mgrid[-3:4,-3:4]; init=[np.ones(D),xx.ravel(),yy.ravel()]
 for v in init:take(v,'initial')
 if method=='impulse':
  for v in np.eye(D):take(v,'impulse')
  k=np.array(y[-D:]); stages=[49]; accepted=True
  for _ in range(4):
   v=norm(rng.normal(size=D)); z=take(v,'check'); accepted &= abs(z-v@k)<=1e-8*(1+abs(z))
 else:
  for j,S in enumerate(lev):
   if stages and S.shape[1]==stages[-1]:continue
   stages.append(S.shape[1]); A=np.array(X)@S
   while np.linalg.matrix_rank(A,tol=1e-9)<S.shape[1]:
    if method.startswith('designed'):
     Z=null_space(A,rcond=1e-9); v=S@Z[:,0]
    else:
     # independent isotropic probes; resample on severe conditioning using known design, never target values
     v=rng.normal(size=D)
    take(v,'fit'); A=np.array(X)@S
   k=S@np.linalg.lstsq(A,np.array(y),rcond=1e-9)[0]
   fitok=np.max(np.abs(np.array(X)@k-y))<=1e-8*(1+np.max(np.abs(y)))
   ok=fitok
   # each level uses 4 independent check probes; structured probe in complement if available,
   # plus general probe to reject nonlinear operators even if complement happens to be zero.
   if fitok:
    for t in range(4):
     v=rng.normal(size=D)
     if method.startswith('designed') and t<3 and S.shape[1]<D:v=v-S@(S.T@v)
     v=norm(v); z=take(v,'check'); ok &= abs(z-v@k)<=1e-8*(1+abs(z))
    if ok:accepted=True;break
   if j==len(lev)-1 and not fitok:accepted=False
 return k,accepted,len(y),stages,probes,time.perf_counter()-start

def main():
 # real natural photographs only used after model selection
 images=[data.camera(),data.coins(),data.moon(),data.page(),data.text(),data.chelsea(),data.astronaut(),data.coffee()]
 rng=np.random.default_rng(992); patches=[]
 for im in images:
  im=(color.rgb2gray(im) if im.ndim==3 else im.astype(float)/255.)
  for _ in range(64):
   i=rng.integers(0,im.shape[0]-7+1); j=rng.integers(0,im.shape[1]-7+1); patches.append(im[i:i+7,j:j+7].ravel())
 P=np.array(patches); np.savez_compressed(ROOT/'test_patches.npz',patches=P)
 lib0=[impulse_kernel(f) for _,f in source]; np.savez(ROOT/'source_kernels.npz',kernels=lib0,names=[n for n,_ in source]); frozen=levels(lib0)
 rows=[]; replays=[]; allprobes=[]
 for seed in range(8):
  # fixed preregistered order vs random order within native and pipeline groups (no target labels passed to learner)
  rnd=np.random.default_rng(500+seed); order=np.r_[rnd.permutation(12),12+rnd.permutation(10),22+rnd.permutation(4)]
  libs={m:list(lib0) for m in ['designed_growing','random_growing']}
  levelcache={m:frozen for m in libs}
  for pos,idx in enumerate(order):
   name,f,kind=targets[idx]; truth=np.array([observe(f,p) for p in P]); truek=impulse_kernel(f)
   for m in ['designed_growing','random_growing','designed_frozen','random_frozen','impulse']:
    t=time.perf_counter(); le=levelcache[m] if m in libs else frozen; level_time=0.
    k,ok,n,stages,probes,elapsed=run(f,le,m,np.random.default_rng(100000+seed*1000+idx*10+['designed_growing','random_growing','designed_frozen','random_frozen','impulse'].index(m)))
    if m in libs and ok:
     S=basis(libs[m]); residual=k-S@(S.T@k)
     # admit only novel independent learned relation, no test labels used
     if np.linalg.norm(residual)>1e-8:
      libs[m].append(k.copy()); tt=time.perf_counter(); levelcache[m]=levels(libs[m]); level_time=time.perf_counter()-tt
    pred=P@k; mae=np.mean(np.abs(truth-pred)); err=np.max(np.abs(truth-pred));
    rows.append(dict(seed=seed,order=pos,target=name,kind=kind,method=m,accepted=ok,reads=n,fit_levels=';'.join(map(str,stages)),kernel_error=np.linalg.norm(k-truek),mae=mae,maxerror=err,time_ms=(elapsed+level_time)*1000,library_size=len(libs[m]) if m in libs else len(lib0),compile_ms=level_time*1000))
    replays.append(k); allprobes.append((seed,idx,m,probes))
 pd.DataFrame(rows).to_csv(ROOT/'results.csv',index=False);np.savez_compressed(ROOT/'learned_kernels.npz',kernels=np.array(replays));
 np.savez_compressed(ROOT/'probe_log.npz',offsets=np.cumsum([0]+[len(p) for _,_,_,p in allprobes]),inputs=np.array([v for _,_,_,p in allprobes for v,_,_ in p]),outputs=np.array([z for _,_,_,p in allprobes for _,z,_ in p]),roles=np.array([r for _,_,_,p in allprobes for _,_,r in p]))
 print('versions',cv2.__version__,np.__version__,scipy.__version__,'frozen ranks',[s.shape[1] for s in frozen]);d=pd.DataFrame(rows);print(d.groupby(['kind','method'])[['reads','accepted','mae','time_ms','compile_ms']].mean().to_string());print(d[d.kind!='nonlinear'].groupby('method').maxerror.max())
if __name__=='__main__':main()
