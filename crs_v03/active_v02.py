"""CRS v0.2 experimental bounded-error active elimination; v0.1 Join reused."""
import os
from inverse import Join,cart
from noise import intervals
from experiment import np,pd,cv2,ROOT,D,B,observe,impulse_kernel,sob,sch,time,json
OPS=(np.multiply,np.hypot,np.maximum,np.minimum); NAMES=('mul','hypot','max','min')
def unit(X):
 X=np.asarray(X);return X/np.maximum(np.linalg.norm(X,axis=-1,keepdims=True),1e-300)
def pred(K,X,C):
 P=K@np.atleast_2d(X).T;A=P[C[:,1]];B=P[C[:,2]];Q=np.empty_like(A)
 for op,f in enumerate(OPS):
  m=C[:,0]==op;Q[m]=f(A[m],B[m])
 return Q
def retrieve(K,X,y,tau):
 P=K@X.T;ids=np.arange(len(K),dtype=np.int32);idx=np.argsort(-abs(y))[:2];j=Join(P[:,idx],y[idx],tau);parts=[]
 for op,name in enumerate(NAMES):
  a,b=j.pairs(ids,ids,name);C=np.column_stack((np.full(len(a),op),a,b));ok,_,_,lo,hi=intervals(OPS[op](P[a],P[b]),y,tau);parts.append((C[ok],lo[ok],hi[ok]))
 return tuple(np.concatenate([p[i] for p in parts]) for i in range(3)),j.returned
def audit(K,X,y,tau,C):
 ids=np.arange(len(K),dtype=np.int32);a,b=cart(ids,ids);allc=np.concatenate([np.column_stack((np.full(len(a),o),a,b)) for o in range(4)]);ok,*_=intervals(pred(K,X,allc),y,tau);key=lambda c:c[:,0]*len(K)**2+c[:,1]*len(K)+c[:,2];return int(ok.sum()),int((~np.isin(key(allc[ok]),key(C))).sum())
def update(C,L,H,p,y,tau):
 nz=p!=0;a=np.divide(y-tau,p,out=np.zeros_like(p),where=nz);b=np.divide(y+tau,p,out=np.zeros_like(p),where=nz);l=np.maximum(L,np.where(nz,np.minimum(a,b),-np.inf));h=np.minimum(H,np.where(nz,np.maximum(a,b),np.inf));ok=(l<=h)&(nz|(abs(y)<=tau));return C[ok],l[ok],h[ok]
def bands(P,L,H,tau):
 with np.errstate(invalid='ignore'):
  a=P*L[:,None];b=P*H[:,None]
 a=np.where(P==0,0,a);b=np.where(P==0,0,b);return np.minimum(a,b)-tau,np.maximum(a,b)+tau
def score(P,L,H,tau):
 A,B=bands(P,L,H,tau);w=[];avg=[]
 for a,b in zip(A.T,B.T):
  z=np.searchsorted(np.sort(a),a,'right')-np.searchsorted(np.sort(b),a,'left');w.append(z.max());avg.append(z.mean())
 return np.array(w),np.array(avg)
def best(P,L,H,tau):
 w,a=score(P,L,H,tau);return int(np.lexsort((a,w))[0]),w

def gradients(K,x,C,alpha):
 A=K[C[:,1]];B=K[C[:,2]];u=(A@x)[:,None];v=(B@x)[:,None];G=np.empty_like(A)
 for o in range(4):
  m=C[:,0]==o;a,b,p,q=A[m],B[m],u[m],v[m];G[m]=q*a+p*b if o==0 else (p*a+q*b)/np.maximum(np.hypot(p,q),1e-15) if o==1 else np.where(p>=q if o==2 else p<=q,a,b)
 return G*alpha[:,None]
def generate(K,C,L,H,pool,rng,tau):
 P=pred(K,pool,C);j,_=best(P,L,H,tau);x=pool[j];lo,hi=bands(P[:,j:j+1],L,H,tau);lo=lo[:,0];hi=hi[:,0];G=gradients(K,x,C,np.where(np.isfinite(L)&np.isfinite(H),(L+H)/2,0));out=[]
 for k in range(len(pool)):
  i=int(rng.integers(len(C)));over=np.flatnonzero((lo<=hi[i])&(hi>=lo[i])&(np.arange(len(C))!=i));d=G[i]
  if len(over):
   ids=rng.choice(over,min(12,len(over)),replace=False);d=d-G[ids[np.argmax(np.linalg.norm(G[ids]-d,axis=1))]]
  if np.linalg.norm(d)<1e-12:d=rng.normal(size=D)
  d=unit(d);out.append(d if k%2==0 else unit(x+1.5*d))
 return np.r_[pool,np.array(out)]
def maximal_probe(K,c):
 o,i,j=c;a=K[i];b=K[j];na=np.linalg.norm(a);nb=np.linalg.norm(b)
 if o==0:
  z=unit(a/na+(1 if a@b>=0 else -1)*b/nb);bound=(na*nb+abs(a@b))/2
 elif o==1:
  A=np.stack([a,b]);val,vec=np.linalg.eigh(A@A.T);z=unit(vec[:,-1]@A);bound=np.sqrt(val[-1])
 else:
  z=unit(a if na>=nb else b)*(1 if o==2 else -1);bound=max(na,nb)
 return z,bound

def cheap_probe(K,C,L,H,pool,rng,tau,construct):
 P=pred(K,pool,C);mid=(L+H)/2;v=np.var(P*mid[:,None],axis=0);ids=np.argsort(-v)[:8 if construct else 16];X=pool[ids];Q=P[:,ids]
 if construct:
  x=X[0];lo,hi=bands(Q[:,:1],L,H,tau);lo=lo[:,0];hi=hi[:,0];G=gradients(K,x,C,mid);out=[]
  # pick a few overlapping pairs; cache existing shortlist predictions
  for k in range(8):
   i=int(rng.integers(len(C)));other=np.flatnonzero((lo<=hi[i])&(hi>=lo[i])&(np.arange(len(C))!=i));d=G[i]
   if len(other):
    j=other[np.argmax(np.linalg.norm(G[other]-d,axis=1))];d=d-G[j]
   if np.linalg.norm(d)<1e-12:d=rng.normal(size=D)
   out.append(unit(d) if k%2==0 else unit(x+unit(d)))
  X=np.r_[X,out];Q=np.c_[Q,pred(K,np.array(out),C)]
 w,a=score(Q,L,H,tau);j=int(np.lexsort((w,a))[0]);return X[j],int(w[j])

def run_case(K,state,fun,true,tau,X0,y0,test,truth,V,eps,method,seed,base_ms):
 rng=np.random.default_rng(seed);C,L,H=[a.copy() for a in state];X=list(X0);Y=list(y0);plan=obs=0.;start=time.perf_counter();trace=[];refined=method.endswith('_cert')
 for step in range(12):
  if len(C)==0:break
  refined=method.endswith('_cert')
  if len(C)==1 and method!='fixed':
   if not refined:break
   z,bound=maximal_probe(K,C[0])
   if (H[0]-L[0])*bound/2<=tau*(1+1e-10):break
  t=time.perf_counter();pool=unit(rng.normal(size=(64,D)))
  if len(C)==1 and refined:x=z;wc=1
  elif method.startswith('hybrid'):x,wc=cheap_probe(K,C,L,H,pool,rng,tau,method!='hybrid_pool')
  elif method in ('fixed','random'):x=pool[0];wc=-1
  else:
   if method=='generated':pool=generate(K,C,L,H,pool[:32],rng,tau)
   P=pred(K,pool,C)
   if method.startswith('committee'):
    j=int(np.argmax(np.var(P*((L+H)/2)[:,None],axis=0)));wc=int(score(P[:,j:j+1],L,H,tau)[0][0])
   else:j,w=best(P,L,H,tau);wc=int(w[j])
   x=pool[j]
  plan+=1000*(time.perf_counter()-t);t=time.perf_counter();y=observe(fun,x)+eps[step]*tau;obs+=1000*(time.perf_counter()-t);before=len(C);C,L,H=update(C,L,H,pred(K,x,C)[:,0],y,tau);X.append(x);Y.append(y);trace.append(dict(step=step,before=before,after=len(C),worst=wc,bound=wc<0 or len(C)<=wc))
 pre=len(C);t=time.perf_counter();yv=np.array([observe(fun,x) for x in V])+eps[12:]*tau;obs+=1000*(time.perf_counter()-t)
 for x,y in zip(V,yv):
  if len(C):C,L,H=update(C,L,H,pred(K,x,C)[:,0],y,tau)
 X=np.r_[np.array(X),V];Y=np.r_[Y,yv];win=None;alpha=None;mae=np.nan;cert=True
 if len(C):
  Q=pred(K,X,C);den=np.sum(Q*Q,axis=1);a=np.clip(np.divide(Q@Y,den,out=np.zeros(len(C)),where=den>0),L,H);i=int(np.argmin(np.sum((Q*a[:,None]-Y)**2,axis=1)));win=C[i];alpha=float((L[i]+H[i])/2 if refined and len(C)==1 else a[i]);mae=float(np.mean(abs(pred(K,test,C[i:i+1])[0]*alpha-truth)));cert=np.max(abs(Q[i]*alpha-Y))<=tau+1e-10
 radius=float((H[0]-L[0])*maximal_probe(K,C[0])[1]/2) if len(C)==1 else np.nan
 row=dict(radius=radius,uniform_tau=bool(len(C)==1 and radius<=tau*(1+1e-10)),method=method,initial=len(state[0]),pre_validation=pre,final=len(C),reads=len(Y),accepted=bool(len(C)),unique=len(C)==1,correct=bool(win is not None and true is not None and np.array_equal(win,true)),true_retained=bool(true is not None and np.any(np.all(C==true,axis=1))),mae=mae,certificate=bool(cert),plan_ms=plan,obs_ms=obs,elapsed_ms=1000*(time.perf_counter()-start)+base_ms)
 return row,trace,dict(method=method,X=X.tolist(),Y=Y.tolist(),tau=tau,chosen=None if win is None else win.tolist(),alpha=alpha,final=C.tolist(),L=L.tolist(),H=H.tolist())
def main():
 rows=[];traces=[];audits=[];records=[];patch=np.load(ROOT/'test_patches.npz')['patches'];native=[impulse_kernel(sob(1,0)),impulse_kernel(sob(0,1)),impulse_kernel(sch(1,0)),impulse_kernel(sch(0,1))];methods=['fixed','random','committee','minimax','generated','hybrid_pool','hybrid','hybrid_cert','committee_cert']
 prefix=os.getenv('CRS_PREFIX','active');n=int(os.getenv('CRS_PARENTS','64'));first=int(os.getenv('CRS_FIRST','0'));count=int(os.getenv('CRS_SEEDS','8'))
 if prefix!='active':methods=['fixed','random','committee_cert','generated','hybrid_cert']
 for seed in range(first,first+count):
  rng=np.random.default_rng(20261210+seed);ids=rng.permutation(len(patch));K=np.array(native+[unit(patch[j]+.05*rng.normal(size=D)) for j in ids[:n-4]]);test=np.r_[unit(patch[ids[n-4:n+60]]),unit(rng.normal(size=(32,D)))];V=unit(rng.normal(size=(4,D)))
  for op in range(5):
   if op==0 and seed%2==0:i,j=1,0
   elif op==1 and seed%2==0:i,j=3,2
   else:i,j=sorted(rng.choice(len(K),2,replace=False),reverse=True)
   alpha=rng.uniform(.7,1.7)*rng.choice([-1,1]);a=K[i].reshape(7,7);b=K[j].reshape(7,7)
   def fun(x):
    u=cv2.filter2D(x,-1,a,borderType=B);v=cv2.filter2D(x,-1,b,borderType=B);return alpha*(OPS[op](u,v) if op<4 else np.exp(u))
   true=np.array([op,i,j]) if op<4 else None;truth=np.array([observe(fun,x) for x in test])
   for level in ((.05,.15) if op<4 else (.05,)):
    X=unit(rng.normal(size=(4,D)));clean=np.array([observe(fun,x) for x in X]);tau=level*max(np.max(abs(clean)),1e-9);y=clean+rng.uniform(-1,1,4)*tau;eps=rng.uniform(-1,1,16);t=time.perf_counter();state,returned=retrieve(K,X,y,tau);base=1000*(time.perf_counter()-t);feasible,miss=audit(K,X,y,tau,state[0]);key=f'{seed}-{op}-{level}';audits.append(dict(case=key,returned=returned,feasible=feasible,miss=miss,initial=len(state[0]),true_initial=bool(true is not None and np.any(np.all(state[0]==true,axis=1)))))
    for m in rng.permutation(methods):
     r,tr,rec=run_case(K,state,fun,true,tau,X,y,test,truth,V,eps,m,seed*1000+op*10+int(level*100),base);rows.append(dict(case=key,seed=seed,op=NAMES[op] if op<4 else 'negative_exp',level=level,**r));traces.extend(dict(case=key,method=m,**a) for a in tr);records.append(dict(case=key,K=K.tolist(),true=None if true is None else true.tolist(),**rec))
  print('seed',seed,flush=True);pd.DataFrame(rows).to_csv(ROOT/f'{prefix}_results.csv',index=False);pd.DataFrame(traces).to_csv(ROOT/f'{prefix}_trace.csv',index=False);pd.DataFrame(audits).to_csv(ROOT/f'{prefix}_audit.csv',index=False)
 (ROOT/f'{prefix}_registry.json').write_text(json.dumps(records,allow_nan=False));df=pd.DataFrame(rows);print(df[df.op!='negative_exp'].groupby(['level','method'])[['initial','reads','final','correct','true_retained','unique','mae','plan_ms','elapsed_ms']].mean().to_string());print(df[df.op=='negative_exp'].groupby('method')[['accepted','reads']].sum());print(pd.DataFrame(audits).sum(numeric_only=True));print('bound failures',sum(not t['bound'] for t in traces))
if __name__=='__main__':main()
