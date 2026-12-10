"""Recursive blind composition: hidden target recipe, empirical identity check.
All proposed recipes are products of previously promoted relations (degree<=5).
"""
import numpy as np,pandas as pd,time,json
from recursive import setup,State,boxbound,intersect,radius,GOAL,ROOT,N
from active_v02 import score
from noise import intervals

def learn(d,method):
 st=State(d['bounds'],'witness_lp' if method=='recursive_joint' else 'box'); Q=d['Q'];S=d['S'];T=d['T'];n=d['npanel'];P=S[:N].copy();exps=list(Q[:N].copy());accepted=[];rows=[];trace=[];total=0;start=time.perf_counter()
 for step,t in enumerate(d['seq']):
  rng=np.random.default_rng(11231+d['seed']*100+step);t0=time.perf_counter();qtrue=Q[t];gain=d['true_gain'][t];tau=d['tau'][t];truth=T[t]*gain;noise=rng.uniform(-1,1,len(truth))*tau;Y=truth+noise
  # Use only previously promoted parents; finite grammar, no target structure supplied.
  candidates=[];pred=[];bounds=[];seen={tuple(q) for q in exps};found=set()
  for i in range(len(exps)):
   for j in range(i+1):
    q=exps[i]+exps[j];key=tuple(q)
    if q.sum()>5 or key in seen or key in found:continue
    found.add(key);candidates.append((i,j,q));pred.append(P[i]*P[j]);bounds.append(boxbound(q,st.l,st.h))
  if not pred:
   rows.append(dict(seed=d['seed'],kind=d['kind'],method=method,step=step,reads=0,success=False,true_in=False,initial=0,remaining=0,cert=False,mae=np.nan,elapsed_ms=1000*(time.perf_counter()-t0)));continue
  pred=np.array(pred);bounds=np.array(bounds);initial=len(pred);true_in=tuple(qtrue) in found
  C=np.arange(len(pred));L,H=np.exp(bounds.T);reads=[];true_retained=true_in
  def update(x):
   nonlocal C,L,H,total,true_retained
   p=pred[C,x];z=Y[x];nz=p!=0;aa=np.divide(z-tau,p,out=np.zeros_like(p),where=nz);bb=np.divide(z+tau,p,out=np.zeros_like(p),where=nz);l=np.maximum(L,np.where(nz,np.minimum(aa,bb),-np.inf));h=np.minimum(H,np.where(nz,np.maximum(aa,bb),np.inf));ok=(l<=h+1e-12)&(nz|(abs(z)<=tau+1e-12));C,L,H=C[ok],l[ok],h[ok];reads.append(int(x));total+=1
   if true_in:true_retained &= any(np.array_equal(candidates[i][2],qtrue) for i in C)
  # High-output candidates in previous library determine first probe; no target outputs used to select.
  first=int(np.argmax(np.mean(pred[:,:n]**2,axis=0)));update(first)
  for k in range(7):
   if len(C)<=1:break
   ids=np.setdiff1d(np.arange(n),reads);Qp=pred[C][:,ids];center=(L+H)/2;var=np.var(Qp*center[:,None],axis=0);short=np.argsort(-var)[:8];w,a=score(Qp[:,short],L,H,tau);x=int(ids[short[np.lexsort((w,a))[0]]]);update(x)
  # Additional four genuinely unused input indices, shared independent noise; these count in budget.
  if len(C):
   for x in rng.choice(np.setdiff1d(np.arange(n),reads),4,replace=False):
    update(int(x))
    if not len(C):break
  success=correct=cert=False;mae=np.nan;out=None
  if len(C)==1:
   ci=int(C[0]);i,j,q=candidates[ci];obs=np.log([L[0],H[0]]);z=intersect(obs,st.bound(q))
   if z[0]<=z[1] and radius(z)>GOAL:
    x=int(np.argmax(abs(pred[ci,:n])));
    if x not in reads:update(x)
    if len(C)==1:obs=np.log([L[0],H[0]]);z=intersect(obs,st.bound(q))
   if len(C)==1 and z[0]<=z[1] and radius(z)<=GOAL+1e-9:
    est=np.exp(z).mean();correct=bool(np.array_equal(q,qtrue));cert=correct and abs(est-gain)<=radius(z)+1e-9;mae=float(np.mean(abs(est*pred[ci,n:]-truth[n:])));success=True
    # Empirical certificate applies conditional on the true recipe being in the grammar.
    st.update(q,obs);out=dict(exp=q.tolist(),parents=[i,j],interval=z.tolist(),obs=obs.tolist())
    if method!='frozen':exps.append(q.copy());P=np.r_[P,pred[ci:ci+1]];accepted.append(out)
  if true_in:assert true_retained
  if success and true_in:assert cert
  rows.append(dict(seed=d['seed'],kind=d['kind'],method=method,step=step,reads=len(reads),success=success,correct=correct,true_in=true_in,initial=initial,remaining=len(C),cert=cert,mae=mae,elapsed_ms=1000*(time.perf_counter()-t0),recursive_parent=bool(success and max(out['parents'])>=N)))
  trace.append(dict(step=step,target=int(t),reads=reads,observed=Y[reads].tolist(),tau=float(tau),promotion=out))
 return rows,dict(seed=d['seed'],kind=d['kind'],method=method,trace=trace)

def main():
 rows=[];tr=[]
 for s in range(8,12):
  for k in ['structured','random']:
   d=setup(s,k)
   for m in ['frozen','recursive_box','recursive_joint']:
    a,b=learn(d,m);rows+=a;tr.append(b)
   print(s,k,flush=True)
 df=pd.DataFrame(rows);df.to_csv(ROOT/'blind_results.csv',index=False);(ROOT/'blind_trace.json').write_text(json.dumps(tr));print(df.groupby(['kind','method'])[['reads','success','correct','true_in','cert','recursive_parent','mae','elapsed_ms']].mean().to_string());print(df.groupby('method')[['success','correct','true_in','cert','recursive_parent']].sum())
if __name__=='__main__':main()
