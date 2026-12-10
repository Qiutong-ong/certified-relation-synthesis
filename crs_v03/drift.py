"""Controlled single-root parameter drift after calibration. Old evidence is versioned."""
import json,time,numpy as np,pandas as pd
from scipy.optimize import linprog
from recursive import setup,ROOT,N,ETA,GOAL,radius
from audit_v03 import solve

def poly_bound(q,A,Z,bounds):
 A=np.asarray(A);Z=np.asarray(Z);B=np.r_[A,-A];b=np.r_[Z[:,1],-Z[:,0]]
 l=linprog(q,A_ub=B,b_ub=b,bounds=bounds,method='highs');h=linprog(-q,A_ub=B,b_ub=b,bounds=bounds,method='highs')
 if not l.success or not h.success:return None
 return np.array([l.fun-1e-9,-h.fun+1e-9])

def run(d,old,changed,shift,method,seed):
 rng=np.random.default_rng(seed);Q=d['Q'];tasks=d['seq'];A=[Q[o['node']] for o in old];Z=[d['measurement'][o['node']] for o in old];bounds=d['bounds'];oldb={i:np.array(solve(Q[i],A,Z,bounds)) for i in tasks}
 gains=d['true_gain']*np.exp(Q[:,changed]*shift) if changed>=0 else d['true_gain'].copy();eta=rng.uniform(-1,1,len(Q))*ETA
 # new physical observations from precomputed OpenCV shape at chosen panel point
 actual=d['T'][np.arange(len(Q)),d['probes']]*gains+d['pvals']*eta;newgain=actual/d['pvals'];newz=np.log(np.c_[newgain-ETA,newgain+ETA]);assert np.all(newz[:,0]<=np.log(gains)+1e-12) and np.all(newz[:,1]>=np.log(gains)-1e-12)
 C={j:np.array([-.08,.08]) for j in range(N)};C[-1]=np.array([0.,0.]);seen=[];truth_kept=True;start=time.perf_counter()
 def upd(t):
  nonlocal truth_kept
  seen.append(t);l,h=oldb[t];a,b=newz[t]
  for j in list(C):
   k=Q[t,j] if j>=0 else 0
   if not k:
    if a>h+1e-9 or b<l-1e-9:del C[j]
   else:
    z=np.array([max(C[j][0],(a-h)/k-1e-9),min(C[j][1],(b-l)/k+1e-9)])
    if z[0]>z[1]:del C[j]
    else:C[j]=z
  truth_kept &= changed in C
 def union(t):
  q=Q[t];a,b=oldb[t];return np.array([a+min((q[j]*z[0] if j>=0 else 0) for j,z in C.items()),b+max((q[j]*z[1] if j>=0 else 0) for j,z in C.items())])
 if method in ('active','random','active_union'):
  for _ in range(12):
   if len(C)<=1:break
   if method=='active_union' and all(radius(union(t))<=GOAL for t in tasks):break
   avail=[i for i in tasks if i not in seen];js=list(C)
   if method=='random':t=int(rng.choice(avail))
   else:
    # Balanced support split, then favor narrow old gain evidence. No new outputs used.
    scores=[(min(sum(j>=0 and Q[i,j]>0 for j in js),sum(j<0 or Q[i,j]==0 for j in js)),-(oldb[i][1]-oldb[i][0])) for i in avail];t=avail[max(range(len(avail)),key=lambda k:scores[k])]
   upd(t)
 diag=len(seen);unique=len(C)==1;who=next(iter(C)) if unique else None;correct=unique and who==changed
 # Fixed known-root oracle for comparison, no diagnosis cost. Direct baseline re-read all.
 if method=='oracle':who=changed;unique=correct=True
 certs=[];reused=0
 for i in tasks:
  q=Q[i];z=None
  if method=='direct':pass
  elif method=='active_union' and not unique:
   z=union(i)
   if i in seen:z=np.array([max(z[0],newz[i,0]),min(z[1],newz[i,1])])
  elif unique:
   if who==-1 or q[who]==0:z=oldb[i];reused+=1
   elif method!='oracle':
    aa=[np.r_[a,0] for a in A];zz=list(Z)
    for t in seen:aa.append(np.r_[Q[t],Q[t,who]]);zz.append(newz[t])
    z=poly_bound(np.r_[q,q[who]],aa,zz,list(bounds)+[tuple(C[who])]);assert z is not None
  if z is None or radius(z)>GOAL:
   if i not in seen:
    if method=='active_union':upd(i)
    else:seen.append(i)
   z=newz[i]
  lo,hi=np.exp(z);err=abs((lo+hi)/2-gains[i]);certs.append(lo-1e-8<=gains[i]<=hi+1e-8 and radius(z)<=GOAL+1e-8 and err<=radius(z)+1e-8)
 return dict(seed=d['seed'],kind=d['kind'],changed=changed,shift=shift,method=method,diagnostic_reads=diag,reads=len(seen),unique=unique,correct=correct,retained=truth_kept,reused=reused,cert=sum(certs),elapsed_ms=1000*(time.perf_counter()-start),remaining=len(C))

def main():
 old=json.load(open(ROOT/'recursive_trace.json'));rows=[]
 for a in old:
  if a['method']!='joint_lp':continue
  d=setup(a['seed'],a['kind']);rng=np.random.default_rng(8861+a['seed']);j=int(rng.integers(N));shift=float(rng.choice([-1,1])*rng.uniform(.025,.05))
  for method in ['direct','oracle','random','active','active_union']:rows.append(run(d,a['observations'],j,shift,method,812+a['seed']))
  if a['seed']<2:
   for method in ['random','active','active_union']:rows.append(run(d,a['observations'],-1,0.,method,812+a['seed']))
 df=pd.DataFrame(rows);df.to_csv(ROOT/'drift_results.csv',index=False);print(df[df.changed>=0].groupby('method')[['diagnostic_reads','reads','correct','reused','cert','elapsed_ms']].mean().to_string());print(df[df.changed<0][['method','remaining','correct','cert','reads']].to_string(index=False));assert df.retained.all() and (df.cert==36).all()
if __name__=='__main__':main()
