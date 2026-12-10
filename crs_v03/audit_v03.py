"""Independent constraint replay using SciPy HiGHS and saved observation traces."""
import numpy as np,pandas as pd,json
from scipy.optimize import linprog
from recursive import setup,ROOT,N

def solve(q,A,z,bounds):
 A=np.asarray(A).reshape(-1,N);z=np.asarray(z).reshape(-1,2);B=np.r_[A,-A];b=np.r_[z[:,1],-z[:,0]]
 v=linprog(q,A_ub=B if len(B) else None,b_ub=b if len(B) else None,bounds=bounds,method='highs');w=linprog(-q,A_ub=B if len(B) else None,b_ub=b if len(B) else None,bounds=bounds,method='highs');assert v.success and w.success;return v.fun,-w.fun

def main():
 df=pd.read_csv(ROOT/'recursive_results.csv');tr=json.load(open(ROOT/'recursive_trace.json'));audit=[];last={}
 for a in tr:
  seed,kind,m=a['seed'],a['kind'],a['method'];key=(seed,kind)
  if key not in last:last[key]=setup(*key)
  d=last[key];Q=d['Q'];bounds=d['bounds'];A=[];z=[];obs=a['observations'];by={k:[o for o in obs if o['step']==k] for k in range(36)}
  for r in df[(df.seed==seed)&(df.kind==kind)&(df.method==m)].sort_values('step').itertuples():
   for o in by[r.step]:
    t=o['node'];p=d['pvals'][t];v=d['y'][t]/p;eta=d['tau'][t]/abs(p);A.append(Q[t]);z.append(np.log([v-eta,v+eta]))
   l,h=solve(Q[r.node],A,z,bounds);slack=max(r.lo-l,h-r.hi,0);audit.append(dict(seed=seed,kind=kind,method=m,step=r.step,violation=slack,pass_=slack<2e-8))
  if m=='sparse_lp':print('replay',seed,kind,flush=True)
 # Re-execute promoted blind relations from parent identities, without the learner's prediction arrays.
 btr=json.load(open(ROOT/'blind_trace.json'));br=[]
 for a in btr:
  key=(a['seed'],a['kind']);d=last.setdefault(key,setup(*key)) if key not in last else last[key];Q=d['Q'];exp=list(Q[:N]);F=list(d['T'][:N]);A=[];Z=[]
  for t in a['trace']:
   p=t['promotion'];
   if p is None:continue
   i,j=p['parents'];q=exp[i]+exp[j];f=F[i]*F[j];assert np.array_equal(q,p['exp']);truth=d['T'][t['target']]*d['true_gain'][t['target']];interval=np.exp(p['interval']);est=interval.mean();r=(interval[1]-interval[0])/2
   e=max(abs(est*f-truth));violation=max(e-r,0);A.append(q);Z.append(p['obs']);l,h=solve(q,A,Z,d['bounds']);slack=max(p['interval'][0]-l,h-p['interval'][1],0);br.append(dict(seed=key[0],kind=key[1],method=a['method'],step=t['step'],violation=violation,lp_violation=slack,pass_=violation<2e-8 and slack<2e-8 and np.array_equal(q,Q[t['target']])))
   if a['method']!='frozen':exp.append(q);F.append(f)
 df=pd.DataFrame(audit);b=pd.DataFrame(br);df.to_csv(ROOT/'lp_replay.csv',index=False);b.to_csv(ROOT/'blind_replay.csv',index=False);print('LP',len(df),df.pass_.sum(),df.violation.max());print('blind',len(b),b.pass_.sum(),b[['violation','lp_violation']].max());assert df.pass_.all() and b.pass_.all()
if __name__=='__main__':main()
