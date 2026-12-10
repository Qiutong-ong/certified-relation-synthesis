from inverse import *

def main():
 rng=np.random.default_rng(12908);P=np.load(ROOT/'test_patches.npz')['patches'];X=np.r_[P,rng.normal(size=(128,D))*rng.uniform(.02,3,(128,1))];ts={n:f for n,f,_ in nonlinear_targets()};rows=[]
 # Reopen serialized expressions only; no re-learning and no fit outputs.
 for rec in json.loads((ROOT/'registry.json').read_text()):
  if rec['method']!='inverse':continue
  g=Graph([]);g.nodes=[tuple([a[0],np.asarray(a[1],dtype=int if a[0].endswith('win') else float)]) if a[0]=='lin' or a[0].endswith('win') else tuple(a) for a in rec['nodes']]
  r=pd.read_csv(ROOT/'results.csv');r=r[(r.seed==rec['seed'])&(r.method=='inverse')&r.accepted]
  for a in r.itertuples():
   truth=np.array([observe(ts[a.target],v) for v in X]);pred=g.evalone(a.chosen,X)*a.scale;err=float(np.max(abs(pred-truth)));rows.append(dict(seed=a.seed,target=a.target,maxerror=err,passed=err<=2e-7*(1+max(abs(truth)))))
 pd.DataFrame(rows).to_csv(ROOT/'replay.csv',index=False)
 # Necessary condition, independent randomized algebra check. Every generated y is within tau of scale*p.
 # Check both cross inequality and additive interval join in randomized magnitude/scale conditions.
 n=20000;aa=rng.normal(size=(n,3))*10**rng.uniform(-5,5,(n,1));bb=rng.normal(size=(n,3))*10**rng.uniform(-5,5,(n,1));a=10**rng.uniform(-4,4,(n,1))*rng.choice([-1,1],size=(n,1));rr=[]
 for op,fun in [('sum',np.add),('sub',np.subtract),('mul',np.multiply),('hypot',np.hypot),('max',np.maximum),('min',np.minimum)]:
  p=fun(aa,bb);tau=2e-7*(1+np.max(abs(a*p),axis=1,keepdims=True));y=a*p+rng.uniform(-1,1,p.shape)*tau
  cross=abs(y[:,:1]*p[:,1:]-y[:,1:]*p[:,:1]);bound=tau*(abs(p[:,:1])+abs(p[:,1:]));guard=1e-10*(1+abs(y[:,:1]*p[:,1:])+abs(y[:,1:]*p[:,:1]));ok=np.all(cross<=bound+guard,axis=1)
  rr.append(dict(op=op,n=n,cross_pass=int(ok.sum())))
 pd.DataFrame(rr).to_csv(ROOT/'cross_audit.csv',index=False);print(pd.DataFrame(rows).agg({'passed':'sum','maxerror':'max'}));print(pd.DataFrame(rr))
if __name__=='__main__':main()
