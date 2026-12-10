from inverse import *
def run():
 P=np.load(ROOT/'test_patches.npz')['patches'];ts=nonlinear_targets();truth=np.array([[observe(f,p) for p in P] for _,f,_ in ts]);d=pd.read_csv(ROOT/'linear.csv');K=np.load(ROOT/'linear_kernels.npz')['kernels'];base=[impulse_kernel(f) for _,f in source];rows=[];streams=[];audits=[];regs=[];probes=[]
 methods=['prefix','targeted','inverse','inverse_product_hypot']
 for seed in range(8):
  rng=np.random.default_rng(7620+seed);X0=np.array([norm(rng.normal(size=D))*rng.uniform(.35,1.7) for _ in range(8)]);X=np.r_[X0,2*X0[:4]];V=np.array([(norm(rng.normal(size=D)) if i<4 else norm(rng.random(D)*(1 if i<6 else -1)))*rng.uniform(.3,2.) for i in range(8)]);extra=rng.normal(size=(64,D))*rng.uniform(.02,2,(64,1));test=np.r_[P,extra];T=np.c_[truth,np.array([[observe(f,p) for p in extra] for _,f,_ in ts])]
  ix=d.index[(d.ordering=='course')&(d.seed==seed)&(d.method=='delta')&d.accepted].tolist();old=base+[K[i] for i in ix];order=np.r_[rng.permutation(7),7+rng.permutation(11)];gs={};init={}
  for m in rng.permutation(methods):
   t=time.perf_counter();gs[m]=Inverse(old,extremes=m=='inverse') if m.startswith('inverse') else Virtual(old,m) if m=='virtual' else Strong(old) if m=='baseline' else Targeted(old) if m=='targeted' else Prefix(old) if m=='prefix' else Demand(old,m!='no_cache');init[m]=1000*(time.perf_counter()-t)
  for pos,idx in enumerate(order):
   name,f,kind=ts[idx];out={}
   for m in rng.permutation(methods):
    g=gs[m];before=g.work;t=time.perf_counter();fit=np.array([observe(f,x) for x in X]);valid=np.array([observe(f,x) for x in V]);hits,scanned,checks,degree=g.select2(X,fit);ok=False;j=-1;a=0.;ve=np.nan;pred=None
    if hits:
     j,a=hits[0];ve=float(np.max(abs(g.evalone(j,V)*a-valid)));ok=ve<=2e-7*(1+max(abs(valid)))
     if ok:g.promote(j if abs(a-1)<1e-10 else g.node('scale',j,a))
    ms=1000*(time.perf_counter()-t)
    if ok:pred=g.evalone(j,test)*a
    te=float(np.max(abs(pred-T[idx]))) if ok else np.nan
    rows.append(dict(seed=seed,pos=pos,target=name,kind=kind,method=m,accepted=ok,reads=20,nodes=len(g.nodes),parents=len(g.parents),scanned=scanned,checks=checks,degree=degree,ms=ms,work=g.work-before,validation_error=ve,test_maxerror=te,chosen=j,scale=a,expression=g.expression(j) if ok else ''));out[m]=(ok,pred)
   for m in methods[1:]:
    a,b=out['prefix'],out[m];audits.append(dict(seed=seed,pos=pos,target=name,method=m,accept_equal=a[0]==b[0],max_prediction_difference=np.max(abs(a[1]-b[1])) if a[0] and b[0] else np.nan))
   probes.append(dict(seed=seed,pos=pos,target=name,fit=fit.tolist(),validation=valid.tolist()))
  for m,g in gs.items():
   streams.append(dict(seed=seed,method=m,init_ms=init[m],nodes=len(g.nodes),candidates=len(g.candidates),parents=len(g.parents),work=g.work,recipes=g.recipes_count,aliases=len(g.aliases),pending=sum(map(len,g.pending.values())),pair_tests=getattr(g,'pair_tests',0),join_queries=getattr(g,'join_queries',0),join_pairs=getattr(g,'join_pairs',0),packed=getattr(g,'generated',getattr(g,'packed',0)),skipped=getattr(g,'skipped',0),evaluated=getattr(g,'evaluated',0),packed_peak=getattr(g,'peak_packed',0),cache_bytes=g.peak,scanned=g.scans,inv_queries=getattr(g,'inv_queries',0),inv_pairs=getattr(g,'inv_pairs',0),dom_tests=getattr(g,'dom_tests',0)))
   regs.append(dict(seed=seed,method=m,nodes=g.serialize(),parents=g.parents,aliases=g.aliases,pending=list(g.pending.items()),skip_aliases=getattr(g,'skip_aliases',[])))
  print('seed',seed,flush=True)
 pd.DataFrame(rows).to_csv(ROOT/'results.csv',index=False);pd.DataFrame(streams).to_csv(ROOT/'streams.csv',index=False);pd.DataFrame(audits).to_csv(ROOT/'audit.csv',index=False);(ROOT/'registry.json').write_text(json.dumps(regs));(ROOT/'probes.json').write_text(json.dumps(probes));r=pd.DataFrame(rows);s=pd.DataFrame(streams);print(r.groupby(['method','kind']).accepted.sum());print(r.groupby(['method','seed']).ms.sum().groupby('method').median());print(s.groupby('method').mean(numeric_only=True).to_string());print(pd.DataFrame(audits).groupby('method').agg({'accept_equal':'sum','max_prediction_difference':'max'}))
if __name__=='__main__':run()
