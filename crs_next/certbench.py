"""Dev7 numerical certificate benchmarks; synthetic, frozen training/test split."""
import csv
from time import perf_counter
import numpy as np
from . import CertifiedArgmax, CertifiedWide, LeadRelationWide
from .relationbench import synthetic
from .realbench import history,outcome


def argmax_bench():
    r=np.random.default_rng(873)
    n,d,rank=32000,512,8
    w=r.normal(size=(n,d)).astype('f');basis=np.linalg.qr(r.normal(size=(d,rank)))[0]
    a=r.normal(size=d).astype('f')
    # Training queries and test coefficients/noise are independent.
    train=(a+r.normal(size=(160,rank))@basis.T*8).astype('f')
    start=perf_counter();sub=CertifiedArgmax.from_queries(w,train,rank=rank);fit=perf_counter()-start
    start=perf_counter();anchor=CertifiedArgmax(w,sub.anchor);afit=perf_counter()-start
    rows=[]
    for case,amp,noise in [('near_anchor',0,.001),('far_in_subspace',15,.00001),('far_small_noise',15,.005),('far_moderate_noise',15,.05),('unstructured',0,1)]:
        center=sub.anchor if case=='near_anchor' else a
        xs=(center+amp*r.normal(size=(16,rank))@basis.T+noise*r.normal(size=(16,d))).astype('f')
        refs=[sub.full(x) for x in xs]
        funcs=[('blas32',lambda x:(int(np.argmax(w@x)),None)),('full_exact_reference',lambda x:(sub.full(x),None)),('anchor',anchor.predict),('subspace',sub.predict)]
        stats={k:[] for k,_ in funcs}; timings={k:[] for k,_ in funcs}
        for k,f in funcs:
            for x,ref in zip(xs,refs):
                i,c=f(x);assert i==ref,(case,k,i,ref)
                if c:stats[k].append((c.evaluated_rows,c.rational_rows))
        for j in range(3):
            for k,f in funcs[j%4:]+funcs[:j%4]:
                start=perf_counter()
                for x in xs:f(x)
                timings[k].append((perf_counter()-start)*1000/len(xs))
        for k,_ in funcs:
            s=stats[k];row=dict(case=case,method=k,queries=len(xs),rows=n,dim=d,rank=rank,mean_rows=float(np.mean([v[0] for v in s])) if s else n,rational_rows=sum(v[1] for v in s) if s else '',ms=float(np.median(timings[k])),matches=len(xs),build_s=fit if k=='subspace' else afit if k=='anchor' else 0)
            rows.append(row);print(row,flush=True)
    with open('results/argmax_dev7.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)


def wide_bench():
    raw=synthetic(17,'stable',921);n,d=raw.shape;a,b=int(n*.6),int(n*.8)
    x=((raw-raw[:a].mean(0))/raw[:a].std(0)).astype('f');t=np.arange(b,n-95,96);z=history(x,t);y=outcome(x,t)
    m=LeadRelationWide().fit(x[:a],x[a:b]);c=CertifiedWide(m)
    def call(e):
        ps=[];rs=[]
        for j in range(0,len(t),4):
            p,r=c.predict(z[j:j+4],t[j:j+4],tolerance=e);ps.append(p);rs.append(r)
        return np.concatenate(ps),rs
    f=np.concatenate([c.full(z[j:j+4],t[j:j+4]) for j in range(0,len(t),4)])
    old=np.concatenate([m.rollout(z[j:j+4],t[j:j+4]) for j in range(0,len(t),4)])
    print('legacy dev6 lead MSE',np.mean((old-y)**2),flush=True)
    rows=[]
    for e in [0,.01,.05,.25,1]:
        p,rs=call(e);diff=float(np.max(abs(p-f)));bound=max(r.obligation.bound for r in rs)
        assert diff<=bound<=e
        ts=[]
        for i in range(3):
            start=perf_counter();call(e);ts.append((perf_counter()-start)*1000)
        row=dict(tolerance=e,origins=len(t),channels=d,skipped=sum(r.skipped for r in rs),tiles=sum(r.tiles for r in rs),max_error=diff,certificate_bound=bound,mse=float(np.mean((p-y)**2)),ms=float(np.median(ts)))
        rows.append(row);print(row,flush=True)
    with open('results/wide_dev7.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)

if __name__=='__main__':
    argmax_bench();wide_bench()
