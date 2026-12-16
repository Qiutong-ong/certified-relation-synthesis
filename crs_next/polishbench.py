"""Reproducible dev7/dev8 ablation. Run with OPENBLAS_NUM_THREADS=1.
Usage: python -m crs_next.polishbench /path/to/CRS-0.6-dev7.zip
All cases synthetic; full dev7 reference and independent Fraction tests are separate.
"""
import csv, sys, types, zipfile
from time import perf_counter
import numpy as np
from .certified_argmax import CertifiedArgmax


def legacy(path):
    with zipfile.ZipFile(path) as z:
        source=z.read('CRS/crs_next/certified_argmax.py')
    mod=types.ModuleType('crs_next._dev7_reference');mod.__package__='crs_next';sys.modules[mod.__name__]=mod
    exec(compile(source,'dev7/certified_argmax.py','exec'),mod.__dict__)
    return mod.CertifiedArgmax


def main(path):
    old=legacy(path); rng=np.random.default_rng(20261215)
    n,d,r=32000,512,8
    raw=rng.normal(size=(n,d)).astype('f')
    basis=np.linalg.qr(rng.normal(size=(d,r)))[0];anchor=rng.normal(size=d)
    train=(anchor+rng.normal(size=(160,r))@basis.T*8).astype('f')
    scenarios=[]
    for name,amp,noise in [('in_subspace',15,.00001),('moderate_noise',15,.05),('unstructured',0,1)]:
        x=(anchor+amp*rng.normal(size=(16,r))@basis.T+noise*rng.normal(size=(16,d))).astype('f')
        scenarios.append((name,x))
    rows=[]
    for offset in [0.,1000.]:
        w=(raw+offset).astype('f')
        models={};build={}
        for name,cls,kw in [('dev7',old,{}),('dev8_no_quotient',CertifiedArgmax,{'quotient':False}),('dev8',CertifiedArgmax,{'quotient':True})]:
            t=perf_counter();models[name]=cls.from_queries(w,train,rank=r,**kw);build[name]=perf_counter()-t
        for case,xs in scenarios:
            expected=[models['dev7'].full(x) for x in xs]
            funcs=[(k,m.predict) for k,m in models.items()]+[('dev8_full',lambda x:(models['dev8'].full(x),None)),('blas32',lambda x:(int(np.argmax(w@x)),None))]
            stats={};times={k:[] for k,_ in funcs}
            for k,f in funcs:
                got=[f(x) for x in xs]; matches=sum(a==b for (a,_),b in zip(got,expected)); stats[k]=(matches,np.mean([c.evaluated_rows for _,c in got if c is not None]) if k in models else n)
                if k!='blas32': assert matches==len(xs),(case,k,offset)
            for j in range(5):
                rot=j%len(funcs)
                for k,f in funcs[rot:]+funcs[:rot]:
                    t=perf_counter()
                    for x in xs: f(x)
                    times[k].append((perf_counter()-t)*1000/len(xs))
            for k,f in funcs:
                m=models.get(k);row=dict(offset=offset,case=case,method=k,queries=len(xs),matches=stats[k][0],mean_rows=stats[k][1],ms=float(np.median(times[k])),build_s=build.get(k,0),weight_mib=(m.w.nbytes if m else w.nbytes)/2**20,gauge_columns=int(np.count_nonzero(getattr(m,'gauge',[]))))
                print(row,flush=True);rows.append(row)
    with open('results/polish_dev8.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)

def cancellation(path):
    rng=np.random.default_rng(11)
    w=np.tile(np.array([1e20,1.,-1e20,2.],dtype='f'),(512,32))
    w[:,1]=rng.integers(0,4,512);x=np.ones(w.shape[1],'f')
    models=[('dev7',legacy(path)(w,x)),('dev8',CertifiedArgmax(w,x,quotient=False))]
    result=[]
    for name,m in models:
        ts=[]
        for _ in range(3):
            t=perf_counter();i,c=m.predict(x);ts.append((perf_counter()-t)*1e3)
        assert i==2
        result.append((name,i,c.rational_rows,float(np.median(ts))))
    with open('results/cancellation_dev8.csv','w') as f:
        w=csv.writer(f);w.writerow(['method','winner','exact_rows','ms']);w.writerows(result)
    print(result)

if __name__=='__main__':
    main(sys.argv[1]);cancellation(sys.argv[1])
