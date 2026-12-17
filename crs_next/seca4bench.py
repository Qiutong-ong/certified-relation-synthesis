"""Real data comparison, fixed prefixes, separate reference/history/validation/test.
Natural image patches are correlated workload checks, not independent images.
"""
import json, platform
from statistics import median
from time import perf_counter as clock
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits, load_sample_images
from threadpoolctl import threadpool_limits, threadpool_info
from .certified_argmax import CertifiedArgmax
from .coordinate_argmax import CoordinateArgmax, coordinate_order
from .native_argmax import NativeCoordinateArgmax, NativeFullArgmax, TimedCoordinateArgmax, _native


def norm(a):
    a=np.ascontiguousarray(a,dtype='f')
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-15)


def datasets(seed):
    rng=np.random.default_rng(seed)
    x=load_digits().data;ids=rng.permutation(len(x))
    yield 'digits',tuple(norm(x[i]) for i in (ids[:1000],ids[1000:1128],ids[1128:1200],ids[1200:])),24
    for name,img in zip(('china','flower'),load_sample_images().images,strict=True):
        a=np.lib.stride_tricks.sliding_window_view(img,(16,16),axis=(0,1))[::3,::3]
        a=a.reshape(a.shape[0],a.shape[1],-1);middle=a.shape[1]//2
        w=a[:,:middle].reshape(-1,768);q=a[:,middle+6:].reshape(-1,768)
        w=w[rng.permutation(len(w))[:6000]];ids=rng.permutation(len(q))
        yield name,tuple(norm(i) for i in (w,q[ids[:128]],q[ids[128:192]],q[ids[192:576]])),240


def matched_full(m,x):
    # Same GEMM tile and orientation, old NumPy interval reduction.
    result=[];rows=np.arange(m.n);tile=max(1,min(64,262144//m.n))
    tiny=4*(m.d+2)*np.finfo('f').tiny;maxnorm=m.row_norm.max()
    for start in range(0,len(x),tile):
        block=x[start:start+tile];mx=np.max(abs(block),axis=1).astype('d')
        safe=(mx>0)&(mx*maxnorm<np.finfo('f').max/4)
        scores=np.ascontiguousarray(block[safe]@m.w.T) if safe.any() else None
        slot=0
        for j,q in enumerate(block):
            q64=q.astype('d')
            if not safe[j]:result.append(m.predict_full(q));continue
            values=scores[slot];slot+=1
            if not np.isfinite(values).all():result.append(m.predict_full(q));continue
            err=np.nextafter(m.e32*(m.row_norm*mx[j])+tiny,np.inf)
            possible=m._possible(rows,values.astype('d'),err)
            winner,exact=(int(possible[0]),0) if len(possible)==1 else m._choose(q64,possible)
            result.append((winner,m._full_receipt(q64,winner,exact)))
    return result


def run(name,data,prefix,seed):
    w,h,v,q=data
    t=clock();m=CertifiedArgmax(w,np.zeros(w.shape[1]),quotient=False);base_build=clock()-t
    t=clock();order=coordinate_order(m,h,objective='energy');order_s=clock()-t
    t=clock();old=CoordinateArgmax(m,order,prefix);old_build=clock()-t
    t=clock();native=NativeCoordinateArgmax(m,order,prefix);native_build=clock()-t
    t=clock();full=NativeFullArgmax(m);full_build=clock()-t
    if native.kernel is None or full.kernel is None:raise RuntimeError('native compiler required')
    t=clock();learned=TimedCoordinateArgmax(m,h,v,prefixes=(prefix,),lifetime=10000,batch=True);learned_build=clock()-t
    fns={'seca3_full':lambda:[m.predict_full(x) for x in q],
         'seca3_batch':lambda:m.predict_full_batch(q),
         'seca3_coordinate':lambda:[old.predict(x) for x in q],
         'python_matched_batch':lambda:matched_full(m,q),
         'native_coordinate':lambda:[native.predict(x) for x in q],
         'native_coordinate_batch':lambda:native.predict_batch(q),
         'native_full_batch':lambda:full.predict_batch(q),
         'timed_policy':lambda:learned.predict_batch(q)}
    ref=[i for i,_ in m.predict_full_batch(q)];times={k:[] for k in fns};counts={}
    rng=np.random.default_rng(seed+819)
    for k,fn in fns.items():
        result=fn();assert [i for i,_ in result]==ref,k
        counts[k]=float(np.mean([r.evaluated_rows for _,r in result]))
    for _ in range(3):
        for k in rng.permutation(list(fns)):
            t=clock();result=fns[k]();times[k].append(clock()-t)
            assert [i for i,_ in result]==ref,k
    def raw():
        tile=max(1,min(64,262144//m.n))
        return np.concatenate([np.argmax(q[i:i+tile]@m.w.T,axis=1) for i in range(0,len(q),tile)])
    raw_times=[]
    for _ in range(3):
        t=clock();raw_result=raw();raw_times.append(clock()-t)
    checked=[]
    for query,(winner,receipt) in zip(q,native.predict_batch(q)):
        valid,n=native.verify_screened(query,winner,receipt);assert valid;checked.append(n)
    return {'data':name,'seed':seed,'n':len(w),'d':w.shape[1],'queries':len(q),'prefix':prefix,
            'common_build_s':base_build,'order_s':order_s,'old_build_s':old_build,'native_build_s':native_build,
            'native_full_build_s':full_build,'timed_build_s':learned_build,'timed_selection':learned.selection,
            'seconds':{k:median(v) for k,v in times.items()},'all_seconds':times,'evaluated_rows':counts,
            'raw_fp32_s':median(raw_times),'raw_matches':int(np.sum(raw_result==ref)),
            'verified':len(checked),'verification_mean_rows':float(np.mean(checked))}


def main():
    with threadpool_limits(limits=1):
        t=clock();_native();compile_s=clock()-t
        result={'compile_s':compile_s,'platform':platform.platform(),'threadpools':threadpool_info(),'runs':[]}
        for seed in (42,43,44):
            for name,data,prefix in datasets(seed):
                r=run(name,data,prefix,seed);result['runs'].append(r)
                print(name,seed,{k:round(v,4) for k,v in r['seconds'].items()},r['timed_selection']['selected'],flush=True)
                Path('results/seca4_native.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
