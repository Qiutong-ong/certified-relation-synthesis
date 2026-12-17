"""SECA.16 independent audit, run with OPENBLAS_NUM_THREADS=1."""
import json,sys,time
from pathlib import Path
from statistics import median
from fractions import Fraction
import numpy as np
from crs_v05 import AbstractRelationSpace
from crs_v05.test_audit import exhaustive_templates
from crs_v05.abstractcompile import port_properties,history_matrix
from crs_v05.abstractspace import instantiate
from crs_v05.continual import _Values
from crs_v05.growthspace import pair_scores
from crs_v05.quotientspace import _quotient_cv
from crs_v05.innovation import _moment_cv
from crs_next import CertifiedArgmax,NativeFullArgmax,NativeCoordinateArgmax

def templates():
    rows=[]
    for count,unique in ((4,False),(8,False),(16,False),(32,False),(16,True)):
        for seed in (16101,16102,16103):
            r=np.random.default_rng(seed);lib=AbstractRelationSpace(source_capacity=32,template_capacity=32)
            pool=[('sin',('*',i,j)) for i in range(16) for j in range(i+1,16)] if unique else [('sin',('*',i,j)) for i,j in ((0,1),(2,3),(0,2),(1,3))]+[('cos',('-',i,j)) for i,j in ((0,1),(2,3),(0,2),(1,3))]
            r.shuffle(pool)
            for i in range(count):
                ns=tuple(pool[i*4:i*4+4]) if unique else tuple(pool[j] for j in r.choice(len(pool),4,replace=False));lib._records[str(i)]=(16 if unique else 4,ns)
            times=[[],[]];outs=[None,None]
            for _ in range(5):
                for j in r.permutation(2):
                    lib._templates=None;t=time.perf_counter();outs[j]=exhaustive_templates(lib) if j==0 else lib.templates;times[j].append(time.perf_counter()-t)
            assert outs[0]==outs[1]
            rows.append(dict(tasks=count,seed=seed,old_s=median(times[0]),new_s=median(times[1]),templates=len(outs[1]),unique_terms=len(set(n for _,ns in lib._records.values() for n in ns)),unique_control=unique))
    return rows

def exact(w,x):
    x=[Fraction(float(a)) for a in x];vals=[sum(Fraction(float(a))*b for a,b in zip(row,x)) for row in w];return vals.index(max(vals))

def numerical():
    rng=np.random.default_rng(16171);rows=[]
    for kind in ('normal','wide_exponent','cancellation','ties'):
        for trial in range(4):
            d=17;n=137
            if kind=='wide_exponent':
                w=np.ldexp(rng.uniform(-1,1,(n,d)),rng.integers(-148,127,(n,d))).astype('f');q=np.ldexp(rng.uniform(-1,1,(8,d)),rng.integers(-148,127,(8,d))).astype('f')
            else:
                w=rng.normal(size=(n,d)).astype('f');q=rng.normal(size=(8,d)).astype('f')
                if kind=='ties':w[1::2]=w[::2][:len(w[1::2])];q[0]=0
                if kind=='cancellation':w[:,0]=1e25;w[:,1]=-1e25;q[:,0]=q[:,1]=1
            m=CertifiedArgmax(w,np.zeros(d),quotient=bool(trial%2));f=NativeFullArgmax(m);p=NativeCoordinateArgmax(m,rng.permutation(d),8,groups=3)
            ref=[exact(w,x) for x in q];methods={'python_full':m.predict_full_batch(q),'native_full':f.predict_batch(q),'native_prefix':p.predict_batch(q)}
            checks={k:sum(i==e for (i,_),e in zip(v,ref)) for k,v in methods.items()}
            receipts=sum(m.verify_receipt(x,i,rec) for x,(i,rec) in zip(q,methods['native_full']));screened=sum(p.verify_screened(x,i,rec)[0] for x,(i,rec) in zip(q,methods['native_prefix']))
            assert all(v==len(q) for v in checks.values()) and receipts==screened==len(q)
            rows.append(dict(kind=kind,trial=trial,queries=len(q),native_available=f.kernel is not None and p.kernel is not None,checks=checks,full_receipts=receipts,screened_receipts=screened))
    return rows

def identities():
    r=np.random.default_rng(16172);A,B,C=(('port',i) for i in range(3));ts=[]
    for op in ('sin','cos','abs'):
        for inner,arity in ((('+',A,B),2),(('-',A,B),2),(('*',A,B),2),(('-',('*',A,C),('*',B,C)),3),(('+',('-',A,B),('-',B,A)),2)):
            ts.append(((op,inner),arity))
    x=r.uniform(-3,3,(256,3));x[:4]=[[0.,-0.,1.],[-0.,0.,-1.],[1.,1.,0.],[-1.,-1.,0.]];count=0
    for t,arity in ts:
        base=instantiate(t,tuple(range(arity)))
        for p,s in port_properties(t,arity):
            other=instantiate(t,p);ref=np.column_stack([_Values(x).get(n) for n in (base,other)]);h=history_matrix((base,other),x[:128],x[128:],aliases=((1,0,s),))
            np.testing.assert_array_equal(h,ref);np.testing.assert_array_equal(np.signbit(h),np.signbit(ref));count+=len(x)
    return dict(templates=len(ts),row_identity_checks=count,max_abs_diff=0.)

def algebra():
    rng=np.random.default_rng(16173);rows=[]
    for n,p in ((128,16),(512,32),(1024,64)):
        for case in range(4):
            z=rng.normal(size=(n,p));r=rng.normal(size=n)
            if case==1:z[:,1]=z[:,0]
            if case==2:z[:,0]=1.
            if case==3:z[:,1]=z[:,0]+1e-8*rng.normal(size=n)
            a=pair_scores(z,r)[2];b=pair_scores(z,r,materialize=True)[2];np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
            B=rng.normal(size=(n,4));H=rng.normal(size=(n,3));R=rng.normal(size=(3,12));folds=np.array_split(rng.permutation(n),3)
            c=_quotient_cv(B,H,R,r,folds);d=_moment_cv(B,H@R,r,folds);np.testing.assert_allclose(c,d,atol=1e-8,rtol=1e-10)
            rows.append(dict(n=n,p=p,case=case,pairs=len(a),score_max_diff=float(np.max(np.abs(a[np.isfinite(a)]-b[np.isfinite(b)]))),quotient_fold_max_diff=float(np.max(abs(c-d)))))
    return rows

if __name__=='__main__':
    path=Path(sys.argv[1]);data={}
    for name,fn in [('templates',templates),('numerical',numerical),('identities',identities),('algebra',algebra)]:
        data[name]=fn();path.write_text(json.dumps(data,indent=2,allow_nan=False));print(name,'done',flush=True)
