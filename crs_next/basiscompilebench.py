"""Real-data source polynomial banks: cross-environment target holdout.
Compare sparse compiled execution against already-compiled full basis, not only
sequential source prediction. No target test values used to pick tolerances.
"""
import json,sys,time
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from crs_v05.basiscompile import BasisBank,features
from .invarianttabularbench import panel
from .crossfitnewbench import panel as new_panel
from .affinecompilebench import timepair


def ridge(x,y,lam):
    m=x.mean(0);b=y.mean(0);z=x-m
    if x.shape[1]>len(x):c=z.T@solve(z@z.T+lam*np.eye(len(z)),y-b,assume_a='pos')
    else:c=solve(z.T@z+lam*np.eye(z.shape[1]),z.T@(y-b),assume_a='pos')
    return c,b-m@c


def source_bank(X,Y,env,scope,rng,k):
    p,q=X.shape[1],Y.shape[1];ports=(tuple(f'x{i}' for i in range(p)),tuple(f'y{i}' for i in range(q)));bank=BasisBank(scope=scope,ports=ports,max_degree=3)
    linear=[(i,) for i in range(p)];quadratic=[(i,j) for i in range(p) for j in range(i,p)];cubic=[(i,i,i) for i in range(p)]
    terms=linear+quadratic+cubic;models=[];linear_models=[];fit_time=0.;update_time=0.
    for j in range(k):
        ids=env[j%len(env)];ids=rng.choice(ids,min(len(ids),64),replace=False);x=X[ids];y=Y[ids];t=time.perf_counter()
        # Random candidate subspace, then supervised feature ranking only on source fit rows.
        cand=rng.choice(len(quadratic)+len(cubic),min(128,len(quadratic)+len(cubic)),replace=False)+p
        a,b=ridge(x,y,1.);r=y-(x@a+b);T=features(x,[terms[i] for i in cand]);Z=T-T.mean(0);score=np.linalg.norm(Z.T@r,axis=1)/np.maximum(np.linalg.norm(Z,axis=0),1e-12)
        sel=np.sort(cand[np.argsort(score)[-min(32,len(cand)):]]);tt=tuple([()]+linear+[terms[i] for i in sel]);v=features(x,tt[1:]);c,d=ridge(v,y,1.);C=np.vstack((d,c));w=float(rng.uniform(.5,1.5));fit_time+=time.perf_counter()-t
        t=time.perf_counter();bank.append(tt,C,source_id=str(j),scope=scope,ports=ports,weight=w);update_time+=time.perf_counter()-t;models.append((tt,C,w));linear_models.append((a,b,w))
    return bank,models,linear_models,fit_time,update_time


def sequential(models,X):
    return sum(w*(features(X,t)@c) for t,c,w in models)/sum(w for _,_,w in models)


def hybrid(s,full,X,scope):
    return s.predict_with_fallback(X,scope=scope,full=full)


def rmse(p,y):return float(np.sqrt(np.mean((p-y)**2))/max(np.sqrt(np.mean((y-y.mean(0))**2)),1e-12))


def transfer(X,Y,T,C,H,ref):
    # Target ridge residual correction; freeze candidates before independent audit.
    a,b=ridge(X[T],Y[T],1.);d,e=ridge(X[T],ref(X[T]),1.)
    def base(x):return x@a+b
    def diff(x):return ref(x)-(x@d+e)
    r=Y[C]-base(X[C]);v=diff(X[C]);q=float(np.sum(v*v));w=float(np.clip(np.sum(r*v)/q,0,1)) if q>0 else 0.
    # predeclared scale family; empirical-only audit, not statistical certification.
    # choose weights on fit instead? audit data used to tune w, not independent certification.
    return base(X[H]),base(X[H])+w*diff(X[H]),w


def run(path,seed):
    rng=np.random.default_rng(seed);out=[]
    for name,X,Y,env,target in list(panel())+list(new_panel()):
        src=np.concatenate(env);m=X[src].mean(0);scale=np.max(np.abs(X[src]-m),axis=0);scale=np.where(scale>1e-8,scale,1.);X=(X-m)/scale
        ym=Y[src].mean(0);ys=Y[src].std(0);ys=np.where(ys>1e-8,ys,1.);Y=(Y-ym)/ys
        ids=rng.permutation(target);n=min(48,len(ids)-12)
        if n<16:continue
        T,C,H=ids[:n*3//4],ids[n*3//4:n],ids[n:];v=X[H];z=Y[H];scope=name;radius=np.full(X.shape[1],1.5)
        k=64 if name in ('digits_0','wdbc_0','randhie_0') else 24
        bank,models,lin,fit,update=source_bank(X,Y,env,scope,rng,k);t=time.perf_counter();full=bank.snapshot();snap=time.perf_counter()-t
        ts,ps=timepair(lambda:sequential(models,v),lambda:full.predict(v,scope=scope),rng,9);np.testing.assert_allclose(*ps,rtol=1e-11,atol=1e-11)
        # common-domain test using source-derived normalization, never test-derived radius
        good=np.all(np.abs(v)<=radius,axis=1);p=ps[1];lp=sum(w*(v@a+b) for a,b,w in lin)/sum(w for _,_,w in lin)
        base,trans,w=transfer(X,Y,T,C,H,lambda x:full.predict(x,scope=scope))
        aa=sum(w0*a for a,b,w0 in lin)/sum(w0 for _,_,w0 in lin);bb=sum(w0*b for a,b,w0 in lin)/sum(w0 for _,_,w0 in lin)
        _,affine_trans,wa=transfer(X,Y,T,C,H,lambda x:x@aa+bb)
        rec=dict(name=name,seed=seed,k=k,n=len(v),nlabels=n,terms=len(full.terms),source_fit=fit,bank_update=update,snapshot=snap,seq_seconds=ts[0],full_seconds=ts[1],full_maxdiff=float(np.max(np.abs(ps[0]-p))),rmse=[rmse(lp,z),rmse(p,z),rmse(base,z),rmse(trans,z),rmse(affine_trans,z)],weight=w,affine_weight=wa,in_domain=int(good.sum()),compression=[])
        for tol in (.01,.05,.1,.25):
            t=time.perf_counter();s=bank.snapshot(radius=radius,tolerance=tol);ct=time.perf_counter()-t;raw=bank.snapshot(radius=radius,tolerance=tol,center=False)
            times,pp=timepair(lambda:full.predict(v,scope=scope),lambda:hybrid(s,full,v,scope),rng,9);r=pp[1];bound=0.
            if good.any():
                u,e=s.predict_checked(v[good],scope=scope);bound=float(e.max());assert np.all(np.abs(u-p[good])<=e+1e-12)
            b2,trans2,w2=transfer(X,Y,T,C,H,lambda x:hybrid(s,full,x,scope))
            rec['compression'].append(dict(tolerance=tol,terms=len(s.terms),uncentered_terms=len(raw.terms),snapshot=ct,seconds=times,rmse=rmse(r,z),transfer_rmse=rmse(trans2,z),transfer_weight=w2,maxdiff=float(np.max(np.abs(r-p))),bound=bound,real_certificate=s.coefficient_obligation().bound))
        out.append(rec);Path(path).write_text(json.dumps(out,indent=2,allow_nan=False));print(name,k,len(full.terms),[a['terms'] for a in rec['compression']],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(sys.argv[1],int(sys.argv[2]))
