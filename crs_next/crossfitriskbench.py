"""Nominal bounded-gain power tests and conditional real-data thresholds.
The real datasets are finite observational panels: no iid guarantee is asserted.
"""
import sys,json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from .invarianttabularbench import panel
from .crossfitnewbench import panel as new_panel
from crs_v05 import learn_historical_relations,MeanHistory,consensus_basis,source_basis,directional_family,fit_crossfit_policy
from crs_v05.crossfitcertificate import betting_audit,BET_FRACTIONS
from crs_v05.invarianttransfer import audit_transfer


def power():
    rng=np.random.default_rng(3803);rows=[];N=10000;K=9;alpha=.05;ts=np.array(BET_FRACTIONS)[None,:,None]
    for n in (8,16,32,64,128):
        for scenario,prob,amp,shift in [('null',.5,1.,0.),('moderate',.7,1.,0.),('strong',.85,1.,0.),('low_variance',.5,.1,.15)]:
            z=np.where(rng.random((N,n))<prob,amp,-amp)+shift
            h=z.mean(1)>np.sqrt(2*np.log(K/alpha)/n)
            with np.errstate(divide='ignore'):
                loge=logsumexp(np.log(1+ts*z[:,None,:]).sum(2),axis=1)-np.log(len(BET_FRACTIONS))
            b=loge>-np.log(alpha/K)
            rows.append(dict(n=n,scenario=scenario,mean=amp*(2*prob-1)+shift,reps=N,hoeffding=int(h.sum()),betting=int(b.sum())))
    # Joint family test (independent null candidates only; union bound itself
    # does not require independence across candidates).
    for n in (16,32,64,128):
        B=np.zeros(N,bool);H=B.copy()
        for _ in range(K):
            z=np.where(rng.random((N,n))<.5,1.,-1.);H|=z.mean(1)>np.sqrt(2*np.log(K/alpha)/n)
            with np.errstate(divide='ignore'):loge=logsumexp(np.log(1+ts*z[:,None,:]).sum(2),axis=1)-np.log(len(BET_FRACTIONS))
            B|=loge>-np.log(alpha/K)
        rows.append(dict(n=n,scenario='family_null',mean=0.,reps=N,hoeffding=int(H.sum()),betting=int(B.sum())))
    return rows


def real(seed):
    rng=np.random.default_rng(seed);rows=[]
    for name,X,Y,env,target in list(panel())+list(new_panel()):
        if not (name.startswith('digits_') or name.startswith('star98_')):continue
        models=[];probes=[]
        for ids in env:
            ids=rng.permutation(ids);n=min(128,len(ids)*2//3);t,h=ids[:n],ids[n:];models.append(learn_historical_relations(X[t],Y[t],seed=seed));probes.append(X[h][:24])
        hist=MeanHistory(tuple(models));p=np.vstack(probes);A=np.array([m.predict(p) for m in models]);A=A-A.mean(axis=(0,1),keepdims=True);co=consensus_basis(A);sv=source_basis(A.mean(0));ids=rng.permutation(target);family=lambda x,y:directional_family(hist,sv,co,x,y,seed=seed)
        for n in (24,48,96):
            if len(ids)<n+12:continue
            t,h=ids[:n],ids[n:];x,y=X[t],Y[t];nf=n*3//4;b,p=family(x[:nf],y[:nf]);B=np.clip(b.predict(x[nf:]),0,1);P=[np.clip(m.predict(x[nf:]),0,1) for m in p];scope=f'{name}/{seed}/{n}';aud=audit_transfer(y[nf:],B,P,scope=scope,alpha=.05,outcome_range=(0,1));bet=betting_audit(y[nf:],B,P,scope=scope,alpha=.05,outcome_range=(0,1));cf=fit_crossfit_policy(x,y,family,scope=scope,folds=4,seed=seed,alpha=.05,outcome_range=(0,1));v,z=X[h],Y[h]
            from crs_v05.invarianttransfer import apply_audit
            b0=np.clip(b.predict(v),0,1);p0=[np.clip(m.predict(v),0,1) for m in p];preds=[b0,apply_audit(b0,p0,aud),apply_audit(b0,p0,bet),cf.predict(v,scope=scope,baseline=True),cf.predict(v,scope=scope)];scale=max(np.sqrt(np.mean((z-z.mean(0))**2)),1e-12)
            rows.append(dict(name=name,seed=seed,n=n,hoeffding=aud.__dict__,betting=bet.__dict__,fold_accept=sum(m.candidate is not None for m in cf.members),ensemble_enabled=bool(cf.ensemble_enabled),mixture_lower=cf.mixture_lower,ensemble_lower=cf.ensemble_lower,nrmse=[float(np.sqrt(np.mean((q-z)**2))/scale) for q in preds]))
    return rows

if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        (out/'power.json').write_text(json.dumps(power(),indent=2,allow_nan=False));r=[]
        for s in map(int,sys.argv[2:]):r.extend(real(s));(out/'bounded_real.json').write_text(json.dumps(r,indent=2,allow_nan=False));print(s,len(r),flush=True)
