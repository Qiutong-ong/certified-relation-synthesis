"""Independent epigraph optimizer and residual-bound stress panel."""
import json, sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from crs_v05.relationgeometry import placed_functional, fuse_tangent_bounds
from crs_v05.compactjoint import RAW

def check():
    rng=np.random.default_rng(20261216); rows=[]
    for k in (4,12,20):
        for case in range(20):
            d=[rng.normal(size=(16,k)) for _ in range(4)]
            if case%3==0:d=[np.repeat(a[:,:1],k,axis=1)+.001*a for a in d]
            if case%3==1:r=[a@np.ones(k)/k+.1*rng.normal(size=len(a)) for a in d]
            else:r=[rng.normal(size=len(a)) for a in d]
            P=[np.column_stack([np.zeros((len(a),len(RAW))),a]) for a in d]
            c=np.asarray([a.T@y for a,y in zip(d,r)]);Q=np.asarray([a.T@a for a in d]);energy=sum(y@y for y in r);gamma=4*energy/sum(map(len,r))
            def values(w):
                gain=2*c@w-(Q@w)@w;v=gain.sum()-gamma*w.sum()**2
                return np.r_[v,v+.5*gain]
            def jac(w):
                g=2*(c-Q@w);v=g.sum(0)-2*gamma*w.sum()
                return np.vstack([v,v+.5*g])
            def constraints(z):return np.r_[1-z[:-1].sum(),values(z[:-1])-z[-1]]
            def cj(z):return np.vstack([np.r_[-np.ones(k),0],np.column_stack([jac(z[:-1]),-np.ones(len(r)+1)])])
            ref=minimize(lambda z:-z[-1],np.zeros(k+1),jac=lambda z:np.r_[np.zeros(k),-1.],bounds=[(0,1)]*k+[(None,None)],constraints=[dict(type='ineq',fun=constraints,jac=cj)],method='SLSQP',options={'ftol':1e-10,'maxiter':500})
            t=time.perf_counter();w,v,gap,it=placed_functional(r,P,0,steps=12,tolerance=1e-3);dt=time.perf_counter()-t
            t=time.perf_counter();wf,vf,gf,itf=placed_functional(r,P,0,steps=12,tolerance=0.);df=time.perf_counter()-t
            f=values(w);g=jac(w);T=np.column_stack([f-g@w,f[:,None]+g-(g@w)[:,None]]);fused,mix=fuse_tangent_bounds(T); rr=float(values(ref.x[:-1]).min());rows.append(dict(k=k,case=case,ref_success=bool(ref.success),ref_feas=float(min(constraints(ref.x))),ref=rr,value=v,gap=gap,fused_gap=max(0.,min(v+gap,fused)-v),fused_violation=max(0.,rr-min(v+gap,fused)),energy=float(energy),iterations=it,full_iterations=itf,full_value=vf,full_gap=gf,seconds=dt,full_seconds=df,upper_violation=max(0.,rr-v-gap),direct_diff=abs(v-float(values(w).min())),feasible=bool(np.min(w)>=-1e-12 and w.sum()<=1+1e-12)))
    return rows
if __name__=='__main__':
    rows=check();Path(sys.argv[1]).write_text(json.dumps(rows,indent=2));print('cases',len(rows),'ref success',sum(q['ref_success'] for q in rows),'max upper violation',max(q['upper_violation'] for q in rows),'max direct diff',max(q['direct_diff'] for q in rows),'iteration sums',sum(q['iterations'] for q in rows),sum(q['full_iterations'] for q in rows),'gap <= tol',sum(q['gap']<=.001*q['energy']+1e-10 for q in rows),'feasible',sum(q['feasible'] for q in rows))
