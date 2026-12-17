"""Real spatially held-out image patches and cross-population feature imputation."""
import json,sys,time
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits,load_breast_cancer,load_wine
from sklearn.ensemble import ExtraTreesRegressor
from skimage import data
from threadpoolctl import threadpool_limits
from crs_v05.multirelation import learn_historical_relations,propose_multi_relation
from crs_v05.invariantspace import splits
from statistics import median

METHODS=['crs','target_krr','residual_krr','relation_krr','pooled_krr','target_trees','pooled_trees','source_only','harmonic']

def patch(a,k=12,h=4):
    a=np.asarray(a,float)/255
    if a.ndim==3:a=a@np.array([.2126,.7152,.0722])
    rows,cols=a.shape[0]//k,a.shape[1]//k
    p=a[:rows*k,:cols*k].reshape(rows,k,cols,k).transpose(0,2,1,3).reshape(-1,k*k)
    m=np.zeros((k,k),bool);i=(k-h)//2;m[i:i+h,i:i+h]=True;m=m.ravel();idx=np.arange(len(p));group=(idx//cols>=rows//2)*2+(idx%cols>=cols//2)
    # Harmonic inpainting coefficients for the center block.
    M=np.zeros((h*h,h*h));B=np.zeros((h*h,k*k-h*h));miss=np.flatnonzero(m);obs=np.flatnonzero(~m);mi={j:i for i,j in enumerate(miss)};oi={j:i for i,j in enumerate(obs)}
    for l,j in enumerate(miss):
        M[l,l]=4
        for q in (j-1,j+1,j-k,j+k):
            if q in mi:M[l,mi[q]]=-1
            else:B[l,oi[q]]=1
    return p[:,~m],p[:,m],group,np.linalg.solve(M,B).T

def panel():
    for src,tgt in [('astronaut','camera'),('coffee','chelsea'),('rocket','coins'),('camera','moon'),('brick','grass'),('grass','gravel')]:
        sx,sy,_,_=patch(getattr(data,src)());x,y,g,H=patch(getattr(data,tgt)());yield f'{src}_to_{tgt}',sx,sy,x,y,g,H
    d=load_digits();a=d.data/16.;m=np.zeros((8,8),bool);m[2:6,2:6]=True;m=m.ravel();src=d.target<5;tgt=~src
    yield 'digits_0to4_to_5to9',a[src][:,~m],a[src][:,m],a[tgt][:,~m],a[tgt][:,m],None,None
    d=load_breast_cancer();a=d.data; # measure 4 held-out variables; normalize units with historical source only
    for c in (0,1):
        src=d.target==c;tgt=~src;mu=a[src].mean(0);s=np.maximum(a[src].std(0),1e-12);z=(a-mu)/s
        yield f'wdbc_{c}_to_{1-c}',z[src,:26],z[src,26:],z[tgt,:26],z[tgt,26:],None,None

def trees(X,Y,T,seed):
    err=[]
    for leaf in (1,4):
        score=0
        for tr,va in splits(len(X),seed=seed):
            model=ExtraTreesRegressor(n_estimators=32,min_samples_leaf=leaf,max_features=1.,random_state=seed,n_jobs=1).fit(X[tr],Y[tr]);score+=np.sum((model.predict(X[va])-Y[va])**2)
        err.append(score)
    return ExtraTreesRegressor(n_estimators=32,min_samples_leaf=(1,4)[int(np.argmin(err))],max_features=1.,random_state=seed,n_jobs=1).fit(X,Y).predict(T)

def pooled_krr(S,Z,X,Y,T,seed):
    # Tune pooled model exclusively on held-out target training labels, with fixed source available in every fold.
    from crs_v05.multirelation import _candidates,SHIFTS,standard
    from crs_v05.metricspace import kernel,parts,center
    score={}
    for tr,va in splits(len(X),seed=seed):
        u=np.vstack((S,X[tr]));v=np.vstack((Z,Y[tr]));a=np.empty((len(u),0));b=np.empty((len(va),0))
        for g,p,_,_ in _candidates(u,a,v,X[va],b,masses=(0.,),prior=False):score[g]=score.get(g,0)+np.sum((p-Y[va])**2)
    _,r,l=min(score,key=score.get);u=np.vstack((S,X));v=np.vstack((Z,Y));x,t,_,_=standard(u,T);K=kernel(parts(x,x),None,(0.,r));G=kernel(parts(t,x),None,(0.,r));E,F=center(K,G);m=v.mean(0);return m+F@np.linalg.solve((E+E.T)*.5+len(u)*l*np.eye(len(u)),v-m)

def stream(name,S,Z,X,Y,g,H,seed):
    rng=np.random.default_rng(seed);ix=rng.permutation(len(S))[:256];S,Z=S[ix],Z[ix];start=time.perf_counter();hist=learn_historical_relations(S,Z,seed=seed);prep=time.perf_counter()-start
    if g is not None:
        test=np.flatnonzero(g==seed%4);train=rng.permutation(np.flatnonzero(g!=seed%4))
    else:
        train,test=np.array_split(rng.permutation(len(X)),[len(X)//2])
    rows=[]
    for n in (32,128):
        if len(train)<n or len(test)<8:continue
        t=train[:n];x,y,v,z=X[t],Y[t],X[test],Y[test]
        fns=[lambda mode=m:propose_multi_relation(hist,x,y,mode=mode,seed=seed).predict(v) for m in ('adaptive','cold','residual','relation')]
        fns.extend([lambda:pooled_krr(S,Z,x,y,v,seed),lambda:trees(x,y,v,seed),lambda:trees(np.vstack((S,x)),np.vstack((Z,y)),v,seed),lambda:hist.predict(v)])
        if H is not None:fns.append(lambda:v@H)
        times=[[] for _ in fns];pred=[None]*len(fns)
        for rep in range(2):
            for j in rng.permutation(len(fns)):
                start=time.perf_counter();pred[j]=fns[j]();times[j].append(time.perf_counter()-start)
        model=propose_multi_relation(hist,x,y,seed=seed);scale=np.sqrt(np.mean((z-z.mean(0))**2));err=[float(np.sqrt(np.mean((p-z)**2))/max(scale,1e-12)) for p in pred]
        assert all(np.isfinite(p).all() for p in pred)
        rows.append(dict(name=name,seed=seed,n=n,test=len(test),outputs=y.shape[1],source=len(S),prep=prep,methods=METHODS[:len(fns)],nrmse=err,seconds=[median(a) for a in times],config=model.config,weight=model.weight))
    return rows

if __name__=='__main__':
    p=Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True);out=json.loads(p.read_text()) if p.exists() else [];done={(o['name'],o['seed']) for o in out}
    with threadpool_limits(limits=1):
        for name,S,Z,X,Y,g,H in panel():
            for seed in map(int,sys.argv[2:]):
                if (name,seed) in done:continue
                rows=stream(name,S,Z,X,Y,g,H,seed);out.extend(rows);p.write_text(json.dumps(out,indent=2,allow_nan=False));print(name,seed,[(r['n'],[round(v,4) for v in r['nrmse']]) for r in rows],flush=True)
