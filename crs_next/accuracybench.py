"""Independent task streams; external final labels never participate in selection."""
import json,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from crs_next.growthbench import datasets,metrics,timed
from crs_v05 import AccuracyLawSpace,solve


def streams(seeds):
    rows=[]
    for name,x,ys in datasets():
        for seed in seeds:
            ids=np.array_split(np.random.default_rng(seed).permutation(len(x)),6); a,b,c,e,f,g=ids
            space=AccuracyLawSpace([f'x{i}' for i in range(x.shape[1])]); st=time.perf_counter()
            prop=space.propose_growth(x[a],ys[0][a],x[b],ys[0][b]); admitted=False
            if prop.candidate is not None: admitted=space.confirm_growth(prop.candidate,x[c],ys[1][c],x[e],ys[1][e]).accepted
            if not admitted:
                base=space.propose_quotient(x[c],ys[1][c],x[e],ys[1][e]).model; space.remember(base,x[e],ys[1][e],max_error=1.)
            initial=time.perf_counter()-st
            ft,fv=np.split(f,[int(.75*len(f))]); args=x[ft],ys[2][ft],x[fv],ys[2][fv]; T,u=x[g],ys[2][g]
            def evaluate(fn):
                m=fn(); m.predict(T);return m
            old,ot=timed(lambda:evaluate(lambda:space.propose_quotient(*args).model),n=3)
            growth,gt=timed(lambda:evaluate(lambda:space.propose_growth(*args).model),n=3)
            def new():
                result=space.propose_accuracy(*args);result.model.predict(T);return result
            res,nt=timed(new,n=3)
            cold,ct=timed(lambda:evaluate(lambda:solve(*args,mode='stable')),n=1)
            # Tune all polynomial ridge penalties using only target training CV.
            from sklearn.model_selection import KFold, GridSearchCV
            def poly():
                m=GridSearchCV(make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),StandardScaler(),Ridge()),{'ridge__alpha':[.001*len(ft),.01*len(ft),.1*len(ft),len(ft)]},cv=KFold(4,shuffle=True,random_state=431),scoring='neg_mean_squared_error').fit(x[ft],ys[2][ft]);m.predict(T);return m
            pm,pt=timed(poly,n=1)
            row=dict(name=name,seed=seed,n_train=len(ft),admitted=admitted,initial_seconds=initial,route=res.route,config=res.config,old=metrics(old,T,u),growth=metrics(growth,T,u),growth_seconds=gt,new=metrics(res.model,T,u),cold=metrics(cold,T,u),poly=metrics(pm,T,u),old_seconds=ot,new_seconds=nt,cold_seconds=ct,poly_seconds=pt)
            rows.append(row); print(name,seed,res.config,round(row['old'],4),round(row['new'],4),round(row['cold'],4),round(row['poly'],4),flush=True)
    return rows

if __name__=='__main__':
    with threadpool_limits(limits=1):
        seeds=tuple(map(int,sys.argv[2:])) or (7711,7712,7713)
        Path(sys.argv[1]).write_text(json.dumps(streams(seeds),indent=2,allow_nan=False))
