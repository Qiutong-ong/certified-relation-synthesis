"""Frozen-method controlled stress suite, independent train/validation/test rows."""
import json,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV,KFold
from crs_v05 import AccuracyLawSpace,solve
from crs_next.growthbench import timed,metrics

def run():
    rows=[]
    for seed in range(14001,14009):
        for kind in ('linear','quadratic','mixed'):
            rng=np.random.default_rng(seed); d=12
            x=rng.normal(size=(540,d)); i,j,k,l,m,n=rng.choice(d,6,replace=False)
            beta=rng.normal(size=d)*.18; y=x@beta
            if kind!='linear': y+=1.1*x[:,i]*x[:,j]-.7*x[:,k]*x[:,l]+.45*x[:,m]**2
            if kind=='mixed': y+=.9*np.abs(x[:,n]-.3)+.35*np.sin(2*x[:,i])
            y+=rng.normal(size=len(y))*.25
            # 180 training, 80 validation, 280 final; no history to expose acquisition.
            args=x[:180],y[:180],x[180:260],y[180:260]; T,u=x[260:],y[260:]
            space=AccuracyLawSpace([f'x{i}' for i in range(d)])
            def model(fn):
                m=fn();m.predict(T);return m
            a,at=timed(lambda:model(lambda:space.propose_quotient(*args).model))
            b,bt=timed(lambda:model(lambda:space.propose_growth(*args).model))
            c,ct=timed(lambda:model(lambda:space.propose_accuracy(*args).model))
            e,et=timed(lambda:model(lambda:solve(*args,mode='stable')),n=1)
            def poly():
                model=GridSearchCV(make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),StandardScaler(),Ridge()),{'ridge__alpha':[.001*180,.01*180,.1*180,180]},cv=KFold(4,shuffle=True,random_state=431),scoring='neg_mean_squared_error').fit(*args[:2]);model.predict(T);return model
            f,ft=timed(poly,n=1)
            rows.append(dict(seed=seed,kind=kind,old=metrics(a,T,u),growth=metrics(b,T,u),new=metrics(c,T,u),cold=metrics(e,T,u),poly=metrics(f,T,u),old_seconds=at,growth_seconds=bt,new_seconds=ct,cold_seconds=et,poly_seconds=ft))
            print(seed,kind,*(round(rows[-1][k],4) for k in ['old','growth','new','cold','poly']),flush=True)
    return rows
if __name__=='__main__':
    with threadpool_limits(limits=1): Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,allow_nan=False))
