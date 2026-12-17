"""Causal forecast of the next completed interval's MAE."""
import numpy as np
from .adaptive50 import weights

def candidates(a):
    v=a[-56:]
    x=np.lib.stride_tricks.sliding_window_view(v,8)
    z=x[:,:7]
    mu=z.mean(0)
    s=max(v.std(),1e-12)
    Z=(z-mu)/s
    y=x[:,7]
    ridge=y.mean()+((v[-7:]-mu)/s)@np.linalg.solve(Z.T@Z+10*np.eye(7),Z.T@(y-y.mean()))
    return np.array([v[-1],v[-7],v[-7:].mean(),np.median(v[-28:]),v.mean(),ridge,v[-28::7].mean()])
def next_mae(history):
    v=np.asarray(history,float)
    if v.ndim!=1 or len(v)<40 or not np.isfinite(v).all() or np.min(v)<0:raise ValueError('need 40 completed intervals')
    n=min(len(v)-28,56)
    P=np.stack([candidates(v[:i]) for i in range(len(v)-n,len(v))])
    w=weights(P[:,None,:],v[-n:,None],np.ones(7)/7)
    return max(0.,float(candidates(v)@w)),w

def ridge_family(v):
    forecasts=[]
    for lag in (2,7,14):
        z=np.lib.stride_tricks.sliding_window_view(v[-112:],lag+1)
        x,y=z[:,:lag],z[:,lag]
        mu=x.mean(0)
        s=max(x.std(),1e-12)
        X=(x-mu)/s
        for lam in (1.,10.,50.):
            forecasts.append(y.mean()+((v[-lag:]-mu)/s)@np.linalg.solve(X.T@X+lam*np.eye(lag),X.T@(y-y.mean())))
    return np.r_[candidates(v),forecasts]

def stream(history,first):
    """Each yield is calculated before incorporating history[i]."""
    v=np.asarray(history,float)
    if first<40 or first>len(v):raise ValueError('start')
    bank=[]
    prior=np.r_[np.zeros(5),.25,0.,np.full(9,1/12)]
    for i in range(28,len(v)):
        row=ridge_family(v[:i])
        if i>=first:
            n=min(len(bank),112)
            w=weights(np.asarray(bank[-n:])[:,None,:],v[i-n:i,None],prior)
            yield max(0.,float(row@w)),w,row
        bank.append(row)
