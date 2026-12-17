"""Source-conditioned residual geometry: transport mean and information separately.
A source-only Cholesky factor represents a posterior reduction of a shared
kernel.  Target CV chooses attenuation of that reduction and the source mean.
This is empirical transfer, not calibrated Bayesian uncertainty or a risk cert.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_triangular, cholesky
from .metricspace import parts, kernel, center
from .invariantspace import splits
from .multirelation import _xy
from .relationatlas import freeze

RADII=(.5,2.)
SHIFTS=(.0001,.001,.01,.1,1.)

@dataclass(frozen=True)
class SourceInformation:
    X:np.ndarray
    mu:np.ndarray
    scale:np.ndarray
    Ymean:np.ndarray
    root:np.ndarray
    coef:np.ndarray
    radius:float
    nonlinear:bool
    def features(self,X):
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]!=len(self.mu) or not np.isfinite(X).all():raise ValueError('source query')
        z=(X-self.mu)/self.scale;P=parts(z,self.X);K=kernel(P,None,(0.,self.radius)) if self.nonlinear else P[0]
        # L^{-1} K(S,x); C(x,x')=K(x,x')-F(x)F(x')^T.
        return z,solve_triangular(self.root,K.T,lower=True,check_finite=False).T,self.Ymean+K@self.coef


def compile_source_information(X,Y,groups,*,radius,nonlinear=True,noise=.1,heterogeneity=1.):
    X,Y=_xy(X,Y);groups=np.asarray(groups)
    if groups.shape!=(len(X),) or not np.isfinite([radius,noise,heterogeneity]).all() or radius<=0 or noise<=0 or heterogeneity<0:raise ValueError('source parameters')
    m=X.mean(0);s=X.std(0);s=np.where(s>1e-8*np.maximum(1.,np.abs(m)),s,1.);x=(X-m)/s;ym=Y.mean(0);P=parts(x,x);K=kernel(P,None,(0.,radius)) if nonlinear else P[0]
    A=K+heterogeneity*K*(groups[:,None]==groups[None,:])+noise*np.eye(len(X));L=cholesky((A+A.T)*.5,lower=True);alpha=solve_triangular(L.T,solve_triangular(L,Y-ym,lower=True),lower=False)
    return SourceInformation(*map(freeze,(x,m,s,ym,L,alpha)),float(radius),bool(nonlinear))


def _raw(z,t,r):return kernel(parts(z,t),None,(0.,r))

@dataclass(frozen=True)
class PosteriorPredictor:
    source:SourceInformation
    state:tuple
    config:tuple
    weight:float
    def predict(self,X):
        z,f,a=self.source.features(X);zt,ft,mean,grand,coef,mu=self.state;rho,l=self.config
        T=_raw(z,zt,self.source.radius)-rho*f@ft.T;P=mu+(T-T.mean(1)[:,None]-mean+grand)@coef;q=a.shape[1]
        return P[:,:q]+self.weight*(a-P[:,q:])


def fit_information_family(sources,X,Y,*,mode='full',seed=431,chronological=False):
    X,Y=_xy(X,Y)
    if mode not in ('cold','prior','full'):raise ValueError('mode')
    stats={};prepared=[]
    for j,src in enumerate(sources):
        z,f,a=src.features(X);K=_raw(z,z,src.radius);D=f@f.T;prepared.append((z,f,a,K,D));R=np.column_stack((Y,a));n,q=Y.shape
        for rho in ((0.,) if mode!='full' else (0.,.5,1.)):
            G=K-rho*D
            for t,h in splits(n,seed=seed,chronological=chronological):
                E,F=center(G[np.ix_(t,t)],G[np.ix_(h,t)]);mu=R[t].mean(0);e,Q=np.linalg.eigh((E+E.T)*.5);e=np.maximum(e,0.);P=F@Q;RHS=Q.T@(R[t]-mu)
                for l in SHIFTS:
                    pred=mu+P@(RHS/(e[:,None]+len(t)*l));r=Y[h]-pred[:,:q];d=a[h]-pred[:,q:];g=(j,rho,l);stats[g]=stats.get(g,0)+np.array([np.sum(r*r),np.sum(r*d),np.sum(d*d)])
    best=None
    for g,(e,c,q) in stats.items():
        w=0. if mode=='cold' else float(np.clip(c/max(q,1e-30),0,1));score=e-2*w*c+w*w*q
        if best is None or score<best[0]:best=(score,g,w)
    _,(j,rho,l),w=best;src=sources[j];z,f,a,K,D=prepared[j];G=K-rho*D;E,_=center(G,G[:0]);R=np.column_stack((Y,a));mu=R.mean(0);coef=np.linalg.solve((E+E.T)*.5+len(X)*l*np.eye(len(X)),R-mu)
    return PosteriorPredictor(src,tuple(map(freeze,(z,f,G.mean(0),float(G.mean()),coef,mu))),(rho,l),w)
