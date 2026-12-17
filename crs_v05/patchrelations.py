"""Contrast-equivariant nonlinear relation dictionary for fixed missing patches.
Historical residuals are represented in normalized coordinates and expanded
under the dihedral group of the square.  Target labels select a bounded
correction to a common biharmonic reference; no statistical guarantee implied.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import cdist
from .referencegeometry import compile_biharmonic,simplex_fit
from .relationatlas import freeze


def _perms(k,h):
    m=np.zeros((k,k),bool);i=(k-h)//2;m[i:i+h,i:i+h]=True
    if (k-h)%2:raise ValueError('centered square required')
    a=np.arange(k*k).reshape(k,k);obs=np.full(k*k,-1);out=obs.copy();obs[~m.ravel()]=np.arange((~m).sum());out[m.ravel()]=np.arange(m.sum());perms=[]
    for flip in (False,True):
        for rot in range(4):
            b=np.rot90(np.fliplr(a) if flip else a,rot).ravel();perms.append((obs[b[~m.ravel()]],out[b[m.ravel()]]))
    return m,perms


def _normal(X,floor=.025):
    m=X.mean(1,keepdims=True);s=np.maximum(X.std(1,keepdims=True),floor);return (X-m)/s,s


def _ridge(X,Y,lam):
    m=X.mean(0);v=Y.mean(0);z=X-m;c=np.linalg.solve(z.T@z+lam*np.eye(X.shape[1]),z.T@(Y-v));return c,v-m@c


def _neighbors(X,A,B,k):
    # Distance normalized by coordinate count.  Softmax bandwidth follows the
    # nearest-neighbor distance rather than a fixed global scale.
    out=[]
    for start in range(0,len(X),256):
        d=cdist(X[start:start+256],A,'sqeuclidean')/A.shape[1];ix=np.argpartition(d,k-1,axis=1)[:,:k];dd=np.take_along_axis(d,ix,axis=1);w=np.exp(-(dd-dd.min(1,keepdims=True))/np.maximum(np.median(dd,axis=1,keepdims=True),1e-8));out.append(np.einsum('ij,ijq->iq',w,B[ix])/w.sum(1,keepdims=True))
    return np.vstack(out)

@dataclass(frozen=True)
class PatchRelations:
    H:np.ndarray
    A:np.ndarray
    B:np.ndarray
    affine:tuple
    k:int
    def corrections(self,X):
        z,s=_normal(X);c,d=self.affine;return (z@c+d)*s,_neighbors(z,self.A,self.B,self.k)*s
    def physical(self,X):return np.clip(X@self.H,X.min(1)[:,None],X.max(1)[:,None])
    def candidates(self,X):
        p=X@self.H;a,b=self.corrections(X);lo=X.min(1)[:,None];hi=X.max(1)[:,None];return np.clip(p,lo,hi),np.clip(p+a,lo,hi),np.clip(p+b,lo,hi)


def learn_patch_relations(X,Y,groups,*,k=12,h=4,seed=431):
    X,Y=np.asarray(X,float),np.asarray(Y,float);m,perms=_perms(k,h);H=compile_biharmonic(m);groups=np.asarray(groups)
    if X.ndim!=2 or X.shape[1]!=H.shape[0] or Y.shape!=(len(X),H.shape[1]) or groups.shape!=(len(X),) or not np.isfinite(X).all() or not np.isfinite(Y).all():raise ValueError('patch schema')
    z,s=_normal(X);r=(Y-X@H)/s
    def aug(ids):return np.vstack([z[ids][:,a] for a,b in perms]),np.vstack([r[ids][:,b] for a,b in perms])
    # Source-only leave-one-image-out selection.  Affine and nonlinear maps
    # receive exactly the same source rows and group transformations.
    lams=(.1,1.,10.,100.);ks=(4,12,32,64);e=np.zeros(len(lams));f=np.zeros(len(ks))
    for g in np.unique(groups):
        t=np.flatnonzero(groups!=g);v=np.flatnonzero(groups==g)
        if len(t)<8:raise ValueError('source group too small')
        a,b=aug(t)
        for j,l in enumerate(lams):
            c,d=_ridge(a,b,l);e[j]+=np.sum(((z[v]@c+d-r[v])*s[v])**2)
        for j,n in enumerate(ks):f[j]+=np.sum(((_neighbors(z[v],a,b,min(n,len(a)))-r[v])*s[v])**2)
    a,b=aug(np.arange(len(X)));c,d=_ridge(a,b,lams[np.argmin(e)]);return PatchRelations(*map(freeze,(H,a,b)),(freeze(c),freeze(d)),min(ks[np.argmin(f)],len(a)))


def patch_weights(base,candidates,y):
    base,y=np.asarray(base,float),np.asarray(y,float);D=np.stack([np.asarray(v)-base for v in candidates],axis=-1).reshape(base.size,-1);r=(y-base).ravel();return simplex_fit(D.T@r,D.T@D)

@dataclass(frozen=True)
class PatchBasis:
    H:np.ndarray
    centers:np.ndarray
    radius:float
    affine:tuple
    nonlinear:tuple
    def _features(self,z):return np.column_stack((z,np.exp(-cdist(z,self.centers,'sqeuclidean')/(z.shape[1]*self.radius))))
    def candidates(self,X):
        z,s=_normal(X);a,b=self.affine;c,d=self.nonlinear;p=X@self.H;lo=X.min(1)[:,None];hi=X.max(1)[:,None];out=(p,p+(z@a+b)*s,p+(self._features(z)@c+d)*s)
        return tuple(np.clip(v,lo,hi) for v in out)


def learn_patch_basis(X,Y,groups,*,k=12,h=4,seed=431):
    """Source-trained nonlinear basis of normalized patch residuals.
    Centers are complete D4 orbits, preserving the symmetry of the affine+RBF
    feature space. All model and hyperparameter learning uses source rows only.
    """
    X,Y=np.asarray(X,float),np.asarray(Y,float);m,perms=_perms(k,h);H=compile_biharmonic(m);groups=np.asarray(groups)
    if X.ndim!=2 or X.shape[1]!=H.shape[0] or Y.shape!=(len(X),H.shape[1]) or groups.shape!=(len(X),) or not np.isfinite(X).all() or not np.isfinite(Y).all() or len(np.unique(groups))<2:raise ValueError('patch schema')
    z,s=_normal(X);r=(Y-X@H)/s;rng=np.random.default_rng(seed)
    def aug(ids):return np.vstack([z[ids][:,a] for a,b in perms]),np.vstack([r[ids][:,b] for a,b in perms])
    def centers(ids):
        ix=rng.choice(ids,min(24,len(ids)),replace=False);return np.vstack([z[ix][:,a] for a,b in perms])
    def feat(x,c,rad):return np.column_stack((x,np.exp(-cdist(x,c,'sqeuclidean')/(x.shape[1]*rad))))
    lams=(.1,1.,10.,100.);rads=(.1,.5,2.);ea=np.zeros(len(lams));en=np.zeros((len(rads),len(lams)))
    def path(a,b,v):
        m=a.mean(0);mu=b.mean(0);A=a-m;G=A.T@A;e,Q=np.linalg.eigh((G+G.T)*.5);e=np.maximum(e,0.);rhs=Q.T@(A.T@(b-mu));q=(v-m)@Q
        return [mu+q@(rhs/(e[:,None]+l)) for l in lams]
    for g in np.unique(groups):
        t=np.flatnonzero(groups!=g);v=np.flatnonzero(groups==g);a,b=aug(t);c=centers(t)
        for j,p in enumerate(path(a,b,z[v])):ea[j]+=np.sum(((p-r[v])*s[v])**2)
        for i,rad in enumerate(rads):
            for j,p in enumerate(path(feat(a,c,rad),b,feat(z[v],c,rad))):en[i,j]+=np.sum(((p-r[v])*s[v])**2)
    t=np.arange(len(z));a,b=aug(t);c=centers(t);i,j=np.unravel_index(np.argmin(en),en.shape);rad=rads[i];la=lams[np.argmin(ea)];ln=lams[j];ac,ad=_ridge(a,b,la);nc,nd=_ridge(feat(a,c,rad),b,ln)
    return PatchBasis(freeze(H),freeze(c),rad,(freeze(ac),freeze(ad)),(freeze(nc),freeze(nd)))
