"""SECA.27: compiled observation quotient for partially observed vectors.

A positive definite relation geometry defines a conditional linear projection.
The compiled innovation path is algebraically equivalent to separate solves.
Statistical intervals require independent calibration and exchangeable rows.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_triangular, cho_factor, cho_solve


def _matrix(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('expected finite matrix')
    return x


@dataclass(frozen=True)
class ObservationPath:
    order: np.ndarray
    targets: np.ndarray
    triangle: np.ndarray
    loadings: np.ndarray
    variance: np.ndarray

    def predict(self, observed, budgets=None):
        """Input columns are in acquisition order, not original schema order."""
        x = _matrix(observed)
        m = x.shape[1]
        if m > len(self.order):
            raise ValueError('too many observed columns')
        b = tuple(range(1, m+1)) if budgets is None else tuple(budgets)
        if not b or any(not isinstance(j, (int, np.integer)) or j < 0 or j > m for j in b):
            raise ValueError('invalid budgets')
        # Ignore unused suffix observations after validating the full input.
        m = max(b)
        if m:
            v = solve_triangular(self.triangle[:m,:m], x[:,:m].T, lower=True, check_finite=False).T
        else:
            v = x[:,:0]
        # Each innovation is applied once; sorted checkpoints reuse the
        # preceding prediction. Output layout keeps each checkpoint contiguous.
        out = np.empty((len(b),len(x),len(self.targets)))
        prev=0; value=np.zeros((len(x),len(self.targets)))
        for q in np.argsort(b,kind='stable'):
            j=b[q]
            if j>prev:
                if j==prev+1:
                    value += v[:,prev,None]*self.loadings[None,:,prev]
                else:
                    value += v[:,prev:j] @ self.loadings[:,prev:j].T
            out[q]=value; prev=j
        return out.transpose(1,0,2)

    def ellipsoid_interval(self, observed, radius):
        """Exact-arithmetic conditional bound assuming x^T C^-1 x <= radius^2."""
        x = _matrix(observed); m = x.shape[1]
        if m > len(self.order) or not np.isfinite(radius) or radius < 0:
            raise ValueError('invalid radius or observations')
        v = solve_triangular(self.triangle[:m,:m], x.T, lower=True, check_finite=False).T if m else x
        remaining = radius**2 - np.einsum('ij,ij->i', v, v)
        if not np.isfinite(remaining).all() or np.any(remaining < 0):
            raise ValueError('observations incompatible with ellipsoid')
        center = v @ self.loadings[:,:m].T
        half = np.sqrt(remaining[:,None] * self.variance[m])
        return center-half, center+half

    def calibrate(self, observed, truth, budgets, alpha=.1):
        """Split-conformal simultaneous interval factor for frozen path/budgets."""
        b = tuple(budgets); y = _matrix(truth)
        pred = self.predict(observed,b)
        if y.shape != (len(pred),len(self.targets)) or not 0 < alpha < 1 or not len(y):
            raise ValueError('invalid calibration')
        scale = np.sqrt(self.variance[list(b)])
        if np.any(scale <= 0):
            raise ValueError('degenerate variance')
        score = np.max(np.abs(y[:,None,:]-pred)/scale[None,:,:], axis=(1,2))
        q = int(np.ceil((len(y)+1)*(1-alpha)))
        return float(np.partition(score,q-1)[q-1]) if q <= len(y) else float('inf')


def compile_observations(covariance, targets, budget, *, order=None):
    """Greedy target trace elimination, or compile a supplied acquisition order.

    Every update is a rank-one Schur complement. Gain is the reduction of
    target trace under the supplied geometry, not guaranteed real-world MSE.
    """
    C = _matrix(covariance); p = len(C)
    if C.shape != (p,p) or not np.allclose(C,C.T,rtol=1e-12,atol=1e-14):
        raise ValueError('covariance must be symmetric square')
    if not np.array_equal(C,C.T):
        C = C*.5+C.T*.5
    np.linalg.cholesky(C)  # reject indefinite geometry before compiling
    targets = np.asarray(targets)
    if targets.ndim != 1 or targets.dtype.kind not in 'iu' or not len(targets) or len(np.unique(targets)) != len(targets) or np.any(targets<0) or np.any(targets>=p):
        raise ValueError('invalid targets')
    if not isinstance(budget,(int,np.integer)) or not 0 <= budget <= p-len(targets):
        raise ValueError('invalid budget')
    allowed = np.ones(p,bool); allowed[targets] = False
    if order is not None:
        order = np.asarray(order)
        if order.shape != (budget,) or order.dtype.kind not in 'iu' or len(np.unique(order)) != budget or np.any(order<0) or np.any(order>=p) or not allowed[order].all():
            raise ValueError('invalid acquisition order')
    if order is not None:
        # A known order only needs one factorization of the acquired block.
        # All prefix factors are its leading principal submatrices.
        L=np.linalg.cholesky(C[np.ix_(order,order)]) if budget else np.empty((0,0))
        if budget and np.any(np.diag(L)**2 <= 1e-13*np.diag(C)[order]):
            raise ValueError('numerically unresolved observation direction')
        load=solve_triangular(L,C[np.ix_(order,targets)],lower=True,check_finite=False).T.copy() if budget else np.empty((len(targets),0))
        variance=np.concatenate([np.diag(C)[targets,None],np.diag(C)[targets,None]-np.cumsum(load**2,axis=1)],axis=1).T.copy()
        if np.any(variance<=0) or not np.isfinite(variance).all():
            raise ValueError('numerically unresolved residual variance')
        arrays=(order.copy(),targets.copy(),L,load,variance)
        for a in arrays: a.setflags(write=False)
        return ObservationPath(*arrays)
    # Maintain only the target-to-candidate block of the Schur residual.
    # Full pivot columns still use the original innovation representation.
    V = np.zeros((p,budget)); var = np.empty((budget+1,len(targets)))
    original_diag = np.diag(C).copy(); diag = original_diag.copy()
    var[0] = diag[targets]; selected=[]
    target_mask = ~allowed.copy()
    cross = C[targets,:].copy()
    for i in range(budget):
        cand = np.flatnonzero(allowed)
        # Periodic refresh bounds accumulated subtraction drift. Near ties
        # and near-degenerate directions use the original score computation.
        if i and i % 16 == 0:
            cross = C[targets,:]-V[targets,:i]@V[:,:i].T
        gain = np.sum(cross[:,cand]**2,axis=0)/diag[cand]
        best = int(np.argmax(gain))
        near_tie = (len(cand)>1 and
                    gain[best]-np.partition(gain,-2)[-2] <=
                    1e-10*max(abs(gain[best]),np.finfo(float).tiny))
        if (near_tie or gain[best] <= 1e-12*np.sum(original_diag[targets])
                or np.any(diag[cand] <= 1e-8*original_diag[cand])
                or not np.isfinite(gain).all()):
            exact = C[np.ix_(targets,cand)]-V[targets,:i]@V[cand,:i].T
            gain = np.sum(exact**2,axis=0)/diag[cand]
            if not np.isfinite(gain).all():
                raise ValueError('numerically unresolved acquisition score')
            best = int(np.argmax(gain))
        j = int(cand[best])
        col = C[:,j]-V[:,:i]@V[j,:i]
        pivot = col[j]
        if not np.isfinite(pivot) or pivot <= 1e-13*C[j,j]:
            raise ValueError('numerically unresolved observation direction')
        V[:,i] = col / np.sqrt(pivot)
        selected.append(j); allowed[j] = False
        cross -= V[targets,i,None]*V[None,:,i]
        # Keep the original diagonal reduction and pivot rejection policy.
        diag = original_diag-np.einsum('ij,ij->i',V[:,:i+1],V[:,:i+1])
        if np.any(diag[allowed | target_mask] <= 0) or not np.isfinite(diag).all():
            raise ValueError('numerically unresolved residual variance')
        var[i+1] = diag[targets]
    selected = np.asarray(selected,dtype=int)
    arrays = (selected, targets.copy(), np.tril(V[selected,:]), V[targets,:].copy(), var)
    for a in arrays: a.setflags(write=False)
    return ObservationPath(*arrays)


def reference_weights(C, targets, order, budgets):
    """Strong same-geometry reference: precompute every prefix by Cholesky."""
    result=[]
    for b in budgets:
        s=order[:b]
        result.append(cho_solve(cho_factor(C[np.ix_(s,s)],check_finite=False),C[np.ix_(s,targets)],check_finite=False) if b else np.empty((0,len(targets))))
    return result


def learned_relation_geometry(z, neighbors=8, ridge=.1):
    """Learn local linear relation equations and combine their precisions.

    z must already be standardized using source-only statistics. A ridge
    stabilizer on the precision keeps the geometry positive definite.
    """
    z=_matrix(z); n,p=z.shape
    if n<2 or p<2 or neighbors<1 or ridge<=0 or not np.isfinite(ridge):
        raise ValueError('invalid geometry configuration')
    if not isinstance(neighbors,(int,np.integer)):
        raise ValueError('neighbors must be an integer')
    C=z.T@z/n; R=np.eye(p); residual=np.empty(p)
    if not np.isfinite(C).all():
        raise ValueError('nonfinite relation moment matrix')
    k=min(neighbors,p-1)
    scale=np.sqrt(np.maximum(np.diag(C),1e-12))
    # Bounded blocks: batch the small local systems while avoiding an
    # n-by-p-by-k temporary. Reuse existing Gram moments for residuals;
    # replay sensitive directions in the observation space.
    block=max(1,min(64, 1_000_000//max(p,k*k)))
    eye=ridge*np.eye(k)
    for first in range(0,p,block):
        rows=np.arange(first,min(first+block,p))
        score=np.abs(C[rows])/scale
        score[np.arange(len(rows)),rows]=-1
        idx=np.argsort(-score,axis=1,kind='stable')[:,:k]
        local=C[idx[:,:,None],idx[:,None,:]]
        rhs=C[idx,rows[:,None]]
        w=np.linalg.solve(local+eye,rhs[:,:,None])[...,0]
        R[rows[:,None],idx]=-w
        # E[(z_j-Z_N w)^2] from the already available second moments.
        # Guard cancellation and the residual floor by direct evaluation.
        with np.errstate(over='ignore',invalid='ignore'):
            a=np.diag(C)[rows]
            b=2*np.einsum('bi,bi->b',w,rhs)
            c=np.einsum('bi,bij,bj->b',w,local,w)
            e=a-b+c
            scale_e=np.maximum(1.,np.abs(a)+np.abs(b)+np.abs(c))
        replay=(~np.isfinite(e)|~np.isfinite(scale_e)|
                (e <= 1e-8*scale_e)|(np.abs(e-.05)<=1e-8*scale_e))
        for j in np.flatnonzero(replay):
            e[j]=np.mean((z[:,rows[j]]-z[:,idx[j]]@w[j])**2)
        residual[rows]=np.maximum(e,.05)
    if not np.isfinite(residual).all() or not np.isfinite(R).all():
        raise ValueError('nonfinite learned relation')
    precision=R.T@(R/residual[:,None])+.1*np.eye(p)
    M=cho_solve(cho_factor(precision),np.eye(p)); M=(M+M.T)*.5
    d=np.sqrt(np.diag(M)); M=M/d[:,None]/d[None,:]
    return M
