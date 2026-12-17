"""SECA.10: rank quotient of a historical law library.

The ridge penalty is transported through the quotient, preserving the effect
of multiple (even linearly dependent) source laws. This is an empirical
floating-point solver, not a formal numerical certificate.
"""
import numpy as np
from .lawspace import LawSpace, LawResult
from .residualspace import _CoefficientProgram
from .continual import _key, _fit
from .innovation import PENALTIES
from .synth import Search, Model


def _factor(C):
    if C.shape[1]<2: return None
    U,s,V=np.linalg.svd(C,full_matrices=False)
    if not len(s) or s[0]==0.: return None
    rank=int(np.sum(s>np.finfo(float).eps*max(C.shape)*s[0]*4))
    if not 0<rank<C.shape[1]: return None
    Q=U[:,:rank]; R=s[:rank,None]*V[:rank]
    # Reject an approximate compression outside a strict backward-error band.
    if np.max(np.abs(C-Q@R))>32*np.finfo(float).eps*max(1.,np.max(np.abs(C)))*max(C.shape): return None
    return Q,R


def _moments(B,H,y,folds):
    Z=np.column_stack((B,H)); mu=Z.mean(0); sd=np.maximum(Z.std(0),1e-12)
    ym=y.mean(); P=np.column_stack(((Z-mu)/sd,y-ym))
    return [(len(h),P[h].sum(0),P[h].T@P[h]) for h in folds],mu,sd,ym


def _solve_moment(n,st,gt,d,R,global_sd,penalties):
    """Return coefficients in globally scaled B,H coordinates and fit mean.

    R maps compact H into original law columns in raw coordinates. The
    fold-standardized coefficient covariance is T T^T. Its square root
    transports the original unit ridge metric to the quotient exactly.
    """
    mu=st/n; C=gt-n*np.outer(mu,mu); k=len(mu)-1
    scale=np.maximum(np.sqrt(np.maximum(np.diag(C)[:k],0.)/n),1e-12/global_sd)
    G=C[:k,:k]/scale[:,None]/scale[None,:]; f=C[:k,k]/scale
    M=R*(global_sd[d:]*scale[d:])[:,None]
    var=np.sum(M*(G[d:,d:]@M),axis=0)/n
    T=M/np.maximum(np.sqrt(np.maximum(var,0.)),1e-12)[None,:]
    F=np.linalg.cholesky(T@T.T)
    cross=G[:d,d:]@F
    sol=np.linalg.solve(G[:d,:d]+.01*n*np.eye(d),np.column_stack((f[:d],cross)))
    w=sol[:,0]; h=sol[:,1:]
    S=F.T@G[d:,d:]@F-cross.T@h
    eig,U=np.linalg.eigh((S+S.T)*.5)
    t=U.T@(F.T@f[d:]-cross.T@w)
    a=U@(t[:,None]/(np.maximum(eig,0.)[:,None]+n*np.asarray(penalties)[None,:]))
    coef=np.vstack((w[:,None]-h@a,F@a))/scale[:,None]
    return coef,mu


def _quotient_cv(B,H,R,y,folds):
    blocks,_,sd,_=_moments(B,H,y,folds); losses=[]
    for i,(nh,sh,gh) in enumerate(blocks):
        others=[b for j,b in enumerate(blocks) if j!=i]
        n=sum(b[0] for b in others); st=sum(b[1] for b in others); gt=sum(b[2] for b in others)
        coef,mu=_solve_moment(n,st,gt,B.shape[1],R,sd,PENALTIES)
        M=gh-np.outer(sh,mu)-np.outer(mu,sh)+nh*np.outer(mu,mu)
        v=np.vstack((coef,-np.ones((1,len(PENALTIES)))))
        losses.append(np.einsum('ij,ij->j',v,M@v))
    return np.asarray(losses)


def _quotient_fit(B,H,R,y,BV,HV,penalty):
    blocks,mu,sd,ym=_moments(B,H,y,[np.arange(len(y))])
    coef,center=_solve_moment(*blocks[0],B.shape[1],R,sd,(penalty,))
    w=coef[:,0]/sd; bias=float(ym+center[-1]-(mu+sd*center[:-1])@w)
    p=np.column_stack((BV,HV))@w+bias
    return p,w[:B.shape[1]],w[B.shape[1]:],bias


class QuotientLawSpace(LawSpace):
    """Preserve the SECA.9 objective while collapsing redundant law directions."""
    def _compiled(self):
        if getattr(self,'_compiled_source',None) is not self._program:
            self._coefficient_program=_CoefficientProgram(self,compile_dag=False)
            self._factorization=_factor(self._coefficient_program.C)
            if self._factorization is not None: self._coefficient_program.compile()
            self._compiled_source=self._program
        return self._coefficient_program

    def prepare(self):
        """Optional eager compilation after a batch of source admissions.

        Otherwise the next query pays this cost. No redundant DAG is built
        for a full-rank library, and obsolete states are never recompiled.
        """
        self._compiled()
        return self._factorization[0].shape[1] if self._factorization is not None else len(self.laws)

    def propose_quotient(self,X,y,V,v,*,seed=431):
        program=self._compiled()
        # Full-rank libraries cannot benefit from quotienting. Retain the
        # original implementation (including its numerical decisions).
        if self._factorization is None:
            return self.propose_law(X,y,V,v,seed=seed)
        s=Search(X,y,V,v); X=s.X[:s.n]; V=s.X[s.n:]; y=s.y; v=s.v
        if s.d!=len(self.columns): raise ValueError('schema')
        A,L,C,nodes=program.evaluate(s.X,s.n)
        # Use cached factorization when all terms and laws remain valid.
        fac=self._factorization if C.shape==program.C.shape else _factor(C)
        folds=np.array_split(np.random.default_rng(seed).permutation(s.n),3)
        compact=False; rank=L.shape[1]
        if fac is not None:
            Q,R=fac; H=A@Q; rank=Q.shape[1]
            try:
                # Guard observed-law reconstruction relative to each fit
                # fold scale, so nearly constant/cancelling directions do
                # not silently amplify rank-truncation roundoff.
                error=np.max(np.abs(H@R-L),axis=0)
                for hold in folds:
                    tr=np.ones(s.n,bool); tr[hold]=False
                    sd=L[:s.n][tr].std(0)
                    if np.any(sd<=1e-12) or np.any(error>1e-10*sd):
                        raise ArithmeticError('unstable quotient')
                loss=_quotient_cv(X,H[:s.n],R,y,folds)
                energy=float(np.sum((y-y.mean())**2))
                if not np.isfinite(loss).all() or np.min(loss)<=1e-12*max(energy,1e-30): raise ArithmeticError('cancellation')
                gain=loss[:,[0]]-loss; merit=gain.sum(0)+np.minimum(0,gain.min(0))
                merit[(gain>0).sum(0)<2]=-np.inf; merit[0]=0.
                j=int(np.argmax(merit)); j=j if merit[j]>.002*energy else 0
                compact=True
                if j:
                    p,w,a,b=_quotient_fit(X,H[:s.n],R,y,V,H[s.n:],PENALTIES[j]); c=Q@a
            except (np.linalg.LinAlgError,ArithmeticError,FloatingPointError):
                return self.propose_law(X,y,V,v,seed=seed)
        if not compact:
            return self.propose_law(X,y,V,v,seed=seed)
        if j:
            merged={_key(i):[i,float(w[i])] for i in range(s.d)}
            for n,z in zip(nodes,c):
                if z==0.: continue
                key=_key(n)
                if key not in merged: merged[key]=[n,0.]
                merged[key][1]+=float(z)
            terms=list(merged.values()); m=Model([n for n,_ in terms],np.asarray([c for _,c in terms]),float(b),np.inf)
            pred=m.predict(V)
            if not np.isfinite(pred).all() or not np.allclose(pred,p,rtol=1e-9,atol=1e-9*s.scale):
                # Replay the uncompressed legacy solver if floating arithmetic
                # cannot safely reproduce the intended compact prediction.
                return self.propose_law(X,y,V,v,seed=seed)
        else: m=_fit(list(range(s.d)),X,y); pred=m.predict(V)
        m.validation=float(np.linalg.norm(pred-v)/np.sqrt(len(v))/s.scale) if np.isfinite(pred).all() else np.inf
        return LawResult(m,('quotient' if compact else 'law') if j else 'raw',PENALTIES[j],L.shape[1],len(nodes),loss,s.d+(rank if j else 0))
