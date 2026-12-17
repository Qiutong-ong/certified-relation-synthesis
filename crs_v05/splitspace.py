"""SECA.22: observation-side relation splitting.

For a centered standardized raw matrix B, set K=B B^T. Eliminating the
raw coefficients leaves S=A^T R A, t=A^T R y where
R=n*lambda*(K+n*lambda I)^(-1).  Its spectral square root splits each law
into a residual direction in the ridge metric without subtracting Gram
matrices. This is the same objective as the primal conditional solver.
"""
import numpy as np
from .compactjoint import CONFIGS, RAW


def split_paths(B,A,y,V,W,configs,*,coefficients=False):
    n=len(y)
    bm=B.mean(0); bs=np.maximum(B.std(0),1e-12)
    am=A.mean(0); ass=np.maximum(A.std(0),1e-12)
    ym=float(y.mean()); r=y-ym
    if not all(np.isfinite(q).all() for q in (bm,bs,am,ass,r)):
        raise ValueError('unsupported fold statistics')
    b=(B-bm)/bs; a=(A-am)/ass
    bv=(V-bm)/bs; av=(W-am)/ass
    K=b@b.T
    e,U=np.linalg.eigh((K+K.T)*.5); e=np.maximum(e,0.)
    p=U.T@r; Z=U.T@a
    # T maps observation coordinates into held-out raw predictions.
    T=(bv@b.T)@U if len(V) else np.empty((0,n))
    out={}
    raw_basis=b.T@U if coefficients and len(configs)>=n else None
    for base in dict.fromkeys(c[0] for c in configs):
        cc=[c for c in configs if c[0]==base]; l=n*base; inv=1./(e+l)
        if a.shape[1] and any(np.isfinite(c[1]) for c in cc):
            # Stable positive-semidefinite factorization, no cancellation.
            root=np.sqrt(l*inv); F=root[:,None]*Z; h=root*p
            S=F.T@F; t=F.T@h
            s,Q=np.linalg.eigh((S+S.T)*.5); s=np.maximum(s,0.)
            v=Q@((Q.T@t)[:,None]/(s[:,None]+n*np.array([c[1] for c in cc])[None,:]))
        else:v=np.zeros((a.shape[1],len(cc)))
        alpha=inv[:,None]*(p[:,None]-Z@v)
        pred=ym+T@alpha+av@v
        if coefficients:
            # Reassociate only when fewer requested solutions than spectral coordinates.
            # Avoid constructing the p-by-n projected basis in the usual refit.
            raw=(b.T@(U@alpha) if raw_basis is None else raw_basis@alpha)/bs[:,None]; law=v/ass[:,None]
            bias=ym-bm@raw-am@law
            for j,c in enumerate(cc):out[c]=(pred[:,j],raw[:,j],law[:,j],float(bias[j]))
        else:
            for j,c in enumerate(cc):out[c]=pred[:,j]
    if coefficients:return out
    return np.column_stack([out[c] for c in configs])


def use_split(p,n):
    return p >= max(96,2*n)


def propose_split(space,X,y,**kwargs):
    """Dimension-adaptive exact-objective route; original API remains default."""
    from .invariantspace import propose_conditional
    return propose_conditional(space,X,y,observation_split=True,**kwargs)


from .lawspace import LawSpace, _LawProgram

class SplitLawSpace(LawSpace):
    """Wider schema for the split solver, without expanding legacy search limits.

    Source relations can be discovered on <=32 explicitly mapped columns and
    admitted on independent observations in the full schema. Legacy search
    methods still enforce their original limits.
    """
    def __init__(self,columns,capacity=48,law_capacity=12):
        self.columns=tuple(columns)
        if not 1<=len(self.columns)<=1024 or not all(isinstance(c,str) and c for c in self.columns) or len(set(self.columns))!=len(self.columns):
            raise ValueError('schema')
        if type(capacity) is not int or not 1<=capacity<=128 or type(law_capacity) is not int or not 1<=law_capacity<=32:
            raise ValueError('capacity')
        self.capacity=capacity; self.law_capacity=law_capacity; self._nodes=[];self._laws=[];self._program=_LawProgram(())

    def propose_split(self,X,y,**kwargs):
        return propose_split(self,X,y,**kwargs)

    def remember_ports(self, model, ports, X,y,*,max_error):
        """Lift a learned local expression to named full-schema port indices."""
        from .bank import check_node
        from .synth import Model
        ports=tuple(ports)
        if not 1<=len(ports)<=32 or len(set(ports))!=len(ports) or any(type(i) is not int or not 0<=i<len(self.columns) for i in ports):raise ValueError('ports')
        def lift(n):
            if type(n) is int:return ports[n]
            if type(n) is float:return n
            return (n[0],*(lift(a) for a in n[1:]))
        nodes=[lift(check_node(n,len(ports))) for n in model.nodes]
        return self.remember(Model(nodes,model.weights,model.bias,model.validation),X,y,max_error=max_error)
