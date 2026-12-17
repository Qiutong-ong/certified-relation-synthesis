"""Incremental equal-weight affine compiler, with optional outward intervals.

Scope/port equality is a caller contract, not proof of applicability or transfer
risk. Bounds concern the real-arithmetic mean of admitted affine sources, not
their individual floating-point implementations or target prediction accuracy.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np


def _finite(*a):
    if not all(np.isfinite(x).all() for x in a):
        raise ValueError('nonfinite affine arithmetic')


def _down(x):
    return np.nextafter(x, -np.inf)


def _up(x):
    return np.nextafter(x, np.inf)


def _interval_product(lo, hi, x):
    return _down(np.minimum(lo*x, hi*x)), _up(np.maximum(lo*x, hi*x))


def _schema(scope, ports):
    if not isinstance(scope,str) or not scope or not isinstance(ports,tuple) or len(ports)!=2:
        raise ValueError('scope and input/output port tuples required')
    if any(not isinstance(p,tuple) or not p or len(set(p))!=len(p) or any(not isinstance(s,str) or not s for s in p) for p in ports):
        raise ValueError('invalid ports')


def _read(data, shape):
    return np.frombuffer(data,dtype=np.float64).reshape(shape)


@dataclass(frozen=True)
class CompiledAffine:
    scope: str
    ports: tuple
    count: int
    provenance: str
    coefficients: bytes  # [A; b], rows=input ports, columns=output ports
    lower: bytes|None = None
    upper: bytes|None = None

    @property
    def shape(self): return (len(self.ports[0])+1,len(self.ports[1]))
    @property
    def matrix(self): return _read(self.coefficients,self.shape)
    @property
    def mean(self): return np.zeros(self.shape[0]-1)  # history protocol: input schema
    @property
    def A(self): return self.matrix[:-1]
    @property
    def b(self): return self.matrix[-1]

    def _query(self,X,scope):
        if scope is not None and scope!=self.scope: raise ValueError('scope mismatch')
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=self.shape[0]-1: raise ValueError('query shape')
        _finite(X)
        return X

    def predict(self,X,*,scope=None):
        X=self._query(X,scope)
        with np.errstate(over='ignore',invalid='ignore'):
            Y=X@self.A+self.b
        _finite(Y)
        return Y

    def _bounds(self):
        if self.lower is None or self.upper is None: raise ValueError('bounds not compiled')
        return _read(self.lower,self.shape),_read(self.upper,self.shape)

    def coefficient_obligation(self,radius):
        """Uniform max absolute discrepancy for REAL evaluation on |x_j|<=radius_j.
        Not an IEEE matmul certificate; use predict_checked for the actual output.
        """
        from crs_next.certificate import Obligation,Evidence
        lo,hi=self._bounds();a=self.matrix;r=np.asarray(radius,float)
        if r.shape!=(self.shape[0]-1,) or np.any(r<0):raise ValueError('radius schema')
        _finite(r)
        with np.errstate(over='ignore',invalid='ignore'):
            err=_up(np.maximum(np.abs(a-lo),np.abs(a-hi)))
            total=err[-1].copy()
            for v,e in zip(r,err[:-1]):total=_up(total+_up(v*e))
        _finite(total)
        ref=sha256(self.coefficients+self.lower+self.upper+json.dumps([self.scope,self.ports,self.count,self.provenance],separators=(',',':')).encode()+r.tobytes()).hexdigest()
        return Obligation(ref,'affine_real_max_abs',self.scope,Evidence.BOUNDED,float(total.max()),0.,('declared aligned affine sources and equal weights','IEEE binary64 basic operations and outward nextafter; no flush-to-zero','coordinate box |x_j|<=declared radii; real arithmetic evaluation'))

    def predict_certified(self,X,*,scope,tolerance):
        """Fail closed if computed error envelope exceeds the caller budget."""
        if not np.isfinite(tolerance) or tolerance<0:raise ValueError('invalid tolerance')
        pred,err=self.predict_checked(X,scope=scope)
        if np.any(err>tolerance):raise ValueError('affine error exceeds tolerance')
        return pred,err

    def predict_checked(self,X,*,scope):
        """Enclose exact source-average values then bound actual computed output.
        Cost O(n*p*q), independent of number of source relations. Raises on overflow.
        """
        X=self._query(X,scope);pred=self.predict(X,scope=scope);lo,hi=self._bounds()
        l=np.broadcast_to(lo[-1],pred.shape).copy();h=np.broadcast_to(hi[-1],pred.shape).copy()
        with np.errstate(over='ignore',invalid='ignore'):
            for j in range(X.shape[1]):
                a,b=_interval_product(lo[j],hi[j],X[:,j,None]);l=_down(l+a);h=_up(h+b)
            error=_up(np.maximum(np.abs(pred-l),np.abs(pred-h)))
        _finite(l,h,error)
        return pred,error


class AffineAccumulator:
    """Transactional online mean. Source identity ledger grows O(k), execution does not.

    Each append requires explicit matching scope and ports. Snapshot is independent
    of future appends. No automatic approval of a source's predictive relevance.
    """
    def __init__(self,*,scope,ports,bounds=False):
        _schema(scope,ports);self._scope=scope;self._ports=ports;self._certify=bool(bounds)
        self._n=0;self._mean=None;self._lo=None;self._hi=None;self._ids=set();self._chain=bytes(32)

    @property
    def scope(self): return self._scope
    @property
    def ports(self): return self._ports
    @property
    def bounds(self): return self._certify

    def _append(self,A,b,*,source_id,scope,ports,interval=None):
        if scope!=self.scope or ports!=self.ports: raise ValueError('incompatible scope or ports')
        if not isinstance(source_id,str) or not source_id or source_id in self._ids: raise ValueError('duplicate or invalid source identity')
        A,b=np.asarray(A,float),np.asarray(b,float)
        if A.shape!=(len(ports[0]),len(ports[1])) or b.shape!=(len(ports[1]),):raise ValueError('affine shape')
        _finite(A,b);z=np.vstack((A,b));n=self._n+1
        if n>2**53:raise ValueError('count exceeds exact binary64 integer')
        with np.errstate(over='ignore',invalid='ignore',under='ignore'):
            if n==1:m=z.copy()
            else:
                # User's online recurrence; convex form avoids overflow of differences.
                m=self._mean+(z-self._mean)/n
                if not np.isfinite(m).all():m=self._mean*((n-1)/n)+z/n
            _finite(m)
            if self.bounds:
                lo,hi=(z,z) if interval is None else interval
                if n>1:
                    lo=_down(_down(_down(self._lo*(n-1))+lo)/n)
                    hi=_up(_up(_up(self._hi*(n-1))+hi)/n)
                _finite(lo,hi)
            else:lo=hi=None
        chain=sha256(self._chain+json.dumps([source_id,scope,ports],separators=(',',':')).encode()+z.tobytes()+(lo.tobytes()+hi.tobytes() if self.bounds else b'')).digest()
        self._ids.add(source_id);self._n=n;self._mean=m;self._lo=lo;self._hi=hi;self._chain=chain
        return self

    def append(self,A,b,*,source_id,scope,ports):
        """A uses NumPy row convention: prediction X @ A + b."""
        return self._append(A,b,source_id=source_id,scope=scope,ports=ports)

    def append_history(self,model,*,source_id,scope,ports):
        from .multirelation import HistoricalRelations
        if type(model) is not HistoricalRelations or 'predict' in vars(model):raise TypeError('only known affine HistoricalRelations can be compiled')
        m,s,c,b=map(lambda x:np.asarray(x,float),(model.mean,model.scale,model.coef,model.offset))
        if m.shape!=(len(ports[0]),) or s.shape!=m.shape or c.shape!=(len(m),len(ports[1])) or b.shape!=(len(ports[1]),) or np.any(s<=0) or np.isnan(s).any():raise ValueError('historical shape or scale')
        _finite(m,c,b)
        with np.errstate(over='ignore',invalid='ignore',under='ignore'):
            A=c/s[:,None];bias=b-m@A
            interval=None
            if self.bounds:
                # Infinity scales encode constant feature removal; exact zero.
                lo=np.where(np.isinf(s[:,None]),0.,_down(A));hi=np.where(np.isinf(s[:,None]),0.,_up(A))
                l=b.copy();h=b.copy()
                for j in range(len(m)):
                    u,v=_interval_product(lo[j],hi[j],-m[j]);l=_down(l+u);h=_up(h+v)
                interval=(np.vstack((lo,l)),np.vstack((hi,h)))
                _finite(*interval)
        return self._append(A,bias,source_id=source_id,scope=scope,ports=ports,interval=interval)

    def snapshot(self):
        if not self._n:raise ValueError('empty affine bank')
        return CompiledAffine(self.scope,self.ports,self._n,self._chain.hex(),self._mean.tobytes(),None if self._lo is None else self._lo.tobytes(),None if self._hi is None else self._hi.tobytes())


def compile_affine_history(history,*,scope,ports,source_ids,bounds=False):
    """Explicit opt-in for an existing MeanHistory, preserving its equal weights."""
    from .invarianttransfer import MeanHistory
    if type(history) is not MeanHistory or 'predict' in vars(history):raise TypeError('MeanHistory required')
    ids=tuple(source_ids)
    if len(ids)!=len(history.models):raise ValueError('source identity count')
    acc=AffineAccumulator(scope=scope,ports=ports,bounds=bounds)
    for m,i in zip(history.models,ids):acc.append_history(m,source_id=i,scope=scope,ports=ports)
    return acc.snapshot()
