"""Native certificate frontier. No compiler/network work at import time.

The optional plan shares the sealed reference and its exact integer fallback.
Only historical coordinate ordering/prefix selection are heuristic.
"""
import ctypes as ct
from dataclasses import replace
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np
from .coordinate_argmax import CoordinateArgmax, coordinate_order
from .certified_argmax import CertifiedArgmax, DecisionReceipt
from .certified_wide import SealedSnapshot, frozen


@lru_cache(maxsize=1)
def _native():
    source = Path(__file__).with_suffix('.cpp')
    with tempfile.TemporaryDirectory(prefix='crs-argmax-') as directory:
        target = Path(directory) / 'kernel.so'
        subprocess.run([os.environ.get('CXX', 'c++'), '-O3', '-std=c++17',
                        '-shared', '-fPIC', '-march=native', '-fno-fast-math',
                        '-ffp-contract=off', str(source), '-o', str(target)],
                       check=True, capture_output=True, timeout=60)
        library = ct.CDLL(str(target))
    fn = library.crs_screen
    f = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    d = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    i = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    fn.argtypes = [f, f, f, d, d, d, d, ct.c_int, ct.c_int, ct.c_int,
                   ct.c_double, ct.c_double, ct.c_double, i, i]
    fn.restype = ct.c_int
    full = library.crs_full
    full.argtypes = [f,f,f,d,d,ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_double,ct.c_double,i]
    full.restype = ct.c_int
    full_panel = library.crs_full_panel
    full_panel.argtypes = [f,f,f,d,d,ct.c_int,ct.c_int,ct.c_int,d,d,ct.c_double,ct.c_double,i,i]
    full_panel.restype = None
    screen_panel = library.crs_screen_panel
    screen_panel.argtypes = [f,f,f,d,d,d,d,ct.c_int,ct.c_int,ct.c_int,ct.c_int,d,ct.c_double,ct.c_double,i,i,i]
    screen_panel.restype = None
    return fn, full, full_panel, screen_panel


def _gamma32(d):
    # At most 2d+2 roundings per term, covering multiply + accumulation.
    ku=(2*d+2)*(float(np.finfo('f').eps)/2)
    return float(ku/(1-ku))


class NativeCoordinateArgmax(SealedSnapshot):
    """One native scan updates the lower frontier while completing survivors.

    Batch prefix GEMM shares memory traffic; no full candidate weight gathers.
    If native compilation is unavailable, the original path remains available.
    """
    def __init__(self, model, order, prefix, *, groups=1):
        self.plan = CoordinateArgmax(model, order, prefix, groups=groups)
        self.model = model
        self.max_head_norm = float(self.plan.head_norm.max())
        self.prefix_gamma = _gamma32(prefix)
        try:
            if model.n > np.iinfo(np.int32).max:
                raise OSError("native row index limit")
            self.kernel, _, _, self.panel_kernel = _native()
        except (OSError, subprocess.SubprocessError):
            self.kernel = self.panel_kernel = None
        self._seal()

    def _finish(self, x, partial, out, counts):
        p, m = self.plan, self.model
        q = x[p.head]
        qnorm = np.array([p._norm(q), *(p._norm(x[g]) for g in p.tail)])
        mx = float(np.max(abs(x)))
        if (self.kernel is None or mx == 0 or
                self.max_head_norm * qnorm[0] >= np.finfo('f').max/4):
            return m.predict_full(x)
        status = self.kernel(m.w, x, np.ascontiguousarray(partial), m.row_norm,
                             p.head_norm, p.tail_norm, qnorm, m.n, m.d,
                             len(p.tail), mx, m.e, self.prefix_gamma, out, counts)
        if status == -2:
            raise RuntimeError('native certificate requires IEEE round-to-nearest and gradual underflow')
        if status != 0:
            return m.predict_full(x)
        return self._result(x, out, counts)

    def _result(self, x, out, counts):
        m = self.model
        rows = out[:counts[1]]
        x64 = x.astype('d')
        if len(rows) == 1:
            winner, exact = int(rows[0]), 0
        else:
            winner, exact = m._exact(x64, rows), len(rows)
        return winner, replace(m._full_receipt(x64, winner, exact),
                               evaluated_rows=int(counts[0]))

    def predict(self, query):
        x = np.ascontiguousarray(self.model._input(query), dtype='f')
        if self.kernel is None:
            return self.plan.predict(x)
        with np.errstate(over='ignore', invalid='ignore'):
            partial = self.plan.weights @ x[self.plan.head]
        return self._finish(x, partial, np.empty(self.model.n, 'i4'), np.empty(2, 'i4'))

    def predict_batch(self, queries):
        m, p = self.model, self.plan
        x = np.asarray(queries, dtype='f')
        if x.ndim != 2 or x.shape[1] != m.d or not np.isfinite(x).all():
            raise ValueError('invalid query panel')
        if self.kernel is None:
            return [p.predict(q) for q in x]
        result = []
        tile = max(1, min(64, 262144 // m.n))
        out, counts = np.empty((tile,m.n),'i4'), np.empty((tile,2),'i4')
        status = np.empty(tile,'i4')
        for start in range(0, len(x), tile):
            block = np.ascontiguousarray(x[start:start+tile])
            head = np.ascontiguousarray(block[:,p.head])
            qnorm = np.ascontiguousarray(np.column_stack([
                p._norm(head,axis=1), *(p._norm(block[:,g],axis=1) for g in p.tail)]))
            mx = np.max(abs(block),axis=1).astype('d')
            safe = (mx>0)&(self.max_head_norm*qnorm[:,0]<np.finfo('f').max/4)
            if safe.any():
                partial = np.ascontiguousarray(head[safe] @ p.weights.T)
                b=int(safe.sum())
                self.panel_kernel(m.w, np.ascontiguousarray(block[safe]), partial,
                    m.row_norm,p.head_norm,p.tail_norm,np.ascontiguousarray(qnorm[safe]),
                    m.n,m.d,len(p.tail),b,np.ascontiguousarray(mx[safe]),m.e,self.prefix_gamma,
                    out,counts,status)
            slot=0
            for j,q in enumerate(block):
                if not safe[j]: result.append(m.predict_full(q)); continue
                st=int(status[slot])
                if st==-2: raise RuntimeError('unsupported floating-point environment')
                result.append(self._result(q,out[slot],counts[slot]) if st==0 else m.predict_full(q))
                slot+=1
        return result

    def verify_screened(self, query, winner, receipt):
        """Independent Python proof replay using the final claimed winner.

        Returns (valid, number of fully checked rows). No native code is used.
        It verifies the decision, not the exact execution-row telemetry.
        """
        m,p=self.model,self.plan
        if (type(winner) is not int or not 0<=winner<m.n or
                not isinstance(receipt,DecisionReceipt)):
            return False,0
        x=m._input(query)
        if (receipt.obligation!=m._full_receipt(x,winner,0).obligation or
                receipt.winner!=winner or receipt.total_rows!=m.n or
                not 0<=receipt.rational_rows<=receipt.evaluated_rows<=m.n):
            return False,0
        if not np.any(x): return winner==0,0
        q=x[p.head]
        magnitude=p.head_norm*p._norm(q)
        if magnitude.max()>=np.finfo('f').max/4:
            return m.full(x)==winner,m.n
        partial=p.weights@q.astype('f')
        if not np.isfinite(partial).all(): return m.full(x)==winner,m.n
        residual=sum(norm*p._norm(x[indices]) for norm,indices in zip(p.tail_norm,p.tail,strict=True))
        error=np.nextafter((residual+m.e32*magnitude+4*(m.d+2)*np.finfo('f').tiny)*(1+m.e),np.inf)
        lower=np.nextafter(float(m.w[winner]@x)-m.e*m.row_norm[winner]*np.max(abs(x)),-np.inf)
        upper=np.nextafter(partial.astype('d')+error,np.inf)
        possible=upper>=lower
        possible[winner]=True
        rows=np.flatnonzero(possible)
        return m._choose(x,rows)[0]==winner,len(rows)



class TimedCoordinateArgmax(SealedSnapshot):
    """Fit a fixed plan using actual wall-clock on a disjoint validation panel.

    Keep the full scan eligible; require a measured payback against it.
    The lifetime is supplied by the caller rather than inferred from held-out data.
    """
    def __init__(self, model, history, validation, *, prefixes, lifetime, batch=True):
        q = np.asarray(validation, dtype='f')
        if q.ndim != 2 or len(q)<8 or q.shape[1]!=model.d or not np.isfinite(q).all():
            raise ValueError('invalid validation panel')
        if type(lifetime) is not int or lifetime<1 or type(batch) is not bool:
            raise ValueError('invalid lifetime or batch')
        prefixes=tuple(prefixes)
        if not prefixes or any(type(p) is not int or not 0<p<model.d for p in prefixes):
            raise ValueError("invalid prefixes")
        self.model, self.batch = model, batch
        self.plan = None
        def full():
            return model.predict_full_batch(q) if batch else [model.predict_full(x) for x in q]
        start = perf_counter()
        ref = [i for i,_ in full()]
        candidates = [('full', None, full)]
        native_full=NativeFullArgmax(model)
        if native_full.kernel is not None:
            candidates.append(('native-full',native_full,lambda: native_full.predict_batch(q) if batch else [native_full.predict(x) for x in q]))
        for objective in ('energy','margin'):
            order = coordinate_order(model, history, objective=objective)
            for prefix in prefixes:
                p = NativeCoordinateArgmax(model, order, prefix)
                if p.kernel is not None:
                    candidates.append((f'{objective}:{prefix}',p,
                                       (lambda p=p: p.predict_batch(q)) if batch else
                                       (lambda p=p: [p.predict(x) for x in q])))
        # Alternate method order; warmup/verify before timing.
        times = [[] for _ in candidates]
        for _,_,fn in candidates:
            if [i for i,_ in fn()] != ref:
                raise RuntimeError('validation mismatch')
        for r in range(3):
            ids = range(len(candidates)) if r%2==0 else reversed(range(len(candidates)))
            for i in ids:
                t=perf_counter(); candidates[i][2](); times[i].append(perf_counter()-t)
        elapsed=perf_counter()-start
        med=np.median(times,axis=1)
        best=int(np.argmin(med))
        # Require 5% margin and full observed selection cost payback.
        gain=(med[0]-med[best])/len(q)
        if best and med[best]<0.95*med[0] and gain*lifetime>elapsed:
            self.plan=candidates[best][1]
        self.selection=dict(selected=candidates[best][0] if self.plan is not None else 'full',
                            tuning_seconds=elapsed, validation_seconds={c[0]:float(t) for c,t in zip(candidates,med)},
                            estimated_payback_queries=float(elapsed/gain) if gain>0 else None)
        self._seal()

    def predict(self,x):
        return self.model.predict_full(x) if self.plan is None else self.plan.predict(x)

    def predict_batch(self,x):
        return self.model.predict_full_batch(x) if self.plan is None else self.plan.predict_batch(x)


class NativeFullArgmax(SealedSnapshot):
    """Certified GEMM with native interval reduction; no screening plan required."""
    def __init__(self, model):
        if not isinstance(model, CertifiedArgmax):
            raise TypeError("expected CertifiedArgmax")
        self.model = model
        self.gamma = _gamma32(model.d)
        norms=np.empty(model.n,'d')
        for start in range(0,model.n,1024):
            block=model.w[start:start+1024]
            norms[start:start+len(block)]=np.sqrt(np.square(block,dtype='d').sum(axis=1))*(1+model.e)
        self.row_l2=frozen(norms)
        try:
            if model.n > np.iinfo(np.int32).max:
                raise OSError("native row index limit")
            _, self.kernel, self.panel_kernel, _ = _native()
        except (OSError, subprocess.SubprocessError):
            self.kernel = self.panel_kernel = None
        self._seal()

    def predict_batch(self, queries):
        m = self.model
        x = np.asarray(queries, dtype='f')
        if x.ndim != 2 or x.shape[1]!=m.d or not np.isfinite(x).all():
            raise ValueError('invalid query panel')
        if self.kernel is None or m.n<128:
            return m.predict_full_batch(x)
        result=[]
        maxnorm=m.row_norm.max()
        tile=max(1,min(64,262144//m.n))
        out=np.empty((tile,m.n),'i4')
        counts=np.empty(tile,'i4')
        for start in range(0,len(x),tile):
            block=np.ascontiguousarray(x[start:start+tile])
            mx=np.max(abs(block),axis=1).astype('d')
            safe=(mx>0)&(mx*maxnorm<np.finfo('f').max/4)
            if safe.any():
                scores=np.ascontiguousarray(block[safe]@m.w.T)
                qs=np.ascontiguousarray(block[safe])
                qnorm=np.sqrt(np.square(qs,dtype='d').sum(axis=1))*(1+m.e)
                self.panel_kernel(m.w,qs,scores,m.row_norm,self.row_l2,m.n,m.d,int(safe.sum()),
                                  np.ascontiguousarray(mx[safe]),qnorm,m.e,self.gamma,out,counts)
            slot=0
            for j,q in enumerate(block):
                x64=q.astype('d')
                if mx[j]==0:
                    winner,exact=0,0
                elif not safe[j]:
                    result.append(m.predict_full(q)); continue
                else:
                    n=int(counts[slot]); rows=out[slot,:max(n,0)]; slot+=1
                    if n==-2: raise RuntimeError('unsupported floating-point environment')
                    if n<1:
                        result.append(m.predict_full(q)); continue
                    if n==1: winner,exact=int(rows[0]),0
                    else: winner,exact=m._exact(x64,rows),len(rows)
                result.append((winner,m._full_receipt(x64,winner,exact)))
        return result

    def predict(self, query):
        x=self.model._input(query)
        return self.predict_batch(x[None,:])[0]
