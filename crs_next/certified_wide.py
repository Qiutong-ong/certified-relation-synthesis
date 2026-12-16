"""Query-conditioned certified omission for a frozen periodic panel model.

Reference: this module's FULL direct kernel, not future observations and not
bit-for-bit the legacy float32 rollout. Base/features use the legacy operations;
relation accumulation and final transformations use float64. No recursive claims.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .wide import PeriodicWide, _clean, _features, _network_features
from .certificate import Obligation, Evidence

ASSUMPTIONS = ('IEEE binary32/binary64 round-to-nearest, gradual underflow; no unsafe math or DAZ/FTZ',
               'standard finite dot-product accumulation error model')


def frozen(x):
    a = np.ascontiguousarray(x)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


class SealedSnapshot:
    """Protect fitted snapshots from accidental attribute replacement/deletion.

    Trusted in-process objects, not a hostile-code isolation boundary.
    """
    def __setattr__(self, key, value):
        if getattr(self, '_sealed', False):
            raise AttributeError('certified snapshot is immutable; rebuild after changes')
        object.__setattr__(self,key,value)

    def __delattr__(self,key):
        if getattr(self, '_sealed', False):
            raise AttributeError('certified snapshot is immutable')
        object.__delattr__(self,key)

    def _seal(self):
        object.__setattr__(self,'_sealed',True)


@dataclass(frozen=True)
class Receipt:
    obligation: Obligation
    skipped: int
    tiles: int
    bounds: np.ndarray  # [channel, tile], maximum over all origins and leads
    omitted: np.ndarray
    model_id: str
    query_id: str
    output_id: str


class CertifiedWide(SealedSnapshot):
    """Immutable-array snapshot; construct again after retraining.

    The model is not a security sandbox for hostile Python code. A zero budget
    selects the same full kernel used as the reference. For positive budgets,
    select a per-target/lead execution plan independently of historical gates.
    """
    def __init__(self, model):
        if not isinstance(model,PeriodicWide):
            raise TypeError('fit PeriodicWide or LeadRelationWide first')
        c = model.core
        self.period, self.width = model.period, c.width
        self.calendar, self.scale = frozen(model.calendar), frozen(model.scale)
        self.raw_lo,self.raw_hi = map(frozen,model.bounds)
        self.lo,self.hi = map(frozen,c.bounds)
        self.shared,self.local,self.net,self.links = map(frozen,(c.shared,c.local,c.net,c.links))
        self.k = self.net.shape[1]
        if (self.k != 9*self.links.shape[1] or self.k > 100000 or self.width < 1
                or np.any(self.scale <= 0) or np.any(self.links < 0) or np.any(self.links >= self.width)):
            raise ValueError('invalid frozen model')
        arrays=(self.calendar,self.scale,self.raw_lo,self.raw_hi,self.lo,self.hi,self.shared,self.local,self.net,self.links)
        for a in arrays:
            if not np.isfinite(a).all() or np.max(np.abs(a),initial=0)>1e15:
                raise ValueError('model outside certified arithmetic range')
        # Norms for each neighbor, splitting target-subtraction features.
        # Shape: channel, family, neighbor, lead tile.
        absw=np.abs(self.net.astype('d')).reshape(self.width,9,self.links.shape[1],4,24)
        self.norm=frozen(absw.sum(1).max(-1))
        self.diffnorm=frozen(absw[:,6].max(-1))
        self.temporalnorm=frozen(absw[:,7].max(-1))
        # Explicit hash includes dimensions, types, period and values.
        dig=sha256(f'ROC-wide-v1:{self.period}:{self.width}'.encode())
        for a in arrays:
            dig.update(str((a.shape,a.dtype.str)).encode()); dig.update(a.tobytes())
        self.model_id=dig.hexdigest()
        self._seal()

    def _prepare(self, history, origins, h):
        if type(h) is not int or not 1 <= h <= 96:
            raise ValueError('certified kernel requires a direct 1..96-step horizon')
        x=_clean(history); t=np.asarray(origins)
        if (x.ndim!=3 or x.shape[1:]!=(336,self.width) or not len(x) or
                t.shape!=(len(x),) or t.dtype.kind not in 'iu' or np.any(t<336)
                or np.any(t>np.iinfo(np.int64).max-96)):
            raise ValueError('invalid history/origins')
        t=t.astype('int64'); idx=t[:,None]
        z0=(x-self.calendar[(idx+np.arange(-336,0))%len(self.calendar)])/self.scale
        if not np.isfinite(z0).all() or np.max(np.abs(z0))>1e15 or np.max(np.abs(x))>1e15:
            raise ValueError('history outside certified arithmetic range')
        z=np.ascontiguousarray(z0.transpose(2,0,1))
        a=(z@self.shared[:,:h]).astype('d')
        l=(_features(z,self.period)@self.local[:,:,:h]).astype('d')
        left,right=z0.min(1),z0.max(1)
        beyond=np.maximum(0.,np.maximum(self.lo-left,right-self.hi))/np.maximum(self.hi-self.lo,1e-6)
        trust=(1/(1+12*beyond**2)).T.astype('d')
        if self.k:
            neighbor=np.sqrt(trust.T[:,self.links].mean(2)).T
        else:
            neighbor=np.ones_like(trust)
        lo=np.minimum(self.lo,left).T.astype('d')[:,:,None]
        hi=np.maximum(self.hi,right).T.astype('d')[:,:,None]
        calendar=self.calendar[(idx+np.arange(h))%len(self.calendar)].transpose(2,0,1).astype('d')
        rawlo=np.minimum(self.raw_lo,x.min(1)).T.astype('d')[:,:,None]
        rawhi=np.maximum(self.raw_hi,x.max(1)).T.astype('d')[:,:,None]
        if any(not np.isfinite(q).all() for q in (a,l,trust,neighbor,lo,hi,calendar,rawlo,rawhi)):
            raise ArithmeticError('nonfinite common kernel')
        return x,t,z,a,l,trust,neighbor,lo,hi,calendar,rawlo,rawhi

    def _run(self, history, origins, h, tolerance, receipt):
        x,t,z,a,l,trust,neighbor,lo,hi,calendar,rawlo,rawhi=self._prepare(history,origins,h)
        scale=self.scale.astype('d')[:,None,None]
        g=(h+23)//24
        omitted=np.zeros((self.width,g),bool)
        bound=np.zeros((self.width,g),dtype='d')
        # A common, low-cost envelope for the 9 feature families. All features
        # are <=4M, including six-term mean and two rounded differences.
        if self.k and tolerance>0:
            m=np.max(np.abs(z[:,:,-max(24,self.period+1):]),axis=2).astype('d')
            src=m[self.links]
            own_recent=np.abs(z[:,:,-1]).astype('d')
            # A generous multiplicative bound covers norm sum rounding and
            # bound arithmetic; with k<=100000 no factor approaches one.
            e=32*(self.k+32)*np.finfo('d').eps
            for j in range(g):
                s=slice(24*j,min(h,24*(j+1)))
                # Each raw lag <= source max; the six-value mean <=
                # (1+8u32) max, and temporal/target differences <=
                # twice source max / source max + target recent.
                B=(np.sum(src*(self.norm[:,:,j,None]+self.temporalnorm[:,:,j,None]),axis=1)
                   +own_recent*np.sum(self.diffnorm[:,:,j],axis=1)[:,None])*(1+32*np.finfo('f').eps+e)
                L=np.max(np.abs(l[:,:,s]),axis=2)
                A=np.max(np.abs(a[:,:,s]),axis=2)
                C=np.max(np.abs(calendar[:,:,s]),axis=2)
                magnitude=(A+L+B+np.maximum(abs(lo[:,:,0]),abs(hi[:,:,0])))*scale[:,:,0]+C+1
                roundoff=e*magnitude+1e-280
                # bound difference from full reference, including change to
                # local correction due to neighbor trust. Computed tiles can
                # differ in BLAS accumulation shape; budget that as well.
                residual=(trust*(L*(1-neighbor)+neighbor*B))*scale[:,:,0]
                # 1-neighbor is exact by Sterbenz when near one. For small
                # neighbor its absolute roundoff is covered by roundoff above.
                skip_bound=np.nextafter((residual+roundoff)*(1+e),np.inf).max(1)
                calc_bound=np.nextafter(roundoff*(1+e),np.inf).max(1)
                omitted[:,j]=skip_bound<=tolerance
                bound[:,j]=np.where(omitted[:,j],skip_bound,calc_bound)
            if np.any(bound>tolerance):
                # Cannot certify even regrouping. Evaluate canonical full kernel.
                omitted[:]=False;bound[:]=0
        if not self.k:
            omitted[:]=True
        # Use the same numeric reference for full and selective paths. A tile
        # has a fixed lead range; regrouping changes only batch/channel layout.
        y=a+l*trust[:,:,None]
        if self.k:
            active=np.flatnonzero((~omitted).any(1))
            if active.size:
                features=_network_features(z[active,:,-1:],z,None,None,self.links[active],self.period).astype('d')
                if not np.isfinite(features).all():
                    raise ArithmeticError('nonfinite relation features')
                for j in range(g):
                    s=slice(24*j,min(h,24*(j+1)))
                    ix=np.flatnonzero(~omitted[active,j]); cols=active[ix]
                    if len(cols):
                        delta=features[ix]@self.net[cols,:,s].astype('d')
                        y[cols,:,s]=a[cols,:,s]+(l[cols,:,s]+delta)*trust[cols,:,None]*neighbor[cols,:,None]
        y=np.clip(np.clip(y,lo,hi)*scale+calendar,rawlo,rawhi).transpose(1,2,0).copy()
        if not np.isfinite(y).all():
            raise ArithmeticError('nonfinite output')
        if not receipt:
            return y
        q=sha256();q.update(str(x.shape).encode());q.update(x.tobytes());q.update(t.tobytes());q.update(str(h).encode())
        query=q.hexdigest(); output=sha256(y.tobytes()).hexdigest()
        maximum=float(bound.max())
        claim=Obligation(self.model_id,'output_linf',query,Evidence.BOUNDED if maximum else Evidence.EXACT,maximum,0.,ASSUMPTIONS)
        return y,Receipt(claim,int(omitted.sum()),int(omitted.size),frozen(bound),frozen(omitted),self.model_id,query,output)

    def full(self, history, origins, horizon=96):
        return self._run(history,origins,horizon,0.,False)

    def predict(self, history, origins, horizon=96, *, tolerance=0.):
        if not np.isscalar(tolerance) or not np.isfinite(tolerance) or tolerance<0:
            raise ValueError('invalid absolute error budget')
        return self._run(history,origins,horizon,float(tolerance),True)

    def verify_receipt(self, history, origins, output, receipt, horizon=96, *, tolerance=None):
        """Full-reference replay of a numeric receipt and its output binding."""
        if not isinstance(receipt,Receipt):
            return False
        if tolerance is not None and (not np.isfinite(tolerance) or tolerance<0):
            raise ValueError("invalid replay budget")
        y=np.asarray(output)
        x,t,*_=self._prepare(history,origins,horizon)
        q=sha256();q.update(str(x.shape).encode());q.update(x.tobytes());q.update(t.tobytes());q.update(str(horizon).encode())
        query=q.hexdigest()
        if (y.dtype!=np.float64 or y.shape!=(len(x),horizon,self.width) or not np.isfinite(y).all()
                or receipt.model_id!=self.model_id or receipt.query_id!=query
                or receipt.output_id!=sha256(y.tobytes()).hexdigest()
                or not receipt.obligation.permits(reference=self.model_id,metric='output_linf',scope=query,
                    tolerance=receipt.obligation.bound,accepted_assumptions=ASSUMPTIONS)
                or receipt.obligation.kind not in (Evidence.EXACT,Evidence.BOUNDED)
                or (tolerance is not None and receipt.obligation.bound>tolerance)):
            return False
        return bool(np.max(abs(y-self.full(history,origins,horizon)))<=receipt.obligation.bound)
