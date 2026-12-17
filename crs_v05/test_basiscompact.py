import unittest
from fractions import Fraction
import numpy as np
from .basiscompile import BasisBank
from .basiscompile_reference35 import BasisBank as OldBank

class TestCompactBasis(unittest.TestCase):
    def setUp(self):
        self.ports=(('x','z'),('a','b'));self.scope='compact'
        self.a=BasisBank(scope=self.scope,ports=self.ports)
        self.b=OldBank(scope=self.scope,ports=self.ports)
    def add(self,terms,coef,key,w=1.):
        for b in (self.a,self.b):b.append(terms,coef,source_id=key,scope=self.scope,ports=self.ports,weight=w)
    def equal(self,**kw):
        a,b=(x.snapshot(**kw) for x in (self.a,self.b))
        for k in ('terms','coefficients','lower','upper','reference','residual','plan','version','count'):
            self.assertEqual(getattr(a,k),getattr(b,k),k)
        return a
    def test_exact_mantissa_across_binary64(self):
        rng=np.random.default_rng(441);bits=rng.integers(0,2**64-1,size=1000,dtype=np.uint64)
        v=bits.view(np.float64);v=v[np.isfinite(v)]
        v=np.concatenate([v,[np.nextafter(0.,1.),-np.nextafter(0.,1.),np.finfo(float).max,-0.,1.]])
        terms=[(0,)]*len(v);c=np.column_stack([v,-v]);row,e=self.a._row(terms,c)
        exact=sum((Fraction(float(t)) for t in v),Fraction(0))
        self.assertEqual(Fraction(row[(0,)][0])*Fraction(2)**e,exact)
        self.assertEqual(Fraction(row[(0,)][1])*Fraction(2)**e,-exact)
    def test_rebase_and_compact_preserves_snapshot(self):
        self.add([(0,),(1,1)],[[1.,2.],[3.,4.]],'normal')
        self.add([(0,)],[[np.nextafter(0.,1.),0.]],'tiny',np.nextafter(0.,1.))
        self.equal();self.a.revoke('tiny');self.b.revoke('tiny')
        s=self.equal(radius=[1,1],tolerance=.1);before=self.a._sum_exp
        self.a.compact();self.assertGreater(self.a._sum_exp,before+1000)
        self.assertTrue(self.a.is_current(s));self.equal(radius=[1,1],tolerance=.1)
        self.add([(0,)],[[.125,-.5]],'again',.1);self.equal()
    def test_all_zero_and_empty_reset(self):
        self.add([(0,),(0,)],[[1.,2.],[-1.,-2.]],'zero',.2);self.equal()
        self.add([(1,)],[[1.,2.]],'nonzero',.7);self.equal()
        for b in (self.a,self.b):b.revoke('nonzero')
        self.assertIsNone(self.a._sum_exp);self.equal();self.a.compact()
        for b in (self.a,self.b):b.revoke('zero')
        self.assertEqual(self.a._weight,0)
        self.add([(0,)],[[.75,1.]],'next',3.);self.equal()
    def test_weight_cancellation_and_rebase(self):
        self.add([(0,)],[[.1,-.5]],'a',np.finfo(float).max)
        self.add([(0,)],[[.3,.6]],'b',np.nextafter(0.,1.));self.equal()
        for b in (self.a,self.b):b.reweight('a',np.nextafter(0.,1.))
        self.equal();self.a.compact();self.equal()
        for b in (self.a,self.b):b.reweight('b',1.)
        self.equal();self.a.compact();self.equal()
    def test_shared_snapshot_family(self):
        rng=np.random.default_rng(443);terms=[(),(0,),(1,),(0,0),(0,1),(1,1),(1,1,1)]
        for i in range(5):self.add(terms,rng.normal(size=(len(terms),2)),str(i),.3+i*.15)
        for center in (True,False):
            radii=[.5,1.5];tt=[.3,0.,.02,2.,.3]
            full,family=self.a.snapshot_family(radius=radii,tolerances=tt,center=center)
            originals=[self.b.snapshot()]+[self.b.snapshot(radius=radii,tolerance=t,center=center) for t in tt]
            for a,b in zip((full,)+family,originals):
                for k in ('terms','coefficients','lower','upper','reference','residual','plan','version','count','radius'):
                    self.assertEqual(getattr(a,k),getattr(b,k),k)
                if a.radius is not None:self.assertEqual(a.coefficient_obligation(),b.coefficient_obligation())
        with self.assertRaises(ValueError):self.a.snapshot_family(radius=[1,1],tolerances=[.1,-1.])
