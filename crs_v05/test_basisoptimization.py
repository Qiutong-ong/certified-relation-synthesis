import unittest
import numpy as np
from .basiscompile import BasisBank
from .basiscompile_reference34 import BasisBank as OldBank

class TestBasisOptimization(unittest.TestCase):
    def setUp(self):
        self.ports=(('x','y','z'),('a','b'))
        self.new=BasisBank(scope='test',ports=self.ports)
        self.old=OldBank(scope='test',ports=self.ports)
    def add(self,t,c,key,w):
        for b in (self.old,self.new): b.append(t,c,source_id=key,scope='test',ports=self.ports,weight=w)
    def compare(self,**kw):
        a,b=[x.snapshot(**kw) for x in (self.old,self.new)]
        for k in ('terms','coefficients','lower','upper','reference','residual','plan','version','count'):
            self.assertEqual(getattr(a,k),getattr(b,k),k)
        X=np.array([[.1,.2,.3],[0.,-.5,.9]])
        p,e=a.predict_checked(X,scope='test');q,f=b.predict_checked(X,scope='test')
        np.testing.assert_array_equal(p,q);np.testing.assert_array_equal(e,f)
        if a.radius is not None:self.assertEqual(a.coefficient_obligation(),b.coefficient_obligation())
    def test_random_reversible(self):
        rng=np.random.default_rng(43);t=[(),(0,),(0,1),(1,0),(2,2),(2,2,2)]
        for i in range(30):self.add(t,rng.normal(size=(6,2)),str(i),rng.uniform(.1,3))
        for i in range(15):
            for b in (self.old,self.new):b.reweight(str(i),.13+i*.23);b.revoke(str(29-i))
            self.compare(radius=[1,1,1],tolerance=.05)
        self.compare();self.compare(radius=[1,1,1],tolerance=.5,center=False)
    def test_subnormal_cancellation(self):
        tiny=np.nextafter(0.,1.);huge=np.finfo(float).max
        self.add([(0,),(0,)],[[huge,-huge],[-huge,huge]],'a',tiny)
        self.add([(1,)],[[tiny,-tiny]],'b',tiny)
        self.compare()
        self.add([(1,)],[[1.,-1.]],'c',huge);self.compare()
        for b in (self.old,self.new):b.revoke('c')
        self.compare()
    def test_cache_isolation_and_failure(self):
        self.add([(0,),(1,1)],[[1.,2.],[3.,4.]],'a',1.)
        prev=self.new.snapshot();self.compare(radius=[1,1,1],tolerance=1.)
        self.compare(radius=[1,1,1],tolerance=0.)
        with self.assertRaises(ValueError):self.new.append([(9,)],[[1,1]],source_id='bad',scope='test',ports=self.ports)
        self.assertTrue(self.new.is_current(prev));self.compare()
        for b in (self.old,self.new):b.reweight('a',1.)
        self.assertFalse(self.new.is_current(prev));self.compare()
