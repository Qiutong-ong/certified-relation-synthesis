import unittest
from fractions import Fraction as F
import numpy as np
from .basiscompile import BasisBank,features

class TestBasisCompile(unittest.TestCase):
    def setUp(self):
        self.p=(('x','z'),('a','b'));self.bank=BasisBank(scope='s',ports=self.p)
    def add(self,t,c,i,w=1):self.bank.append(t,c,source_id=i,scope='s',ports=self.p,weight=w)
    def test_canonical_cancel_revoke(self):
        self.add([(0,1),(0,),()],[[1,2],[3,4],[1,0]],'a')
        self.add([(1,0),(0,),()],[[-1,-2],[1,2],[3,2]],'b')
        m=self.bank.snapshot();self.assertNotIn((0,1),m.terms)
        np.testing.assert_array_equal(m.predict([[2,3]],scope='s'),[[6,7]])
        self.bank.reweight('b',3);self.assertFalse(self.bank.is_current(m));self.bank.revoke('b')
        n=self.bank.snapshot();np.testing.assert_array_equal(n.predict([[2,3]],scope='s'),[[13,20]])
        np.testing.assert_array_equal(m.predict([[2,3]],scope='s'),[[6,7]])
    def test_center_and_budget(self):
        self.add([(0,0),(1,),()],[[2,-2],[1,1],[0,0]],'a')
        c=self.bank.snapshot(radius=[1,1],tolerance=1,center=True)
        d=self.bank.snapshot(radius=[1,1],tolerance=1,center=False)
        # Linear term and square tie; lexicographic order chooses square.
        self.assertNotIn((0,0),c.terms);self.assertIn((0,0),d.terms)
        X=np.array([[0.,1.],[1.,-1.],[-1.,0.]])
        p,e=c.predict_checked(X,scope='s');y=self.bank.snapshot().predict(X,scope='s')
        self.assertTrue(np.all(np.abs(p-y)<=e));self.assertTrue(np.all(np.array(c.residual)<=1))
    def test_exact_rational_envelope(self):
        rng=np.random.default_rng(43);terms=[(),(0,),(1,),(0,0),(0,1),(1,1,1)];rows=[]
        for j in range(7):
            c=rng.normal(size=(len(terms),2));w=float(rng.uniform(.01,2));self.add(terms,c,str(j),w);rows.append((c,w))
        self.bank.reweight('2',.3);rows[2]=(rows[2][0],.3);self.bank.revoke('4');rows.pop(4)
        X=rng.uniform(-1,1,(12,2));W=sum(F(w) for _,w in rows)
        for m in (self.bank.snapshot(),self.bank.snapshot(radius=[1,1],tolerance=.3)):
            p,e=m.predict_checked(X,scope='s')
            for i,x in enumerate(X):
                for j in range(2):
                    z=sum(F(w)*sum(F(c[k,j])*__import__('math').prod(F(x[a]) for a in t) for k,t in enumerate(terms)) for c,w in rows)/W
                    self.assertLessEqual(abs(F(p[i,j])-z),F(e[i,j]))
    def test_invalid_and_scope(self):
        self.add([(0,)],[[1,2]],'a');m=self.bank.snapshot(radius=[1,1],tolerance=.1)
        for x,s in [([[2,0]],'s'),([[0,0]],'other'),([[np.nan,0]],'s')]:
            with self.assertRaises(ValueError):m.predict(x,scope=s)
        with self.assertRaises(ValueError):self.add([(2,)],[[1,2]],'b')
        with self.assertRaises(ValueError):self.bank.reweight('a',0)
        self.assertTrue(self.bank.is_current(m))
        with self.assertRaises(ValueError):m.predict_certified([[.5,0]],scope='s',tolerance=0)
    def test_immutable_and_empty(self):
        self.add([(0,)],[[1,2]],'a');m=self.bank.snapshot();self.assertFalse(m.matrix.flags.writeable)
        self.bank.revoke('a')
        with self.assertRaises(ValueError):self.bank.snapshot()
        with self.assertRaises(ValueError):self.add([(0,)],[[1,2]],'a')
    def test_features(self):
        X=np.array([[2.,3.]])
        np.testing.assert_array_equal(features(X,[(),(0,),(0,0),(0,1),(1,1,1)]),[[1,2,4,6,27]])
    def test_fallback_and_certificate(self):
        self.add([(0,0),(1,),()],[[2,-2],[1,1],[0,0]],'a')
        m=self.bank.snapshot(radius=[1,1],tolerance=1);full=self.bank.snapshot()
        X=np.array([[0.,0.],[2.,1.]])
        p=m.predict_with_fallback(X,scope='s',full=full)
        np.testing.assert_array_equal(p[1:],full.predict(X[1:],scope='s'))
        self.assertLessEqual(m.coefficient_obligation().bound,1.000000000001)
        self.add([(0,)],[[1,1]],'b')
        with self.assertRaises(ValueError):m.predict_with_fallback(X,scope='s',full=self.bank.snapshot())
        with self.assertRaises(AttributeError):self.bank.scope='other'
