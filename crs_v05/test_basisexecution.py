import unittest
from dataclasses import replace
from fractions import Fraction as F
from unittest.mock import patch
import numpy as np
from .basiscompile import BasisBank
from .basisdependency import learn_dependency_basis
from .basisexecution import compile_basis_execution,compile_dependency_execution
from . import test_basisdependency as reference
from .test_basisdependency import evaluate

class TestBasisExecution(unittest.TestCase):
    def make(self,q):
        rng=np.random.default_rng(46+q);b=BasisBank(scope='a',ports=(tuple('abcd'),tuple(str(j) for j in range(q))),max_degree=8)
        terms=[(),(0,),(1,),(0,1),(0,0),(1,2),(2,2,2),(0,1,2,3),(0,)*8,(2,3,3,3)]
        for i in range(3):b.append(terms,rng.normal(size=(len(terms),q)),source_id=str(i),scope=b.scope,ports=b.ports,weight=.25+i)
        return b

    def test_exact_checked_two_routes(self):
        rng=np.random.default_rng(47);X=rng.uniform(-1,1,(30,4));X[:3]=[[0]*4,[1]*4,[-1]*4]
        for q in (1,2,4,16):
            b=self.make(q);s=b.snapshot(radius=(1,)*4,tolerance=.05);p=compile_basis_execution(s);pred,err=p.predict_checked(X,scope='a');self.assertEqual(p.route,'horner' if q<=4 else 'packed_gram')
            np.testing.assert_array_equal(pred,p.predict(X,scope='a'))
            for row,a,e in zip(X,pred,err):
                exact=evaluate(b._mean_cache[0],tuple(F(float(v)) for v in row));self.assertTrue(all(abs(y-F(float(v)))<=F(float(h)) for y,v,h in zip(exact,a,e)))
            with self.assertRaises(ValueError):p.predict([[2,0,0,0]],scope='a')
            with self.assertRaises(ValueError):p.predict_certified(X,scope='a',tolerance=0)

    def test_guard_replay(self):
        b=reference.TestDependencyBasis().bank();rng=np.random.default_rng(48);x=rng.uniform(-.5,.5,100);X=np.column_stack((x,x,rng.uniform(-.5,.5,100)))
        s=learn_dependency_basis(b,X,radius=(1,1,1),tolerance=.1,prune_fraction=.5);self.assertTrue(s.steps);p=compile_dependency_execution(s)
        V=np.vstack((X,[[.9,-.9,0],[2,2,0],[1,1,1],[-1,-1,-1]]));np.testing.assert_array_equal(p.guard(V,scope=b.scope),s.guard(V,scope=b.scope)[0]);out,err=p.predict_checked(V,scope=b.scope)
        np.testing.assert_allclose(out,p.predict(V,scope=b.scope),rtol=1e-14,atol=1e-14)
        for row,a,e in zip(V,out,err):
            exact=evaluate(b._mean_cache[0],tuple(F(float(v)) for v in row));self.assertTrue(all(abs(y-F(float(v)))<=F(float(h)) for y,v,h in zip(exact,a,e)))
        self.assertTrue(p.is_current(b));b.reweight('one',2.);self.assertFalse(p.is_current(b))
        with self.assertRaises(ValueError):p.predict(V,scope='wrong')
        with self.assertRaises(ValueError):replace(p,indices=b'')

    def test_portable_and_invalid_graph(self):
        b=self.make(4);s=b.snapshot();p=compile_basis_execution(s);X=np.zeros((5,4));
        with patch('crs_v05.basisexecution._native',return_value=None):np.testing.assert_array_equal(p.predict(X,scope='a'),s.predict(X,scope='a'))
        self.assertEqual(p.predict(X[:0],scope='a').shape,(0,4));
        with self.assertRaises(ValueError):replace(p,children=b'')
        with self.assertRaises(ValueError):replace(p,term_indices=b'')
        with self.assertRaises(ValueError):p.predict([[np.nan,0,0,0]],scope='a')

    def test_fallback_version(self):
        b=self.make(1);f=compile_basis_execution(b.snapshot());s=compile_basis_execution(b.snapshot(radius=(1,)*4,tolerance=.1));x=np.array([[.2,.3,.4,.5],[2,0,0,0]])
        p=s.predict_with_fallback(x,scope='a',full=f);np.testing.assert_allclose(p[1:],f.predict(x[1:],scope='a'))
        b.reweight('1',3.);new=compile_basis_execution(b.snapshot());
        with self.assertRaises(ValueError):s.predict_with_fallback(x,scope='a',full=new)
