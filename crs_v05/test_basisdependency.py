import unittest
from fractions import Fraction as F
import numpy as np
from .basisdependency import substitute,box_bound,learn_dependency_basis
from .basiscompile import BasisBank

def evaluate(rows,x):
    from math import prod
    return tuple(sum(c[j]*prod(x[i] for i in t) for t,c in rows.items()) for j in range(len(next(iter(rows.values())))))

class TestDependencyBasis(unittest.TestCase):
    def bank(self):
        b=BasisBank(scope='scope',ports=(('x','y','z'),('a','b')))
        b.append([(),(0,),(1,),(0,1),(1,1),(0,0,2),(1,2)],[[1,-1],[2,1],[3,-1],[4,0],[5,2],[1,-2],[2,1]],source_id='one',scope=b.scope,ports=b.ports)
        return b
    def test_exact_quotient(self):
        rng=np.random.default_rng(3);b=self.bank();b.snapshot();rows=b._mean_cache[0]
        a,c=F(2,3),F(-1,5);p,q=substitute(rows,0,1,a,c)
        for _ in range(80):
            x=tuple(F(int(v),7) for v in rng.integers(-7,8,3));l=evaluate(rows,x);r=evaluate(p,x);h=evaluate(q,x)
            self.assertEqual(tuple(v-w for v,w in zip(l,r)),tuple((x[0]-a*x[1]-c)*w for w in h))
            self.assertTrue(all(abs(v)<=F(w) for v,w in zip(h,box_bound(q,(F(1),)*3,2))))
    def test_checked_and_fallback(self):
        b=self.bank();rng=np.random.default_rng(4);x=rng.uniform(-.5,.5,100);X=np.column_stack((x,x,rng.uniform(-.5,.5,100)));s=learn_dependency_basis(b,X,radius=(1,1,1),tolerance=.1)
        self.assertTrue(s.steps);self.assertLess(len(s.reduced.terms),len(s.full.terms))
        V=np.vstack((X,[[.9,-.9,0],[2,2,0]]));g,e=s.guard(V,scope='scope');self.assertTrue(g[:-2].all());self.assertFalse(g[-2:].any());p,err=s.predict_checked(V,scope='scope');np.testing.assert_array_equal(p,s.predict(V,scope='scope'))
        rows=b._mean_cache[0]
        for row,pp,ee in zip(V,p,err):
            exact=evaluate(rows,tuple(F(float(v)) for v in row))
            self.assertTrue(all(abs(v-F(float(w)))<=F(float(t)) for v,w,t in zip(exact,pp,ee)))
        np.testing.assert_array_equal(p[-2:],s.full.predict(V[-2:],scope='scope'))
        self.assertTrue(s.is_current(b));b.reweight('one',2.);self.assertFalse(s.is_current(b))
        with self.assertRaises(ValueError):s.predict(V,scope='wrong')
        self.assertGreaterEqual(s.conditional_obligation().bound,.1)
    def test_near_dependency_and_multistep(self):
        rng=np.random.default_rng(13);b=BasisBank(scope='x',ports=(tuple('abcd'),('y',)))
        terms=[(),(0,),(1,),(2,),(3,),(0,0),(1,1),(2,2),(3,3),(0,2),(1,3)]
        b.append(terms,np.ones((len(terms),1)),source_id='a',scope=b.scope,ports=b.ports)
        x=rng.uniform(-.4,.4,(100,2));X=x[:,[0,0,1,1]]+rng.normal(0,.0001,(100,4));s=learn_dependency_basis(b,X,radius=(1,)*4,tolerance=.03)
        self.assertGreaterEqual(len(s.steps),2);p,e=s.predict_checked(X,scope='x');rows=b._mean_cache[0]
        for v,w,h in zip(X,p,e):self.assertLessEqual(abs(evaluate(rows,tuple(F(float(t)) for t in v))[0]-F(float(w[0]))),F(float(h[0])))
    def test_no_dependency(self):
        b=self.bank();x=np.random.default_rng(5).normal(size=(100,3))*.1;s=learn_dependency_basis(b,x,radius=(1,)*3,tolerance=.01);self.assertFalse(s.steps);np.testing.assert_array_equal(s.predict(x,scope='scope'),b.snapshot().predict(x,scope='scope'))
        self.assertEqual(s.predict(x[:0],scope='scope').shape,(0,2))
        with self.assertRaises(ValueError):learn_dependency_basis(b,x,radius=(1,)*3,tolerance=-1)
    def test_guard_rounding_margin(self):
        from .basisdependency import guard_margin
        rng=np.random.default_rng(91)
        X=rng.uniform(-1,1,(200,3));X[:3]=[[0,0,0],[1,1,1],[-1,-1,-1]]
        steps=((0,1,.123456789,-.987654321,(.1,1.7)),(2,1,1.5,0.,(2.1,.01)))
        margin=guard_margin(steps,(1.,)*3,2);E=np.zeros((len(X),2))
        for j,i,a,b,h in steps:E+=np.abs(X[:,j]-(a*X[:,i]+b))[:,None]*np.array(h)
        E=np.nextafter(E+margin,np.inf)
        for x,e in zip(X,E):
            xx=tuple(F(float(v)) for v in x)
            for k in range(2):
                exact=sum(abs(xx[j]-F(a)*xx[i]-F(b))*F(h[k]) for j,i,a,b,h in steps)
                self.assertLessEqual(exact,F(float(e[k])))
    def test_joint_pruning_budget(self):
        b=self.bank();b.append([(2,2)],[[.0001,-.0002]],source_id='two',scope=b.scope,ports=b.ports)
        rng=np.random.default_rng(3);x=rng.uniform(-.5,.5,100);X=np.column_stack((x,x,rng.uniform(-.5,.5,100)));s=learn_dependency_basis(b,X,radius=(1,1,1),tolerance=.1,prune_fraction=.5)
        self.assertTrue(s.steps);self.assertTrue(any(s.reduced.residual));self.assertGreaterEqual(s.conditional_obligation().bound,.05)
        p,e=s.predict_checked(X,scope='scope');rows=b._mean_cache[0]
        for x0,y,h in zip(X,p,e):
            self.assertTrue(all(abs(v-F(float(w)))<=F(float(t)) for v,w,t in zip(evaluate(rows,tuple(F(float(v)) for v in x0)),y,h)))
