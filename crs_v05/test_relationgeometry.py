import unittest
import numpy as np
from .relationgeometry import transport,placed_functional,propose_geometry
from .invariantspace import propose_conditional
from .compactjoint import RAW
from . import AccuracyLawSpace
from .synth import Model

class TestRelationGeometry(unittest.TestCase):
    def test_joint_correction(self):
        # Two independent correction directions: neither alone can eliminate both.
        r=np.array([1.,0.,1.,0.]);D=np.array([[2.,0.],[0.,0.],[0.,2.],[0.,0.]])
        p=np.column_stack([np.zeros((4,len(RAW))),D]);Y=[r]*4;P=[p]*4
        w,v,gap=transport(Y,P,0,steps=40)
        self.assertTrue(np.all(w>=0));self.assertLessEqual(w.sum(),1+1e-12)
        self.assertGreater(w.min(),.15);self.assertLess(gap,.1)
        self.assertGreater(v,4.)
    def test_placed_bound(self):
        rng=np.random.default_rng(159)
        for _ in range(10):
            Y=[rng.normal(size=12) for h in range(4)];P=[np.column_stack([np.zeros((12,len(RAW))),rng.normal(size=(12,6))]) for h in Y]
            w,v,gap,it=placed_functional(Y,P,0,steps=4)
            self.assertTrue(np.all(w>=0));self.assertLessEqual(w.sum(),1+1e-12)
            D=[p[:,len(RAW):] for p in P];gamma=4*sum(y@y for y in Y)/sum(map(len,Y))
            def score(q):
                g=np.array([2*y@(d@q)-np.sum((d@q)**2) for y,d in zip(Y,D)])
                return g.sum()+.5*min(0.,g.min())-gamma*q.sum()**2
            self.assertAlmostEqual(v,score(w),places=10)
            for q in rng.dirichlet(np.ones(7),size=100)[:,:6]:self.assertLessEqual(score(q),v+gap+1e-9)
    def test_duplicate_invariant(self):
        r=np.array([1.,-1.,2.,-2.]);d=r*1.5
        a=np.column_stack([np.zeros((4,len(RAW))),d]);b=np.column_stack([a,d,d]);
        w,v,g=transport([r]*3,[a]*3,0);z,q,h=transport([r]*3,[b]*3,0)
        self.assertAlmostEqual(v,q);self.assertAlmostEqual(w.sum(),z.sum());self.assertAlmostEqual(g,h)
    def test_nonfinite(self):
        a=np.zeros((4,len(RAW)+1));a[:,len(RAW)]=1e200
        w,v,g=transport([np.ones(4)]*2,[a]*2,0)
        self.assertEqual(w.sum(),0);self.assertTrue(np.isinf(g))
    def test_ray_replay_and_frozen_library(self):
        rng=np.random.default_rng(934);X=rng.normal(size=(160,5));y=X[:,0]*X[:,1]+.3*X[:,2]**2+.05*rng.normal(size=len(X));s=AccuracyLawSpace(list(map(str,range(5))))
        m=Model([('*',0,1),('*',2,2)],np.array([1.,.3]),0.,0.);self.assertTrue(s.remember(m,X[:40],y[:40],max_error=.2));old=s.laws
        args=s,X[40:72],y[40:72];ref=propose_conditional(*args);a=propose_geometry(*args,mode='ray');b=propose_geometry(*args,mode='placed');c=propose_geometry(*args)
        np.testing.assert_allclose(ref.model.predict(X[72:]),a.model.predict(X[72:]),rtol=1e-10,atol=1e-10)
        self.assertTrue(np.isfinite(b.model.predict(X[72:])).all());self.assertTrue(np.isfinite(c.model.predict(X[72:])).all());self.assertEqual(s.laws,old)
    def test_empty_history(self):
        rng=np.random.default_rng(935);X=rng.normal(size=(32,3));y=X[:,0];s=AccuracyLawSpace(['a','b','c']);a=propose_geometry(s,X,y,mode='placed')
        self.assertEqual(a.route,'raw');self.assertEqual(a.weights,())
    def test_fused_tangent_certificate(self):
        from .relationgeometry import fuse_tangent_bounds
        T=np.array([[0.,2.,0.],[0.,0.,2.]])
        bound,mix=fuse_tangent_bounds(T)
        self.assertAlmostEqual(bound,1.);np.testing.assert_allclose(mix,[.5,.5]);self.assertAlmostEqual(float((mix@T).max()),bound)
