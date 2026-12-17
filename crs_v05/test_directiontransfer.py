import unittest
import numpy as np
from .directiontransfer import source_basis,directional_weights,propose_directional_transfer,propose_directional_geometry
from .multirelation import learn_historical_relations,propose_multi_relation

class DirectionTransferTests(unittest.TestCase):
    def test_orthogonal_gain(self):
        rng=np.random.default_rng(91);D=rng.normal(size=(32,5));R=rng.normal(size=D.shape);V=source_basis(D);w=np.arange(5)/4
        d=D@V;r=R@V
        self.assertAlmostEqual(np.sum(R*R)-np.sum((R-(d*w)@V.T)**2),np.sum(2*r*d*w-d*d*w*w),places=11)
    def test_partial_transfer(self):
        rng=np.random.default_rng(92);D=rng.normal(size=(64,6));R=D*np.array([1,1,1,-1,-1,-1]);g=np.repeat(np.arange(4),16)
        for mode in ('robust','hierarchical'):
            w=directional_weights(R,D,g,mode=mode);self.assertTrue(np.all(w[:3]>.8));self.assertTrue(np.all(w[3:]<1e-10))
    def test_group_disagreement(self):
        D=np.ones((32,2));R=D.copy();R[16:,0]=-1;g=np.repeat(np.arange(4),8)
        w=directional_weights(R,D,g);self.assertEqual(w[0],0);self.assertGreater(w[1],.8)
    def test_rank_zero_and_exact_reference(self):
        rng=np.random.default_rng(93);X=rng.normal(size=(32,5));H=rng.normal(size=(5,3));Y=X@H;h=learn_historical_relations(X,Y);U=source_basis(np.zeros_like(Y));self.assertEqual(U.shape,(3,0))
        for V in (U,np.eye(3)):
            for mode in ('robust','hierarchical'):
                m=propose_directional_transfer(h,H,V,X,Y,mode=mode);np.testing.assert_array_equal(m.predict(X),Y)
    def test_cold_equivalence(self):
        rng=np.random.default_rng(94);X=rng.normal(size=(32,5));Y=rng.normal(size=(32,3));h=learn_historical_relations(X,Y);v=rng.normal(size=(15,5));g=np.repeat(np.arange(4),8)
        m=propose_directional_geometry(h,np.eye(3),X,Y,groups=g,mode='none');ref=propose_multi_relation(None,X,Y,groups=g,mode='cold');self.assertEqual(m.config,ref.config);np.testing.assert_allclose(m.predict(v),ref.predict(v),atol=1e-12)
    def test_hierarchy_empirical_group_gain(self):
        rng=np.random.default_rng(95);g=np.repeat(np.arange(4),8)
        for _ in range(20):
            D=rng.normal(size=(32,7));R=D*rng.uniform(-.5,1.5,size=7)+rng.normal(size=D.shape)*.5;w=directional_weights(R,D,g,mode='hierarchical')
            self.assertTrue(np.all((w>=0)&(w<=1)));self.assertTrue(all(np.sum((R[g==j]-D[g==j]*w)**2)<=np.sum(R[g==j]**2)+1e-10 for j in range(4)))
    def test_invalid_basis(self):
        rng=np.random.default_rng(96);X=rng.normal(size=(16,3));Y=rng.normal(size=(16,2));h=learn_historical_relations(X,Y)
        with self.assertRaises(ValueError):propose_directional_geometry(h,np.ones((2,2)),X,Y)
