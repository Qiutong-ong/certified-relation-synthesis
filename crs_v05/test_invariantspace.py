import unittest
import numpy as np
from . import AccuracyLawSpace
from .synth import Model
from .invariantspace import splits, _contract, propose_conditional, audit_gain
from .compactjoint import CONFIGS, fold_predictions
from .foldcompile import compiled_predictions

class TestConditionalInvariance(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(192);self.X=rng.normal(size=(200,5));self.y=self.X[:,0]*self.X[:,1]+rng.normal(size=200)*.05
        self.space=AccuracyLawSpace(list(map(str,range(5))))
        m=Model([('*',0,1)],np.array([1.]),0.,0.)
        self.assertTrue(self.space.remember(m,self.X[:60],self.y[:60],max_error=.2))
    def test_group_integrity(self):
        g=np.repeat(np.arange(12),3)
        f=splits(len(g),groups=g)
        self.assertEqual(sorted(np.concatenate([h for _,h in f])),list(range(len(g))))
        for t,h in f:self.assertFalse(np.intersect1d(g[t],g[h]).size)
    def test_time_integrity(self):
        for t,h in splits(32,chronological=True):self.assertLess(t.max(),h.min())
    def test_contraction_objective(self):
        r=np.array([1.,-2.,3.,-1.]);d=np.array([.2,-2.,1.,-.2]);p=np.zeros((4,6));p[:,5]=d
        w,merit=_contract([r,r],[p,p],0,0.)
        self.assertAlmostEqual(w[5],np.clip(2*d@r/(2*d@d+4*np.mean(r*r)),0.,1.))
        self.assertGreater(merit[5],0.)
    def test_evidence_monotonic_shrinkage(self):
        r=np.array([1.,-2.,3.,-1.]);p=np.zeros((4,6));p[:,5]=r*1.8
        a,_=_contract([r,r],[p,p],0,-.5);b,_=_contract([r,r],[p,p],0,.5)
        self.assertLess(a[5],b[5])
    def test_batched_predictions(self):
        x=self.X[:32];y=self.y[:32];a=(x[:,0]*x[:,1])[:,None];f=splits(len(x))
        p=compiled_predictions(x,a,y,[h for t,h in f],CONFIGS)
        ref=np.array([fold_predictions(x[t],a[t],y[t],x[h],a[h],CONFIGS) for t,h in f])
        np.testing.assert_allclose(p,ref,rtol=1e-10,atol=1e-10)
    def test_frozen_library_and_transfer(self):
        laws=self.space.laws;args=self.space,self.X[60:92],self.y[60:92]
        a=propose_conditional(*args);b=propose_conditional(*args,compiled=False);c=propose_conditional(*args,use_history=False)
        self.assertGreater(a.weight,0.);self.assertEqual(c.weight,0.);self.assertEqual(a.config,b.config)
        np.testing.assert_allclose(a.model.predict(self.X[92:]),b.model.predict(self.X[92:]),atol=1e-11)
        self.assertLess(np.mean((a.model.predict(self.X[92:])-self.y[92:])**2),np.mean((c.model.predict(self.X[92:])-self.y[92:])**2))
        self.assertEqual(laws,self.space.laws)
    def test_source_audit_independent(self):
        self.assertGreater(audit_gain(self.space,self.X[60:92],self.y[60:92],self.X[92:],self.y[92:]),0.)
    def test_nonfinite_evidence(self):
        with self.assertRaises(ValueError):propose_conditional(self.space,self.X[60:92],self.y[60:92],evidence=np.nan)
