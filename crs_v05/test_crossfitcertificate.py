import unittest
from dataclasses import dataclass
import numpy as np
from .crossfitcertificate import (paired_gain_lcb,betting_audit,variance_gap,fit_crossfit_policy,directional_family)
from .invarianttransfer import audit_transfer,consensus_basis,MeanHistory
from .directiontransfer import source_basis,propose_directional_geometry
from .multirelation import HistoricalRelations
from crs_next.certificate import Evidence

@dataclass
class Constant:
    value:float
    def predict(self,X):return np.full((len(X),1),self.value)

class CrossfitTests(unittest.TestCase):
    def test_betting_small_positive(self):
        y=np.ones((8,1));b=np.zeros_like(y);p=[y];a=betting_audit(y,b,p,scope='iid',alpha=.05,outcome_range=(0,1),scales=(1.,))
        self.assertGreater(a.lower_bound,0);self.assertEqual(a.selected,0)
        self.assertEqual(audit_transfer(y,b,p,scope='iid',alpha=.05,outcome_range=(0,1),scales=(1.,)).selected,0) # both can pass 8
        self.assertLessEqual(paired_gain_lcb(np.zeros(16),1,.05),0)
        self.assertLessEqual(paired_gain_lcb(-np.ones(16),1,.05),-1)
        with self.assertRaises(ValueError):paired_gain_lcb(np.array([2.]),1,.05)
    def test_envelope(self):
        rng=np.random.default_rng(9);y,b,p=rng.uniform(-2,3,(3,2000,4));R2=25
        for s in (.25,.5,1.):
            g=np.mean((y-b)**2-(y-b-s*(p-b))**2,axis=1)
            self.assertTrue(np.all(np.abs(g)<=R2*(2*s-s*s)))
    def test_variance_identity(self):
        rng=np.random.default_rng(2);B,P=rng.normal(size=(2,4,50,3));Y=rng.normal(size=(50,3));g=np.mean((B-Y)**2-(P-Y)**2,axis=(0,2));h=np.mean((B.mean(0)-Y)**2-(P.mean(0)-Y)**2,axis=1);np.testing.assert_allclose(h,g+variance_gap(B,P),atol=2e-15)
    def test_fold_isolation_and_state(self):
        x=np.arange(64.)[:,None];y=np.ones_like(x);seen=[]
        def family(x,y):seen.append(set(x[:,0]));return Constant(0.),[Constant(1.)]
        a=fit_crossfit_policy(x,y,family,scope='target',folds=4,seed=9,alpha=.05,outcome_range=(0,1),unlabeled=np.ones((128,1)))
        hs=np.array_split(np.random.default_rng(9).permutation(64),4)
        for t,h in zip(seen,hs):self.assertEqual(t,set(range(64))-set(h))
        self.assertTrue(a.ensemble_enabled);self.assertEqual(a.obligation().kind,Evidence.STATISTICAL);self.assertEqual(a.obligation(randomized=True).metric,'excess_randomized_row_mse');np.testing.assert_array_equal(a.predict(x,scope='target'),y);np.testing.assert_array_equal(a.predict_randomized(x,scope='target',rng=np.random.default_rng(3)),y)
        with self.assertRaises(ValueError):a.predict(x,scope='other')
        a.members[0].candidate.value=.1
        with self.assertRaises(ValueError):a.obligation()
    def test_deterministic_refusal(self):
        # Insufficient calibration: exact fallback rather than fabricated claim.
        x=np.arange(16.)[:,None];y=np.ones_like(x);a=fit_crossfit_policy(x,y,lambda x,y:(Constant(.9),[Constant(1.)]),scope='weak',folds=4,alpha=.05,outcome_range=(0,1));self.assertFalse(a.ensemble_enabled);self.assertEqual(a.obligation().kind,Evidence.EXACT);np.testing.assert_allclose(a.predict(x,scope='weak'),.9)
        e=fit_crossfit_policy(x,y,lambda x,y:(Constant(0.),[Constant(1.)]),scope='empirical',folds=4)
        with self.assertRaises(ValueError):e.obligation()
    def test_shared_family(self):
        rng=np.random.default_rng(21);x=rng.normal(size=(24,4));y=rng.normal(size=(24,3));hist=MeanHistory(tuple(HistoricalRelations(np.zeros(4),np.ones(4),rng.normal(size=(4,3)),np.zeros(3)) for _ in range(3)));A=np.array([m.predict(x) for m in hist.models]);co=consensus_basis(A);sv=source_basis(A.mean(0));b,p=directional_family(hist,sv,co,x,y,seed=2)
        for m,basis,mode,st in zip((b,*p),(sv,co.basis,sv,sv),('none','hierarchical','hierarchical','global'),(1.,co.stability,1.,1.)):
            a=propose_directional_geometry(hist,basis,x,y,seed=2,mode=mode);a.weights*=st;np.testing.assert_array_equal(m.predict(x),a.predict(x));np.testing.assert_array_equal(m.weights,a.weights);self.assertEqual(m.config,a.config)
    def test_shared_baseline_certificate_without_unlabeled(self):
        x=np.arange(64.)[:,None];y=np.ones_like(x);a=fit_crossfit_policy(x,y,lambda x,y:(Constant(0.),[Constant(1.)]),scope='fixed-reference',folds=4,alpha=.05,outcome_range=(0,1));self.assertTrue(a.ensemble_enabled);self.assertEqual(a.ensemble_lower,a.mixture_lower);self.assertEqual(a.obligation().kind,Evidence.STATISTICAL)
    def test_positive_member_gain_not_ensemble_gain(self):
        # Each individual candidate improves its base; averaging bases already
        # solves the task perfectly. The ensemble must not inherit mixture claim.
        x=np.arange(1024.)[:,None];y=np.full_like(x,.5);k=[0]
        def family(x,y):
            k[0]+=1;return Constant(float(k[0]%2)),[Constant(.4)]
        a=fit_crossfit_policy(x,y,family,scope='variance-counterexample',folds=2,alpha=.05,outcome_range=(0,1),unlabeled=np.zeros((512,1)))
        self.assertGreater(a.mixture_lower,0);self.assertLess(a.ensemble_lower,0);self.assertFalse(a.ensemble_enabled);self.assertEqual(a.obligation().kind,Evidence.EXACT);self.assertEqual(a.obligation(randomized=True).kind,Evidence.STATISTICAL);np.testing.assert_array_equal(a.predict(x,scope=a.scope),y)
